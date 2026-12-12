# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Trainable latent-width routed SiTU experts."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.checkpoint.weight_conversion import WeightConverter
from hyper_parallel.components.modules.mlp import SiTUMLPModule
from hyper_parallel.components.modules.module_family import ModuleFamily, build_family, register_module_family
from hyper_parallel.components.modules.moe.router import ScoreCorrectedTopKRouterModule
from hyper_parallel.core.activation_memory.recompute_state import is_recomputing
from hyper_parallel.models.kimi_k3.packed_runtime import get_router_padding_mask
from hyper_parallel.models.kimi_k3.components.independent_experts import (
    IndependentExpertsModule, PackedExpertsModule,
)
from hyper_parallel.models.kimi_k3.components.quantile_balancing import (
    KimiQuantileBalancer,
    register_kimi_quantile_balancing_hook,
)
from hyper_parallel.models.kimi_k3.components.parallel_moe import KimiMoEParallel, latent_moe_sharding
from hyper_parallel.models.kimi_k3.components.rms_norm import KimiRMSNorm
from hyper_parallel.models.replacement import module_replacement


def _mlp_config(
    config: Any, hidden_size: int, intermediate_size: int, *, state_layout: str = "gate_up_down"
) -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        hidden_act="situ",
        mlp_state_layout=state_layout,
        mlp_bias=False,
        activation_situ_beta=config.activation_situ_beta,
        activation_situ_linear_beta=config.activation_situ_linear_beta,
        num_experts=config.num_experts,
    )


class KimiLatentMoEModule(KimiMoEParallel, nn.Module):
    """Own differentiable routing, expert compute and latent reduction."""

    def __init__(
        self, *, config: Any = None, module: nn.Module | None = None, module_fqn: str = "", context: Any = None
    ) -> None:
        """Build from the native architecture and pack experts when EP is active."""
        super().__init__()
        del module_fqn
        if (config is None) == (module is None):
            raise ValueError("provide exactly one of config or module")
        self.config = config if module is None else module.config
        config = self.config
        self._initialize_dimensions(config)
        if module is not None:
            self._adopt_source(module)
        else:
            self._initialize_modules(config)
        if module is not None and self.gate.weight.is_meta:
            self._hp_reset_after_materialization = True
        self._initialize_quantile_balancer()
        self.initialize_parallel(context)
        if self.ep_size > 1:
            self.experts = PackedExpertsModule(self.experts, getattr(config, "initializer_range", 0.02))

    def _initialize_dimensions(self, config: Any) -> None:
        """Validate the source activation and retain routing/expert dimensions."""
        if config.hidden_act != "situ":
            raise ValueError("K3 latent MoE requires the released SiTU activation")
        self.hidden_dim, self.num_experts, self.top_k = (
            config.hidden_size,
            config.num_experts,
            config.num_experts_per_token,
        )
        self.use_latent_moe = getattr(config, "routed_expert_hidden_size", None) is not None
        self.moe_hidden_size = config.routed_expert_hidden_size if self.use_latent_moe else config.hidden_size
        self.latent_moe_use_norm = getattr(config, "latent_moe_use_norm", False)

    def _adopt_source(self, module: nn.Module) -> None:
        """Validate the complete source child set and retain its parameter objects."""
        expected = {"experts", "gate"}
        if self.config.num_shared_experts is not None:
            expected.add("shared_experts")
        if self.use_latent_moe:
            expected.update(("routed_expert_down_proj", "routed_expert_up_proj"))
            if self.latent_moe_use_norm:
                expected.add("routed_expert_norm")
        if set(dict(module.named_children())) != expected or list(module.named_parameters(recurse=False)):
            raise ValueError("Unsupported latent independent-expert source structure")
        for name, child in module._modules.items():
            self.add_module(name, self._adopt_child(name, child))
        self.training = module.training

    @staticmethod
    def _adopt_child(name: str, child: nn.Module) -> nn.Module:
        """Wrap only source children whose computation belongs to a public module family."""
        if name == "experts":
            return IndependentExpertsModule(module=child)
        if name == "gate":
            return ScoreCorrectedTopKRouterModule(module=child)
        if name == "shared_experts":
            return SiTUMLPModule(module=child)
        if name == "routed_expert_norm":
            return KimiRMSNorm(module=child)
        return child

    def _initialize_modules(self, config: Any) -> None:
        """Construct direct expert and router families from the released config."""
        expert_config = _mlp_config(
            config, self.moe_hidden_size, config.moe_intermediate_size, state_layout="w1_w3_w2"
        )
        self.experts = IndependentExpertsModule(config=expert_config)
        router_config = SimpleNamespace(
            hidden_size=config.hidden_size,
            num_experts=config.num_experts,
            top_k=config.num_experts_per_token,
            scoring_func=config.moe_router_activation_func,
            num_groups=getattr(config, "num_expert_group", 1),
            groups_selected=getattr(config, "topk_group", 1),
            normalize_topk=config.moe_renormalize,
            routed_scaling_factor=config.routed_scaling_factor,
        )
        self.gate = ScoreCorrectedTopKRouterModule(config=router_config)
        self._initialize_shared_experts(config)
        self._initialize_latent_projections(config)

    def _initialize_quantile_balancer(self) -> None:
        """Enable K3 sigmoid-router quantile balancing and persist its step state."""
        if self.gate.scoring_func != "sigmoid":
            raise ValueError("K3 quantile balancing requires sigmoid router scores")
        if self.top_k >= self.num_experts:
            raise ValueError("K3 quantile balancing requires top_k < num_experts")
        self.quantile_balancer = KimiQuantileBalancer(
            self.num_experts,
            self.top_k,
            num_bins=getattr(self.config, "quantile_balance_num_bins", 1000),
        )

    def _initialize_shared_experts(self, config: Any) -> None:
        """Build the optional source SiTU shared-expert branch."""
        if config.num_shared_experts is None:
            return
        shared_width = config.moe_intermediate_size * config.num_shared_experts
        self.shared_experts = SiTUMLPModule(
            config=_mlp_config(config, config.hidden_size, shared_width),
        )

    def _initialize_latent_projections(self, config: Any) -> None:
        """Build the optional latent width projection and RMS normalization."""
        if not self.use_latent_moe:
            return
        self.routed_expert_down_proj = nn.Linear(config.hidden_size, self.moe_hidden_size, bias=False)
        self.routed_expert_up_proj = nn.Linear(self.moe_hidden_size, config.hidden_size, bias=False)
        if self.latent_moe_use_norm:
            self.routed_expert_norm = KimiRMSNorm(self.moe_hidden_size, eps=config.rms_norm_eps)

    def reset_parameters(self) -> None:
        """Initialize bare routing state and optional normalization after meta materialization."""
        self.gate.reset_parameters()
        if self.use_latent_moe and self.latent_moe_use_norm:
            self.routed_expert_norm.reset_parameters()

    def make_transforms(self) -> list[WeightConverter]:
        """Map expert storage for HF load and export."""
        return self.experts.make_transforms() if self.ep_size > 1 else []

    def _local_qb_padding_mask(self, mask: torch.Tensor | None, shape: torch.Size) -> torch.Tensor | None:
        """Align the CP-local padding mask with the router's sequence shard."""
        if mask is None:
            mask = get_router_padding_mask()
        if mask is None:
            return None
        batch_size, local_tokens, _ = shape
        if self.sequence_parallel and mask.numel() == batch_size * local_tokens * self.tp_size:
            mask = mask.reshape(batch_size, local_tokens * self.tp_size)
            mask = mask.narrow(1, self.tp_rank * local_tokens, local_tokens)
        return mask.reshape(-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
        **router_kwargs: Any,
    ) -> torch.Tensor:
        """Run routed SiTU experts with differentiable FP32 top-k reduction."""
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.hidden_dim or hidden_states.numel() == 0:
            raise ValueError("Latent MoE requires nonempty BSH inputs with the configured hidden width")
        shape = hidden_states.shape
        del router_kwargs
        if self.training:
            indices, weights, scores, cutoff_scores = self.gate.forward_with_quantile_stats(hidden_states)
            if not is_recomputing():
                self.quantile_balancer.observe(
                    scores,
                    cutoff_scores,
                    self.gate.e_score_correction_bias,
                    self._local_qb_padding_mask(padding_mask_T, shape),
                )
        else:
            indices, weights = self.gate(hidden_states)
        flat = hidden_states.reshape(-1, self.hidden_dim)
        if self.use_latent_moe:
            flat = self.routed_expert_down_proj(flat)
        routed = self.routed_experts(flat, indices, weights)
        if self.use_latent_moe:
            if self.latent_moe_use_norm:
                routed = self.routed_expert_norm(routed)
            routed = self.routed_expert_up_proj(routed)
        routed = routed.view(shape)
        if self.config.num_shared_experts is not None:
            routed = routed + self.shared_forward(hidden_states)
        return routed


def _validate(*, config: Any, module: nn.Module | None, context: Any, member: Any) -> None:
    """Require balanced EP ownership and divisible TP intermediate dimensions."""
    del context
    config = config if module is None else module.config
    ep_size, tp_size = member.axis_sizes["ep"], member.axis_sizes["tp"]
    if config.num_experts % ep_size:
        raise ValueError("Kimi latent MoE num_experts must be divisible by EP size")
    if ep_size == 1 and config.moe_intermediate_size % tp_size:
        raise ValueError("Kimi latent MoE routed intermediate size must be divisible by TP size")
    if config.num_shared_experts is not None:
        if (config.moe_intermediate_size * config.num_shared_experts) % tp_size:
            raise ValueError("Kimi latent MoE shared intermediate size must be divisible by TP size")


@module_replacement
def KimiLatentMoE(  # pylint: disable=invalid-name
    *,
    config: Any = None,
    module: nn.Module | None = None,
    module_fqn: str = "",
    context: Any = None,
    mesh: Any = None,
) -> nn.Module:
    """Build the trainable K3 latent MoE family."""
    return build_family(KimiLatentMoE, config=config, module=module, module_fqn=module_fqn, context=context, mesh=mesh)


register_module_family(
    ModuleFamily(
        name="kimi_k3_latent_moe",
        baseline=KimiLatentMoE,
        variants={"local": "hyper_parallel.models.kimi_k3.components.latent_moe.KimiLatentMoEModule"},
        default_variant="local",
        sharding=latent_moe_sharding,
        validate=_validate,
    )
)


__all__ = ["KimiLatentMoE", "KimiLatentMoEModule", "register_kimi_quantile_balancing_hook"]
