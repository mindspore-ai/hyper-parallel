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

from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers.core_model_loading import Concatenate, MergeModulelist

from hyper_parallel.components.checkpoint.weight_conversion import WeightConverter
from hyper_parallel.components.ops import situ
from hyper_parallel.components.modules import GroupedExperts, Linear, MLP, RMSNorm
from hyper_parallel.components.modules.module_family import (
    FamilyShardingContext, ModuleFamily, ResolvedFamily, build_family, get_family_build_info,
    get_family_construction_context, get_module_family, register_module_family,
)
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.modules.moe.router import ScoreCorrectedTopKRouterModule
from hyper_parallel.core.activation_memory.recompute_state import is_recomputing
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.kimi_k3.components.quantile_balancing import KimiQuantileBalancer

_GROUPED_EXPERTS = get_module_family(GroupedExperts)


def _routed_experts_sharding(
    *, module: nn.Module, module_fqn: str, member: ResolvedFamily, context: FamilyShardingContext,
) -> ModuleShardingSpec:
    """Partition only the routed branch when the parent sees replicated TP tokens."""
    spec = _GROUPED_EXPERTS.sharding(module=module, module_fqn=module_fqn, member=member, context=context)
    if context.axis_sizes["tp"] == 1 or context.sequence_parallel:
        return spec
    ports = ("hidden_states", "topk_ids", "topk_weights")
    return replace(
        spec,
        is_boundary=True,
        in_src={name: {"tp": Replicate()} for name in ports},
        in_dst={name: {"tp": Shard(0)} for name in ports},
        out_src={"output": {"tp": Shard(0)}},
        out_dst={"output": {"tp": Replicate()}},
    )


def _kimi_routed_experts(
    *, config: GroupedExpertsConfig, context: Any, overlap_shared_expert: bool,
) -> nn.Module:
    """Use the standard local and EP implementations under the K3 token layout."""
    return build_family(
        _kimi_routed_experts, config=config, context=context, overlap_shared_expert=overlap_shared_expert,
    )


register_module_family(replace(
    _GROUPED_EXPERTS,
    name="kimi_k3_routed_experts",
    baseline=_kimi_routed_experts,
    sharding=_routed_experts_sharding,
))


def latent_moe_sharding(*, module: nn.Module, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """The parent owns the replicated router and latent projections, not the two expert families."""
    del module_fqn, member
    if context.axis_sizes["ep"] != module.ep_size:
        raise ValueError("Prepare Kimi latent MoE with the final EP layout before sharding")
    axes = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    params = {name: dict(axes) for name, _ in module.named_parameters()
              if not name.startswith(("experts.", "shared_experts."))}
    tokens = dict(axes)
    if context.axis_sizes["cp"] > 1:
        tokens["cp"] = Shard(1)
    mask = dict(tokens)
    if context.sequence_parallel and context.axis_sizes["tp"] > 1:
        tokens["tp"] = Shard(1)
    inputs = {"hidden_states": tokens, "padding_mask_T": mask}
    return ModuleShardingSpec(
        params=params, in_src=inputs, in_dst=dict(inputs),
        out_src={"output": tokens}, out_dst={"output": dict(tokens)}, is_boundary=True,
    )


def _validate_layout(*, module: nn.Module, sharding: ModuleShardingSpec, context: Any) -> None:
    """Keep the router inputs aligned with both expert branches and the QB token mask."""
    expected = latent_moe_sharding(module=module, module_fqn="", member=None, context=context)
    for field in ("params", "in_src", "in_dst", "out_src", "out_dst"):
        if getattr(sharding, field) != getattr(expected, field):
            raise ValueError(f"Kimi latent MoE requires consistent router and expert layouts for {field}")


class _KimiRouter(ScoreCorrectedTopKRouterModule):
    """Collect QB statistics while the router's FSDP unit owns the full bias."""

    def __init__(self, config: Any, num_bins: int) -> None:
        super().__init__(config=config)
        if self.scoring_func != "sigmoid":
            raise ValueError("K3 quantile balancing requires sigmoid router scores")
        if self.top_k >= self.num_experts:
            raise ValueError("K3 quantile balancing requires top_k < num_experts")
        self.quantile_balancer = KimiQuantileBalancer(self.num_experts, self.top_k, num_bins=num_bins)

    def forward(
        self, hidden_states: torch.Tensor, *, padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route through the module hooks in both training and evaluation."""
        if not self.training:
            return super().forward(hidden_states)
        indices, weights, scores, cutoff_scores = self.forward_with_quantile_stats(hidden_states)
        if not is_recomputing():
            self.quantile_balancer.observe(scores, cutoff_scores, self.e_score_correction_bias, padding_mask)
        return indices, weights


class KimiLatentMoEModule(nn.Module):
    """Own differentiable routing, expert compute and latent reduction."""

    def __init__(self, *, config: Any, context: Any = None) -> None:
        """Declare routing and expert families before parallel selection."""
        super().__init__()
        self.config = config
        self._initialize_dimensions(config)
        self._initialize_modules(config, context)
        self.enable_expert_bias = True

    @property
    def quantile_balancer(self) -> KimiQuantileBalancer:
        """Expose the router's step-local statistics to the MoE monitor."""
        return self.gate.quantile_balancer

    @property
    def ep_size(self) -> int:
        """Read the EP degree from the expert implementation selected during preparation."""
        return get_family_build_info(self.experts).resolved.axis_sizes["ep"]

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

    def _initialize_modules(self, config: Any, context: Any) -> None:
        """Construct direct expert and router families from the released config."""
        self.experts = _kimi_routed_experts(
            config=GroupedExpertsConfig(
                num_experts=self.num_experts,
                hidden_size=self.moe_hidden_size,
                intermediate_size=config.moe_intermediate_size,
                top_k=self.top_k,
                routing_weight_mode=getattr(config, "routing_weight_mode", "output"),
                activation=partial(situ, beta=config.activation_situ_beta,
                                   linear_beta=config.activation_situ_linear_beta),
                num_layers=getattr(config, "num_hidden_layers", 1),
                init_method_std=getattr(config, "initializer_range", 0.02),
            ),
            context=context,
            overlap_shared_expert=False,
        )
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
        self.gate = _KimiRouter(router_config, num_bins=getattr(config, "quantile_balance_num_bins", 1000))
        self._initialize_shared_experts(config, context)
        self._initialize_latent_projections(config, context)

    def _initialize_shared_experts(self, config: Any, context: Any) -> None:
        """Build the optional source SiTU shared-expert branch."""
        if config.num_shared_experts is None:
            return
        shared_width = config.moe_intermediate_size * config.num_shared_experts
        parent, _ = get_family_construction_context()
        self.shared_experts = MLP(
            module_fqn=f"{parent}.shared_experts" if parent else "shared_experts", context=context,
            config=SimpleNamespace(
                hidden_size=config.hidden_size, intermediate_size=shared_width, hidden_act="situ", mlp_bias=False,
                activation_situ_beta=config.activation_situ_beta,
                activation_situ_linear_beta=config.activation_situ_linear_beta,
            ),
        )

    def _initialize_latent_projections(self, config: Any, context: Any) -> None:
        """Build the optional latent width projection and RMS normalization."""
        if not self.use_latent_moe:
            return
        self.routed_expert_down_proj = Linear.from_shape(
            config.hidden_size, self.moe_hidden_size, bias=False, name="routed_expert_down_proj",
        )
        self.routed_expert_up_proj = Linear.from_shape(
            self.moe_hidden_size, config.hidden_size, bias=False, name="routed_expert_up_proj",
        )
        if self.latent_moe_use_norm:
            self.routed_expert_norm = RMSNorm(
                hidden_size=self.moe_hidden_size, eps=config.rms_norm_eps, context=context,
            )

    def reset_parameters(self) -> None:
        """Initialize bare routing state and optional normalization after meta materialization."""
        self.gate.reset_parameters()
        if self.use_latent_moe and self.latent_moe_use_norm:
            self.routed_expert_norm.reset_parameters()

    def make_transforms(self) -> list[WeightConverter]:
        """Map expert storage for HF load and export."""
        return [
            WeightConverter(
                source_patterns=["experts.*.w1.weight", "experts.*.w3.weight"],
                target_patterns="^experts.gate_up_proj$",
                operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
            ),
            WeightConverter(
                source_patterns="experts.*.w2.weight", target_patterns="^experts.down_proj$",
                operations=[MergeModulelist(dim=0)],
            ),
        ]

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Delegate routed and shared expert communication to their respective families."""
        return ParallelModuleSpec("kimi.latent_moe", validate=_validate_layout)

    def _mesh(self) -> Any:
        info = get_family_build_info(self)
        if info is not None and info.layout is not None and info.layout.applied:
            return info.layout.mesh
        axes = get_family_build_info(self.experts).resolved.axis_sizes
        if any(axes[axis] > 1 for axis in ("tp", "cp", "ep")):
            raise RuntimeError("Parallel Kimi latent MoE requires mesh binding before forward")
        return None

    @property
    def expert_bias_statistics(self) -> torch.Tensor | None:
        """Expose the step histogram for synchronization by the shared MoE monitor."""
        return self.quantile_balancer.required_bias_histogram

    def update_expert_bias(self, lr: float | None = None, num_recomputations: int = 1) -> None:
        """Compute the quantile directly from observations collected outside recomputation."""
        del lr, num_recomputations
        self.quantile_balancer.commit(self.gate.e_score_correction_bias)

    @property
    def expert_bias_update_groups(self) -> tuple:
        """Count each token once, excluding PP stages and replicated TP inputs."""
        context = self._mesh()
        if context is None:
            return ()
        mesh = context.device_mesh
        return tuple(mesh[axis].get_group() for axis in mesh.mesh_dim_names
                     if axis != "pp" and (axis != "tp" or context.sequence_parallel) and mesh[axis].size() > 1)

    def _routed(self, flat: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        context = self._mesh()
        # Only the non-SP TP boundary partitions replicated rows. Pad after QB observes real tokens.
        pad = 0 if context is None or context.sequence_parallel else (-flat.shape[0]) % context.tp_size
        if not pad:
            return self.experts(flat, indices, weights)
        return self.experts(F.pad(flat, (0, 0, 0, pad)), F.pad(indices, (0, 0, 0, pad)),
                            F.pad(weights, (0, 0, 0, pad)))[:flat.shape[0]]

    def _local_qb_padding_mask(self, mask: torch.Tensor | None, shape: torch.Size) -> torch.Tensor | None:
        """Align the CP-local padding mask with the router's sequence shard."""
        if mask is None:
            return None
        batch_size, local_tokens, _ = shape
        context = self._mesh()
        if context is not None and context.sequence_parallel and mask.numel() != batch_size * local_tokens:
            tp_rank = context.device_mesh["tp"].get_local_rank()
            mask = mask.reshape(batch_size, local_tokens * context.tp_size)
            mask = mask.narrow(1, tp_rank * local_tokens, local_tokens)
        return mask.reshape(-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the routed SiTU experts and combine them with the shared expert."""
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.hidden_dim or hidden_states.numel() == 0:
            raise ValueError("Latent MoE requires nonempty BSH inputs with the configured hidden width")
        shape = hidden_states.shape
        mask = self._local_qb_padding_mask(padding_mask_T, shape) if self.training else None
        indices, weights = self.gate(hidden_states, padding_mask=mask)
        flat = hidden_states.reshape(-1, self.hidden_dim)
        if self.use_latent_moe:
            flat = self.routed_expert_down_proj(flat)
        routed = self._routed(flat, indices, weights)
        if self.use_latent_moe:
            if self.latent_moe_use_norm:
                routed = self.routed_expert_norm(routed)
            routed = self.routed_expert_up_proj(routed)
        routed = routed.view(shape)
        if self.config.num_shared_experts is not None:
            routed = routed + self.shared_experts(hidden_states)
        return routed


def _validate(*, config: Any, module: nn.Module | None, context: Any, member: Any) -> None:
    """Check the TP-sharded shared branch. GroupedExperts validates routed expert ownership."""
    tp_size = member.axis_sizes["tp"]
    del context, module
    if config.num_shared_experts is not None:
        if (config.moe_intermediate_size * config.num_shared_experts) % tp_size:
            raise ValueError("Kimi latent MoE shared intermediate size must be divisible by TP size")


def KimiLatentMoE(  # pylint: disable=invalid-name
    *, config: Any, module_fqn: str = "", context: Any = None, mesh: Any = None,
) -> nn.Module:
    """Build the trainable K3 latent MoE family."""
    return build_family(KimiLatentMoE, config=config, module_fqn=module_fqn, context=context, mesh=mesh)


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


__all__ = ["KimiLatentMoE", "KimiLatentMoEModule"]
