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
"""Native Qwen4Moe decoder composition with shared sparse input handling."""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM as HFQwen4MoeForCausalLM, Qwen4MoePreTrainedModel,
    Qwen4MoeTextModel as HFQwen4MoeTextModel, Qwen4MoeTextPLELayer,
)

from hyper_parallel.components.modules.module_family import (
    ModuleFamily, VariantRule, build_family, register_module_family,
)
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.core.utils.communication import differentiable_all_gather_concat
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.replacement import module_replacement
from hyper_parallel.models.qwen4_exp_text.modeling_qwen4_exp_text import QwenSparseTextMixin


class Qwen4MoeTextModel(QwenSparseTextMixin, HFQwen4MoeTextModel):
    """Keep official decoder, recurrent, residual and feed-forward components."""


class Qwen4MoeForCausalLM(HFQwen4MoeForCausalLM):
    """Retain official parameter names and LM loss while replacing only text input handling."""

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> Any:
        """Use the HF construction lifecycle through the native-model API."""
        return cls._from_config(config, **kwargs)

    def __init__(self, config: Any) -> None:
        """Construct the text model once, preserving checkpoint parameter paths."""
        Qwen4MoePreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.model = Qwen4MoeTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.post_init()


def _ple_sharding(*, module: nn.Module, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """Keep PLE parameters replicated and its external tokens sequence-sharded."""
    del module_fqn, member
    replica = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    tokens = dict(replica)
    if context.axis_sizes.get("cp", 1) > 1:
        tokens["cp"] = Shard(1)
    return ModuleShardingSpec(params={name: dict(replica) for name, _ in module.named_parameters()},
                              in_src={"hidden_states": tokens}, in_dst={"hidden_states": tokens},
                              out_src={"output": tokens}, out_dst={"output": tokens}, out_names=("output",),
                              is_boundary=True)


def _validate_ple_layout(*, module: nn.Module, sharding: Any, context: Any) -> None:
    """Reject TP or changed ownership until PLE has a tensor-parallel implementation."""
    if context.axis_sizes.get("tp", 1) != 1:
        raise ValueError("Qwen PLE currently requires TP=1")
    expected = _ple_sharding(module=module, module_fqn="", member=None, context=context)
    if sharding != expected:
        raise ValueError("Qwen PLE requires replicated weights and contiguous CP token shards")


class CPQwen4PLE(Qwen4MoeTextPLELayer):
    """Exchange only the left halo needed by n-gram lookup and dilated convolution."""

    def __init__(self, *, module: Qwen4MoeTextPLELayer, **kwargs: Any) -> None:
        """Keep the source PLE parameter owners and finite-history dimensions."""
        nn.Module.__init__(self)  # pylint: disable=non-parent-init-called
        del kwargs
        for name, child in module.named_children():
            self.add_module(name, child)
        for name in ("layer_idx", "hidden_size", "hc_count", "short_conv_state_len"):
            setattr(self, name, getattr(module, name))
        self.cp_context = None

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Declare the halo boundary for the common CP resource binder."""
        return ParallelModuleSpec("qwen4.ple.cp", "cp", {"forward": ("hidden_states", "input_ids", "cache")},
                                  validate=_validate_ple_layout)

    def bind_parallel(self, binding: Any) -> None:
        """Borrow the model's sequence-ordered CP mesh."""
        self.cp_context = binding.cp_context
        if self.cp_context is None:
            raise ValueError("PLE requires CP resources before execution")

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor, cache: Any = None,
                conv_mask: torch.Tensor | None = None, **kwargs: Any) -> torch.Tensor:
        """Run the unchanged HF equations over the required causal neighborhood."""
        if cache is not None or conv_mask is not None:
            raise ValueError("PLE CP currently supports unpadded training without cache")
        context = self.cp_context
        if context is None:
            raise RuntimeError("Bind PLE CP resources before forward")
        length = hidden_states.shape[1]
        # The convolution reads preceding gate values, whose n-gram features
        # require an additional n-1 IDs. Prepend both neighborhoods once.
        width = self.short_conv_state_len + self.ple_embedding.context_len
        if length < width:
            raise ValueError("PLE local sequence must be at least its n-gram plus convolution halo")
        group = context.mesh.get_group()
        halo = differentiable_all_gather_concat(hidden_states[:, -width:].contiguous(), group, context.size, 1)
        id_parts = [torch.empty_like(input_ids[:, -width:]) for _ in range(context.size)]
        dist.all_gather(id_parts, input_ids[:, -width:].contiguous(), group=group)
        if context.rank:
            hidden_states = torch.cat((halo.narrow(1, (context.rank - 1) * width, width), hidden_states), dim=1)
            input_ids = torch.cat((id_parts[context.rank - 1], input_ids), dim=1)
        output = super().forward(hidden_states, input_ids, None, **kwargs)[:, -length:]
        # Rank zero still participates in the halo adjoint even though it has
        # no predecessor; an empty sum adds no numerical dependence.
        return output + halo[:, :0].sum()


def _local_ple(*, module: nn.Module, **kwargs: Any) -> nn.Module:
    """Keep the original HF member when no CP boundary is needed."""
    del kwargs
    return module


@module_replacement
def build_qwen4_ple(*, module: nn.Module, config: Any = None, module_fqn: str = "",
                   context: Any = None, mesh: Any = None) -> nn.Module:
    """Select the original PLE or its finite-history CP member."""
    return build_family(build_qwen4_ple, module=module, config=config, module_fqn=module_fqn,
                        context=context, mesh=mesh)


register_module_family(ModuleFamily(
    name="qwen4_ple", baseline=build_qwen4_ple, parallel_axis="cp", default_variant="local",
    variants={"local": "hyper_parallel.models.qwen4_moe_text.modeling_qwen4_moe_text._local_ple",
              "cp": "hyper_parallel.models.qwen4_moe_text.modeling_qwen4_moe_text.CPQwen4PLE"},
    variant_rules=(VariantRule({"parallel": True}, "cp"),), sharding=_ple_sharding,
))
