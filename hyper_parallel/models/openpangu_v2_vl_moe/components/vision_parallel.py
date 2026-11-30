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
"""Vision block families sharing public math with complete external token sequences."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from torch import Tensor, nn

from hyper_parallel.components.modules.attention.grouped_query_attention.cp_grouped_query_attention import (
    CPGroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    GroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention_family import (
    GroupedQueryAttention, gqa_sharding,
)
from hyper_parallel.components.modules.mlp.mlp_family import SwiGLUMLP, mlp_sharding
from hyper_parallel.components.modules.module_family import build_family, get_module_family, register_module_family
from hyper_parallel.core.dtensor.placement_types import Replicate
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec


def vision_block_sharding(*, module: nn.Module, module_fqn: str, member: Any,
                          context: Any) -> ModuleShardingSpec:
    """Reuse TP parameter roles while keeping complete external BSH sequences.

    Vision residuals, frame masks and spatial merging retain the full sequence.
    Attention owns its CP slice/gather internally; MLP computation is CP replicated.
    For TP2/CP2 the input boundary retains {tp: Replicate, cp: Replicate}; the
    output maps {tp: Partial, cp: Replicate} back to replicas.
    """
    provider = gqa_sharding if isinstance(module, GroupedQueryAttentionModule) else mlp_sharding
    layout = provider(module=module, module_fqn=module_fqn, member=member, context=context)
    replicated = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    compute_input = {name: dict(replicated) for name in layout.in_dst}
    compute_output = dict(layout.out_src["output"])
    compute_output["cp"] = Replicate()
    return replace(layout, in_src={name: dict(replicated) for name in layout.in_src},
                   in_dst=compute_input, out_src={"output": compute_output}, out_dst={"output": dict(replicated)})


def validate_vision_block_layout(*, module: nn.Module, sharding: ModuleShardingSpec, context: Any) -> None:
    """Require the complete-sequence interface and the shared CP/TP compute placements."""
    expected = vision_block_sharding(module=module, module_fqn="", member=None, context=context)
    for field in ("params", "in_src", "in_dst", "out_src", "out_dst", "out_names", "is_boundary"):
        if getattr(sharding, field) != getattr(expected, field):
            raise ValueError(f"Vision block requires its declared {field} layout")


def vision_block_parallel_spec(*, module: nn.Module, member: Any) -> ParallelModuleSpec:
    """Validate the model-owned interface independently of the shared local computation."""
    del module, member
    return ParallelModuleSpec("openpangu.vision.block", validate=validate_vision_block_layout)


class OpenPanguVisionCPAttentionModule(CPGroupedQueryAttentionModule):
    """Retain shared CP transport and math with a full-sequence outer boundary."""

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Use the vision boundary validator while preserving shared CP stage bindings."""
        return replace(super().parallel_module_spec(), validate=validate_vision_block_layout)

    def forward(self, hidden_states: Tensor, position_embeddings: Any = None,
                attention_mask: Tensor | None = None, past_key_values: Any = None,
                actual_seq_len: Any = None, **kwargs: Any) -> tuple[Tensor, Tensor | None]:
        """Partition complete visual tokens and restore them around the shared CP algorithm.

        The common CP attention consumes a local BSH token interval and global
        positions/masks. Differentiable gathering restores the complete sequence
        needed by visual residuals and spatial merging.
        """
        if not hasattr(self, "cp_context"):
            raise RuntimeError("Bind vision CP attention before forward")
        length = hidden_states.shape[1]
        if length % self.cp_context.size:
            raise ValueError("Visual token count must be divisible by CP degree")
        local_length = length // self.cp_context.size
        hidden_states = hidden_states.narrow(1, self.cp_context.rank * local_length, local_length).contiguous()
        output, weights = super().forward(hidden_states, position_embeddings, attention_mask,
                                          past_key_values, actual_seq_len, **kwargs)
        output, _ = self.cp_context.gather_sequence(output)
        return output, weights


def OpenPanguVisionAttention(  # pylint: disable=invalid-name
    *, config: Any, module_fqn: str = "", context: Any = None, mesh: Any = None,
) -> nn.Module:
    """Construct shared GQA with replicated external visual tokens."""
    return build_family(OpenPanguVisionAttention, config=config, module_fqn=module_fqn, context=context, mesh=mesh)


def OpenPanguVisionMLP(  # pylint: disable=invalid-name
    *, config: Any, module_fqn: str = "", context: Any = None, mesh: Any = None,
) -> nn.Module:
    """Construct shared SwiGLU with replicated external visual tokens in BSH order."""
    return build_family(OpenPanguVisionMLP, config=config, module_fqn=module_fqn, context=context, mesh=mesh)


register_module_family(replace(
    get_module_family(GroupedQueryAttention), name="openpangu_vision_attention", baseline=OpenPanguVisionAttention,
    variants={
        "local": (
            "hyper_parallel.components.modules.attention.grouped_query_attention."
            "grouped_query_attention.GroupedQueryAttentionModule"
        ),
        "cp": (
            "hyper_parallel.models.openpangu_v2_vl_moe.components.vision_parallel.OpenPanguVisionCPAttentionModule"
        ),
    },
    sharding=vision_block_sharding, parallel_spec=vision_block_parallel_spec,
))
register_module_family(replace(
    get_module_family(SwiGLUMLP), name="openpangu_vision_mlp", baseline=OpenPanguVisionMLP,
    sharding=vision_block_sharding, parallel_spec=vision_block_parallel_spec,
))
