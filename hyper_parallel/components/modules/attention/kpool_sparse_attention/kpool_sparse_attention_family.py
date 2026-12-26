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
"""Complete KPoolSparseAttention family; math and operator selection stay independent."""
from __future__ import annotations

from typing import Any

from torch import nn

from hyper_parallel.components.modules.module_family import (
    ModuleFamily, VariantRule, build_family, register_module_family,
)
from hyper_parallel.models.replacement import module_replacement
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.distributed._builder.family_layout import validate_tp_boundary

from .kpool_sparse_attention import KPoolSparseAttentionModule
from .cp_kpool_sparse_attention import _TPKPoolSparseAttentionModule


@module_replacement
def KPoolSparseAttention(  # pylint: disable=invalid-name
        *, config: Any = None, module: nn.Module | None = None, layer_idx: int = 0,
        module_fqn: str = '', context: Any = None, mesh: Any = None,
        indexer_loss_coeff: float = 0.0, overlap: bool = False) -> nn.Module:
    """Construct from config or preserve source parameters; CP selects the local-Q/global-KV AG member."""
    if not isinstance(overlap, bool):
        raise TypeError("overlap must be a bool")
    return build_family(KPoolSparseAttention, config=config, module=module, layer_idx=layer_idx, module_fqn=module_fqn,
                        context=context, mesh=mesh, indexer_loss_coeff=indexer_loss_coeff, overlap=overlap)


def validate_kpool_family(*, config: Any, module: Any, context: Any, member: Any) -> None:
    """Validate complete head groups before allocating or sharding Parameters."""
    del context
    config = module.config if module is not None else config
    tp = member.axis_sizes["tp"]
    if config.num_attention_heads % tp:
        raise ValueError("KPool attention heads must be divisible by TP")


def _build_local(*, config: Any = None, module: nn.Module | None = None, layer_idx: int = 0,
                 module_fqn: str = "", context: Any = None,
                 indexer_loss_coeff: float = 0.0, overlap: bool = False) -> nn.Module:
    """Keep standalone math local and select TP's internal teacher reduction when requested."""
    del module_fqn, overlap
    implementation = (_TPKPoolSparseAttentionModule if (context or {}).get("tp_size", 1) > 1
                      else KPoolSparseAttentionModule)
    return implementation(config=config, module=module, layer_idx=layer_idx,
                          indexer_loss_coeff=indexer_loss_coeff)


def kpool_sharding(*, module: nn.Module, module_fqn: str, member: Any, context: Any) -> ModuleShardingSpec:
    """Shard main heads and keep the complete indexer replicated; CP owns token shards."""
    del module_fqn, member
    placements = {axis: Replicate() for axis in context.mesh_dim_names if axis in context.axis_sizes}
    tokens = dict(placements)
    if context.axis_sizes.get("cp", 1) > 1:
        tokens["cp"] = Shard(1)
    tp = context.axis_sizes.get("tp", 1)
    params = {}
    for name, _ in module.named_parameters():
        child = name.split(".", 1)[0]
        if child in ("q_b_proj", "kv_b_proj"):
            role = Shard(0)
        elif name == "o_proj.weight":
            role = Shard(1)
        elif name == "o_proj.bias" or child in (
                "q_a_proj", "q_a_layernorm", "kv_a_proj_with_mqa", "kv_a_layernorm", "indexer"):
            role = Replicate()
        else:
            raise ValueError(f"Undeclared KPOOL parameter: {name}")
        params[name] = dict(placements)
        if tp > 1:
            params[name]["tp"] = role
    if tp > 1 and context.sequence_parallel:
        tokens["tp"] = Shard(1)
    compute_input, compute_output = dict(tokens), dict(tokens)
    if tp > 1:
        compute_input["tp"], compute_output["tp"] = Replicate(), Partial()
    return ModuleShardingSpec(params=params,
                              in_src={"hidden_states": tokens}, in_dst={"hidden_states": compute_input},
                              out_src={"output": compute_output}, out_dst={"output": dict(tokens)},
                              out_names=("output", "attention_weights", "routes"), is_boundary=True)


def validate_kpool_layout(*, module: nn.Module, sharding: Any, context: Any) -> None:
    """Validate projection roles and framework-owned token boundaries."""
    expected = kpool_sharding(module=module, module_fqn="", member=None, context=context)
    validate_tp_boundary(sharding, expected, name="pooled sparse attention")


def kpool_parallel_spec(*, module: nn.Module, member: Any) -> ParallelModuleSpec:
    """Select local layout validation or binding to the framework-owned CPContext."""
    kind = "cp" if member.axis_sizes["cp"] > 1 else "mesh" if member.axis_sizes["tp"] > 1 else "none"
    del module
    arguments = ("hidden_states",)
    return ParallelModuleSpec("attention.kpool_sparse_attention", kind,
                              {"forward": arguments} if kind != "none" else {}, validate_kpool_layout)


register_module_family(ModuleFamily(
    name='kpool_sparse_attention', baseline=KPoolSparseAttention,
    variants={'local': ('hyper_parallel.components.modules.attention.kpool_sparse_attention.'
                        'kpool_sparse_attention_family._build_local'),
              'cp': ('hyper_parallel.components.modules.attention.kpool_sparse_attention.'
                     'cp_kpool_sparse_attention.CPKPoolSparseAttentionModule')},
    default_variant='local', parallel_axis='cp',
    variant_rules=(VariantRule({'parallel': True}, 'cp'),),
    validate=validate_kpool_family, sharding=kpool_sharding, parallel_spec=kpool_parallel_spec,
))
