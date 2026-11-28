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
"""Gated GQA family with a mandatory per-query-head sigmoid gate."""

from __future__ import annotations

from typing import Any

from torch import nn

from hyper_parallel.components.modules.module_family import (
    ModuleFamily, VariantRule, build_family, register_module_family,
)
from hyper_parallel.models.replacement import module_replacement


from ..grouped_query_attention.grouped_query_attention_family import (
    _store_gqa_cp_options, gqa_local_parallel_spec, gqa_sharding, validate_gqa_family,
)
from .gated_grouped_query_attention import GatedGroupedQueryAttentionModule


def _build_local(
    *, config: Any = None, module: nn.Module | None = None, module_fqn: str = "", context: Any = None,
    fuse_qkv: bool = True, use_fused_ops: bool = True,
    qk_norm_scale_kind: str | None = None,
) -> nn.Module:
    """Build gated math; shared layout binding handles TP/SP."""
    del module_fqn, context
    return GatedGroupedQueryAttentionModule(config=config, module=module, fuse_qkv=fuse_qkv,
                                            use_fused_ops=use_fused_ops,
                                            qk_norm_scale_kind=qk_norm_scale_kind)


@module_replacement
def GatedGroupedQueryAttention(  # pylint: disable=invalid-name
    *, config: Any = None, module: nn.Module | None = None, module_fqn: str = "",
    context: Any = None, mesh: Any = None, fuse_qkv: bool = True,
    use_fused_ops: bool = True,
    qk_norm_scale_kind: str | None = None,
    ulysses_cp_size: int | None = None, ulysses_cp_strategy: str | None = None,
    kv_cp_size: int | None = None, kv_cp_strategy: str | None = None,
    ring_cp_size: int | None = None, ring_cp_strategy: str | None = None,
    ring_cp_load_balance: bool | str | None = None,
    cp_comm_overlap: bool | None = None, prune_documents: bool | None = None,
) -> nn.Module:
    """Build gated GQA; module-level CP overrides are stored on its attention config.

    Args:
        config: Native dimensions/options; mutually exclusive with module. Q/K RMSNorm is opt-in via qk_norm.
        module: Source attention with the supported projection and checkpoint layout.
        module_fqn: Source module path supplied by replacement.
        context: Logical parallel configuration, independent of concrete process groups.
        mesh: Existing job mesh, borrowed by the shared execution binder.
        fuse_qkv: Use grouped Q/K/V/gate rows or preserve separate source projections.
        use_fused_ops: Fuse RoPE; Norm and attention keep their selected implementations.
        qk_norm_scale_kind: Stored scale or offset representation; None retains source or config policy.
        ulysses_cp_size: Number of ranks exchanging sequence for heads.
        ulysses_cp_strategy: Currently only ``alltoall`` is supported.
        kv_cp_size: Number of ranks in the original KV AllGather domain.
        kv_cp_strategy: Currently only ``allgather`` is supported.
        ring_cp_size: Number of ranks in Ring; may combine with Ulysses.
        ring_cp_strategy: Currently only ``p2p`` is supported.
        ring_cp_load_balance: Optional ``zigzag`` balancing for Ring query work.
        cp_comm_overlap: Submit supported CP communications asynchronously.
        prune_documents: Prune unused packed-document KV routes in Ring mode.

    Returns:
        The local or CP member with fixed parameter names and family provenance.
    """
    _store_gqa_cp_options(config, module, {
        "ulysses_cp_size": ulysses_cp_size,
        "ulysses_cp_strategy": ulysses_cp_strategy,
        "kv_cp_size": kv_cp_size,
        "kv_cp_strategy": kv_cp_strategy,
        "ring_cp_size": ring_cp_size,
        "ring_cp_strategy": ring_cp_strategy,
        "ring_cp_load_balance": ring_cp_load_balance,
        "cp_comm_overlap": cp_comm_overlap,
        "prune_documents": prune_documents,
    })
    return build_family(GatedGroupedQueryAttention, config=config, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh, fuse_qkv=fuse_qkv, use_fused_ops=use_fused_ops,
                        qk_norm_scale_kind=qk_norm_scale_kind)


register_module_family(ModuleFamily(
    name="gated_grouped_query_attention", baseline=GatedGroupedQueryAttention,
    variants={"local": (
        "hyper_parallel.components.modules.attention.gated_grouped_query_attention."
        "gated_grouped_query_attention_family._build_local"
    ),
    "cp": (
        "hyper_parallel.components.modules.attention.gated_grouped_query_attention."
        "cp_gated_grouped_query_attention.build_cp_gated_grouped_query_attention"
    )},
    default_variant="local", parallel_axis="cp",
    variant_rules=(VariantRule({"parallel": True}, "cp"),),
    sharding=gqa_sharding, validate=validate_gqa_family, parallel_spec=gqa_local_parallel_spec,
))
