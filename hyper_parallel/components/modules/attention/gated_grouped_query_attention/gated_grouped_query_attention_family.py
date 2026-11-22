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
    gqa_local_parallel_spec, gqa_sharding, validate_gqa_family,
)
from .gated_grouped_query_attention import GatedGroupedQueryAttentionModule


def _build_local(
    *, config: Any = None, module: nn.Module | None = None, module_fqn: str = "", context: Any = None,
    overlap: bool = False, ulysses_degree: int | None = None,
    fuse_qkv: bool = True, use_fused_ops: bool = True,
    qk_norm_cast_order: str | None = None, qk_norm_scale_kind: str | None = None,
) -> nn.Module:
    """Build gated math; shared layout binding handles TP/SP."""
    del module_fqn, context, overlap, ulysses_degree
    return GatedGroupedQueryAttentionModule(config=config, module=module, fuse_qkv=fuse_qkv,
                                            use_fused_ops=use_fused_ops, qk_norm_cast_order=qk_norm_cast_order,
                                            qk_norm_scale_kind=qk_norm_scale_kind)


@module_replacement
def GatedGroupedQueryAttention(  # pylint: disable=invalid-name
    *, config: Any = None, module: nn.Module | None = None, module_fqn: str = "",
    context: Any = None, mesh: Any = None, overlap: bool = False, ulysses_degree: int | None = None,
    fuse_qkv: bool = True, use_fused_ops: bool = True,
    qk_norm_cast_order: str | None = None, qk_norm_scale_kind: str | None = None,
) -> nn.Module:
    """Build mandatory gated GQA; CP topology selects the class, overlap only selects scheduling.

    Args:
        config: Native dimensions/options; mutually exclusive with module. Q/K RMSNorm is opt-in via qk_norm.
        module: Source attention with the supported projection and checkpoint layout.
        module_fqn: Source module path supplied by replacement.
        context: Logical parallel configuration, independent of concrete process groups.
        mesh: Existing job mesh, borrowed by the shared execution binder.
        fuse_qkv: Pack Q/gate, K and V together; False preserves independent source matrices.
        use_fused_ops: Use fused NPU normalization and rotary kernels.
        qk_norm_cast_order: Source Q/K RMSNorm rounding boundary; native construction defaults to after_weight.
        qk_norm_scale_kind: Source Q/K scale or offset representation; native construction defaults to scale.
        overlap: Submit ready Q/K/V transfers before independent projection stages.
        ulysses_degree: Head-parallel CP factor; 1 selects KV AG, None selects pure Ulysses.

    Returns:
        The local or CP member with fixed parameter names and family provenance.
    """
    return build_family(GatedGroupedQueryAttention, config=config, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh, overlap=overlap, ulysses_degree=ulysses_degree,
                        fuse_qkv=fuse_qkv, use_fused_ops=use_fused_ops,
                        qk_norm_cast_order=qk_norm_cast_order, qk_norm_scale_kind=qk_norm_scale_kind)


register_module_family(ModuleFamily(
    name="gated_grouped_query_attention", baseline=GatedGroupedQueryAttention,
    variants={"local": (
        "hyper_parallel.components.modules.attention.gated_grouped_query_attention."
        "gated_grouped_query_attention_family._build_local"
    ),
    "cp": (
        "hyper_parallel.components.modules.attention.gated_grouped_query_attention."
        "cp_gated_grouped_query_attention.CPGatedGroupedQueryAttentionModule"
    )},
    default_variant="local", parallel_axis="cp",
    variant_rules=(VariantRule({"parallel": True}, "cp"),),
    sharding=gqa_sharding, validate=validate_gqa_family, parallel_spec=gqa_local_parallel_spec,
))
