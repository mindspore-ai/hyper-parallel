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
"""Device-table Engram replacement entry point and family registration."""
from __future__ import annotations

from collections.abc import Mapping
from itertools import product
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules.engram.engram import (
    EngramModule, _LocalRowEmbedding, _ReplicatedProjection, engram_sharding,
)
from hyper_parallel.components.modules.engram.host_engram import HostEngramModule
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.components.modules.module_family import (
    ModuleFamily, SelectorSpec, VariantRule, build_family, register_module_family,
)
from hyper_parallel.models.replacement import module_replacement


@module_replacement
def Engram(  # pylint: disable=invalid-name
    config: Any = None, layer_idx: int | None = None, *, module: nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None, mesh: Any = None,
) -> nn.Module:
    """Select host/device table storage independently of operator choice and full-module placement."""
    return build_family(Engram, config=config, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh, layer_idx=layer_idx)


def _map_engram_options(
    *, config: Any, module: nn.Module | None, **_: Any,
) -> dict[str, Any]:
    """Read the storage selector and Host table limits from the original configuration."""
    owners = (config, getattr(module, "config", None), module)
    options = {}
    for field, option in (
        ("engram_storage_backend", "engram_storage_backend"),
        ("engram_max_pending_entries", "max_pending_entries"),
        ("engram_max_sparse_rows_per_step", "max_sparse_rows_per_step"),
    ):
        for owner in owners:
            value = owner.get(field) if isinstance(owner, Mapping) else getattr(owner, field, None)
            if value is not None:
                options[option] = value
                break
    if isinstance(getattr(module, "embed", None), HostEngramTable):
        options.setdefault("engram_storage_backend", "host")
    return options


def _build_engram(
    member: type[EngramModule], *, config: Any, module: nn.Module | None, context: Mapping[str, Any],
    layer_idx: int | None = None, engram_storage_backend: str | None = None, **table_limits: int,
) -> EngramModule:
    """Construct the selected member or reuse an existing layer's state."""
    del context, engram_storage_backend
    if module is None:
        if layer_idx is None:
            raise TypeError("Engram requires layer_idx for direct construction")
        return member(config, layer_idx)
    if layer_idx is not None:
        raise TypeError("Engram layer_idx is only used to construct a new layer")

    source = module
    required = ("hash_mapping", "embed", "wkv", "q_weight", "k_weight")
    missing = [name for name in required if not hasattr(source, name)]
    if missing:
        raise TypeError(f"Engram source is missing required attributes: {missing}")

    embedding_dim = source.embed.weight.shape[1]
    config = SimpleNamespace(
        hidden_size=int(source.hidden_size), hc_mult=int(source.hc_mult), embedding_dim=embedding_dim,
        eps=float(source.eps), clamp_value=float(source.clamp_value), hash_mapping=source.hash_mapping,
        logical_num_embeddings=int(source.logical_num_embeddings),
        padded_num_embeddings=int(source.padded_num_embeddings),
        _hash_columns=source.wkv.in_features // embedding_dim,
    )
    # The source already owns the hash mapping and the full table weight.
    with torch.device("meta"):
        result = member(config, int(source.layer_id))
    result.embed = _LocalRowEmbedding.adopt(source.embed) if isinstance(source.embed, nn.Embedding) else source.embed
    result.wkv = _ReplicatedProjection.adopt(source.wkv)
    result.q_weight = source.q_weight
    result.k_weight = source.k_weight
    result.train(source.training)
    if isinstance(result, HostEngramModule) and not isinstance(result.embed, HostEngramTable):
        # Direct and replacement builds share the meta-weight validation and wrapping.
        result._use_host_table(**table_limits)  # pylint: disable=protected-access
    return result


register_module_family(ModuleFamily(
    name="engram", baseline=Engram, allow_identical_override=True,
    variants={"local": "hyper_parallel.components.modules.engram.engram.EngramModule",
              "host": "hyper_parallel.components.modules.engram.host_engram.HostEngramModule"},
    selector_specs={"engram_storage_backend": SelectorSpec(str, "device")},
    default_variant="local", sharding=engram_sharding,
    topology_axes=("vp", "cp", "tp"),
    variant_rules=tuple(
        VariantRule(
            {"engram_storage_backend": backend, "parallel": False, "vp": vp, "cp": cp, "tp": tp},
            variant,
        )
        for backend, variant in (("device", "local"), ("host", "host"))
        for vp, cp, tp in product((False, True), repeat=3)
        if backend == "host" or vp or cp or tp
    ),
    option_mapper=_map_engram_options, member_builder=_build_engram,
))
