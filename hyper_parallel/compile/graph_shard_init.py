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
"""Storage-free FSDP shard planning for graph-mode model initialization."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.fully_shard.hsdp_param import HSDPParamV2
from hyper_parallel.core.fully_shard.hsdp_utils import ParamModuleInfo
from hyper_parallel.core.fully_shard.utils import FSDPMeshInfo, HSDPMeshInfo, SourceShardMetaInfo
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed._builder.source_shard import SourceShardInfoByFQN
from hyper_parallel.models.external_state import get_model_external_state

if TYPE_CHECKING:
    from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext


@dataclass(frozen=True)
class GraphInitShard:
    """Physical shard and the unsharded source tensor expected by tracing."""

    shape: tuple[int, ...]
    stride: tuple[int, ...]
    degree: int
    rank: int
    group_ranks: tuple[int, ...]
    init_layout: Layout

    @property
    def rows_per_rank(self) -> int:
        """Return the physical row count including padding."""
        return (self.shape[0] + self.degree - 1) // self.degree


def maybe_shard_meta_parameters(
    model: nn.Module,
    mesh: MeshContext | None,
    distributed_setup: DistributedSetup | None,
    source_layouts: SourceShardInfoByFQN | None,
    *,
    is_meta_device: bool,
    load_base_model: bool,
    validate_placement: bool,
    external: Any,
) -> None:
    """Plan local storage when GraphCompiler owns sharded meta initialization.

    Args:
        model: Model after source layout planning.
        mesh: Training mesh.
        distributed_setup: Resolved parallel configuration.
        source_layouts: Existing source placements.
        is_meta_device: Whether the model is still storage-free.
        load_base_model: Whether a pretrained loader owns initialization.
        validate_placement: Whether the planner needs original parameters.
        external: Optional provider managing parameters outside FSDP.
    """
    # HF loaders and providers without joint graph support own materialization.
    # Placement validation needs the planner's original DTensor parameters.
    if not is_meta_device or load_base_model or validate_placement:
        return
    if external is not None and not callable(getattr(external, "joint_graph_context", None)):
        return
    strategy = getattr(distributed_setup, "strategy_config", None)
    if mesh is None or strategy is None or not strategy.requires_grad_sync or strategy.replicate_params:
        return
    if max(strategy.dp_shard_size, strategy.edp_shard_size, mesh.dp_replicate_size) <= 1:
        return
    shard_meta_parameters(model, FSDP2Manager(strategy, mesh), source_layouts)


def _eager_init_layout(parameter, mesh_info, source_layout) -> Layout:
    # Plan on an isolated meta parameter. Eager builds the same layout for
    # random offsets and logical indexed writes such as embedding padding.
    holder = nn.Module()
    holder.register_parameter("weight", nn.Parameter(parameter.detach()))
    source = SourceShardMetaInfo(source_layout[1], tuple(source_layout[0])) if source_layout else None
    plan = HSDPParamV2(holder.weight, ParamModuleInfo(holder, "weight"), mesh_info, source_shard_info=source)
    plan._post_load_hook_handle.remove()  # pylint: disable=protected-access
    return holder.weight.layout


def shard_meta_parameters(
    model: nn.Module, manager: FSDP2Manager, source_layouts: SourceShardInfoByFQN | None,
) -> None:
    """Shrink managed meta parameters using the eager unit ownership map.

    Args:
        model: Model with unmaterialized parameters.
        manager: FSDP unit planner.
        source_layouts: Existing source placements.
    """
    ignored_params = set(getattr(get_model_external_state(model), "parameters", {}).values())
    bindings = manager.parameter_mesh_bindings(model, source_layouts, ignored_params=ignored_params)
    shards = {}
    mesh_infos = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or not parameter.ndim or parameter in ignored_params:
            continue
        # A tensor subclass could dispatch the storage resize through its own layout.
        if not parameter.is_meta or parameter.__class__ is not nn.Parameter:
            raise ValueError(f"Graph shard initialization needs a plain meta parameter for {name}")
        mesh = bindings.get(parameter)
        if mesh is None:
            raise ValueError(f"No FSDP unit owns {name} during graph shard initialization")
        axis = mesh.mesh_dim_names[-1]
        degree = mesh.size(-1)
        if degree > 1 and not parameter.is_contiguous():
            raise ValueError(f"Graph shard initialization needs contiguous parameter {name}")
        if id(mesh) not in mesh_infos:
            mesh_infos[id(mesh)] = (FSDPMeshInfo(mesh=mesh, shard_mesh_dim=0) if mesh.ndim == 1
                                    else HSDPMeshInfo(mesh=mesh, shard_mesh_dim=1, replicate_mesh_dim=0))
        init_layout = _eager_init_layout(parameter, mesh_infos[id(mesh)], (source_layouts or {}).get(name))
        shard = GraphInitShard(tuple(parameter.shape), parameter.stride(), degree, mesh.get_local_rank(axis),
                               tuple(mesh[axis].rank_list), init_layout)
        shards[name] = shard
        # Replicas also need eager's DTensor RNG offsets, but already own the full storage.
        if degree > 1:
            parameter.data = parameter.new_empty((shard.rows_per_rank, *shard.shape[1:]))
    if shards:
        model._graph_init_shards = shards  # pylint: disable=protected-access


@contextmanager
def shard_initialization_context(model: nn.Module) -> Iterator[None]:
    """Initialize through eager DTensor views of the physical graph shards."""
    plans = model._graph_init_shards  # pylint: disable=protected-access
    local_views = {}
    bindings = []
    try:
        for name, shard in plans.items():
            parameter = model.get_parameter(name)
            rows = max(0, min(shard.rows_per_rank, shard.shape[0] - shard.rank * shard.rows_per_rank))
            local = parameter.detach()[:rows]
            init_view = DTensor.from_local_with_layout(local, shard.init_layout, shape=shard.init_layout.tensor_shape)
            local_views[parameter] = nn.Parameter(init_view, requires_grad=parameter.requires_grad)
            with torch.no_grad():
                parameter[rows:].zero_()
        for module in model.modules():
            for attribute, parameter in module.named_parameters(recurse=False, remove_duplicate=False):
                if parameter in local_views:
                    bindings.append((module, attribute, parameter))
                    setattr(module, attribute, local_views[parameter])
        yield
    finally:
        for module, attribute, parameter in bindings:
            setattr(module, attribute, parameter)
        # Tracing and checkpointing only consume plans for physically sharded parameters.
        model._graph_init_shards = {  # pylint: disable=protected-access
            name: shard for name, shard in plans.items() if shard.degree > 1
        }
