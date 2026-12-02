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
"""Training-flow optimizer patches for FakeTensor dry-run."""

from contextvars import ContextVar
from itertools import product
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.core.dtensor.layout import Layout, infer_slice_area_by_layout
from hyper_parallel.core.optimizer import muon, muon_shard, optimizer as optimizer_module
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.core.optimizer.optimizer import BaseDistributedOptimizer

_MUON_LAYOUT_STAGE_STATE: ContextVar[Any] = ContextVar(
    "dryrun_muon_layout_stage_state",
    default=None,
)


def install_fake_subgroup_patch() -> None:
    """Create optimizer replica subgroups directly on PyTorch's fake backend."""
    if getattr(BaseDistributedOptimizer, "_dryrun_subgroup_patched", False):
        return
    original = BaseDistributedOptimizer._get_or_create_sub_pg

    def get_or_create_sub_pg(
            self: Any,
            parent_pg: dist.ProcessGroup,
            sub_size: int,
    ) -> dist.ProcessGroup:
        """Create optimizer replica subgroups directly on the fake backend."""
        if optimizer_module.dist.get_backend(parent_pg) != "fake":
            return original(self, parent_pg, sub_size)
        parent_ranks = tuple(sorted(optimizer_module.dist.get_process_group_ranks(parent_pg)))
        cache_key = (parent_ranks, sub_size)
        cached = self._split_sub_pg_cache.get(cache_key)
        if cached is not None:
            for subgroup in cached.values():
                if subgroup is not None:
                    return subgroup

        rank = optimizer_module.dist.get_rank()
        subgroups = {}
        local_group = None
        for index in range(len(parent_ranks) // sub_size):
            ranks = list(parent_ranks[index * sub_size:(index + 1) * sub_size])
            if rank not in ranks:
                subgroups[index] = None
                continue
            local_group = optimizer_module.dist.new_group(ranks=ranks, use_local_synchronization=True)
            subgroups[index] = local_group
        self._split_sub_pg_cache[cache_key] = subgroups
        if local_group is None:
            raise RuntimeError(f"Rank {rank} is absent from optimizer subgroup {parent_ranks}")
        return local_group

    BaseDistributedOptimizer._get_or_create_sub_pg = get_or_create_sub_pg
    BaseDistributedOptimizer._dryrun_subgroup_patched = True


def _infer_gather_rank_shapes(
        layout: Layout,
        global_shape: tuple[int, ...],
        coordinate: tuple[int, ...],
        shard_axes: tuple[tuple[int, int], ...],
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Derive successive all-gather shapes purely from DTensor slice geometry."""
    shapes = {}
    for rank, mesh_coordinate in enumerate(
            product(*(range(size) for size in layout.mesh_shape))
    ):
        area = infer_slice_area_by_layout(layout, rank, global_shape)
        shapes[mesh_coordinate] = tuple(end - start for start, end in area)
    result = []
    for mesh_dim, tensor_dim in shard_axes:
        group_size = layout.mesh_shape[mesh_dim]
        peers = [
            coordinate[:mesh_dim] + (rank,) + coordinate[mesh_dim + 1:]
            for rank in range(group_size)
        ]
        result.append(tuple(shapes[peer] for peer in peers))
        next_shapes = {}
        for key, shape in shapes.items():
            group_peers = [
                key[:mesh_dim] + (rank,) + key[mesh_dim + 1:]
                for rank in range(group_size)
            ]
            output = list(shape)
            output[tensor_dim] = sum(shapes[peer][tensor_dim] for peer in group_peers)
            next_shapes[key] = tuple(output)
        shapes = next_shapes
    return tuple(result)


def install_muon_metadata_patch() -> None:
    """Supply FakeTensor Muon shard metadata without modifying optimizer code."""
    if getattr(muon_shard, "_dryrun_metadata_patched", False):
        return
    original_build = muon_shard.build_param_shard_metadata_for_group
    original_all_gather = muon_shard._allgather_shapes_for_group

    def all_gather_shapes_for_group(
            local_shapes: list[tuple[int, ...]],
            shard_pg: Any,
            shard_size: int,
            device: torch.device,
    ) -> list[list[tuple[int, ...]]]:
        """Answer Muon gather shapes from the staged layout geometry."""
        state = _MUON_LAYOUT_STAGE_STATE.get()
        if state is None:
            return original_all_gather(local_shapes, shard_pg, shard_size, device)
        layout_shapes, stage = state
        _MUON_LAYOUT_STAGE_STATE.set((layout_shapes, stage + 1))
        return [
            [stages[stage][rank] for stages in layout_shapes]
            for rank in range(shard_size)
        ]

    def build_param_shard_metadata_for_group(hsdp_group: Any) -> dict[Any, Any]:
        """Derive Muon gather metadata from parameter layouts, including empty shards."""
        layout_spec = hsdp_group.layout_spec
        if (
                layout_spec is None
                or not layout_spec.shard_axes
                or not hsdp_group.records
                or not all(
                    isinstance(getattr(record.param, "layout", None), Layout)
                    for record in hsdp_group.records
                )
        ):
            return original_build(hsdp_group)
        layout_shapes = []
        for record in hsdp_group.records:
            parameter = record.param
            coordinate = tuple(parameter.device_mesh.get_coordinate())
            stages = _infer_gather_rank_shapes(
                parameter.layout,
                tuple(parameter.shape),
                coordinate,
                layout_spec.shard_axes,
            )
            inferred = stages[0][coordinate[layout_spec.shard_axes[0][0]]]
            local_shape = tuple(to_local_if_dtensor(parameter.data).shape)
            if inferred != local_shape:
                raise ValueError(
                    f"Muon shard shape disagrees with layout: inferred={inferred}, "
                    f"local={local_shape}, global={tuple(parameter.shape)}"
                )
            layout_shapes.append(stages)
        token = _MUON_LAYOUT_STAGE_STATE.set((layout_shapes, 0))
        try:
            return original_build(hsdp_group)
        finally:
            _MUON_LAYOUT_STAGE_STATE.reset(token)

    muon_shard.build_param_shard_metadata_for_group = build_param_shard_metadata_for_group
    muon.build_param_shard_metadata_for_group = build_param_shard_metadata_for_group
    muon_shard._allgather_shapes_for_group = all_gather_shapes_for_group
    muon_shard._dryrun_metadata_patched = True


def install_optimizer_patches() -> None:
    """Install all optimizer-related training-flow patches for dry-run."""
    install_fake_subgroup_patch()
    install_muon_metadata_patch()


__all__ = [
    "install_fake_subgroup_patch",
    "install_muon_metadata_patch",
    "install_optimizer_patches",
]
