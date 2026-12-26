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

"""Category parameter with dtensor."""

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

import torch.distributed as dist

from hyper_parallel.core.optimizer.dtensor_compat import (
    DTensor,
    DeviceMesh,
)


@dataclass(frozen=True)
class ParamLayoutSpec:
    """Tensor rank and the mesh axes that shard its dimensions."""

    tensor_ndim: int

    # Each item is:
    #   (mesh_dim, tensor_dim)
    shard_axes: Tuple[Tuple[int, int], ...]

    @property
    def shard_mesh_dims(self) -> Tuple[int, ...]:
        """Return the mesh dimensions used for sharding."""
        return tuple(mesh_dim for mesh_dim, _ in self.shard_axes)

    @property
    def shard_tensor_dims(self) -> Tuple[int, ...]:
        """Return the tensor dimensions that are sharded."""
        return tuple(tensor_dim for _, tensor_dim in self.shard_axes)

    @property
    def is_last2d_sharded(self) -> bool:
        """Whether any shard axis falls on the last 2 tensor dimensions.

        Newton-Schulz iteration operates on the last 2 dims.
        If either dim is sharded, allgather is needed before NS.
        """
        for _, tensor_dim in self.shard_axes:
            if tensor_dim >= self.tensor_ndim - 2:
                return True
        return False


@dataclass(frozen=True)
class CommDomainKey:
    """Communication-domain key based on mesh dimensions.

    This key describes the communication domain logically by relying on the
    underlying DeviceMesh identifiers and the specific dims involved.
    """

    mesh_shape: Tuple[int, ...]
    mesh_rank_list: Tuple[int, ...]

    shard_mesh_dims: Tuple[int, ...]

    @property
    def has_shard_group(self) -> bool:
        """Check if there are any sharded mesh dimensions."""
        return len(self.shard_mesh_dims) > 0


@dataclass(frozen=True)
class HSDPGroupKey:
    """Final grouping key for HSDP.

    Same key means:
        1. same communication domain;
        2. same tensor ndim;
        3. same shard axis layout.

    Shape is not part of this key.
    """

    comm_key: CommDomainKey
    axis_spec: ParamLayoutSpec


@dataclass
class ParamShardSpec:
    """Per-parameter shard metadata used during HSDP grouping."""

    device_mesh: DeviceMesh
    shard_pgs: Tuple[dist.ProcessGroup, ...]
    axis_spec: ParamLayoutSpec


@dataclass
class ParamRecord:
    """A lightweight parameter record."""

    index: int
    param: DTensor
    shard_meta: Optional["ParamShardMeta"] = None


@dataclass(frozen=True)
class ParamShardStageMeta:
    """Per-stage shard metadata for uneven all-gather and slicing."""

    tensor_dim: int
    shard_size: int
    cur_rank_in_shard_group: int
    rank_shapes: Tuple[Tuple[int, ...], ...]
    split_sizes: Tuple[int, ...]
    pad_shape: Tuple[int, ...]


@dataclass(frozen=True)
class ParamShardMeta:
    """Runtime shard metadata for one DTensor parameter."""

    global_shape: Tuple[int, ...]
    global_numel: int
    local_shape: Tuple[int, ...]
    local_numel: int
    stage_metas: Tuple[ParamShardStageMeta, ...]


@dataclass
class HSDPCommGroup:
    """HSDP communication group.

    Same group means same domain, ndim, and layout.
    Stores sequences of ProcessGroups aligned with mesh dims.
    """

    comm_key: CommDomainKey
    layout_spec: ParamLayoutSpec

    # Tuple of runtime process groups, one for each relevant mesh dimension
    shard_pgs: Tuple[dist.ProcessGroup, ...] = ()

    records: List[ParamRecord] = field(default_factory=list)

    @property
    def params(self) -> List[DTensor]:
        """Return all DTensors within this communication group."""
        return [record.param for record in self.records]

    def add_param(self, index: int, param: DTensor) -> None:
        """Add a parameter record to the group."""
        self.records.append(
            ParamRecord(
                index=index,
                param=param,
            )
        )

    def __len__(self) -> int:
        """Return the number of matrix records in this group."""
        return len(self.records)


def _normalize_tensor_dim(dim: int, tensor_ndim: int) -> int:
    """Normalize tensor dim to non-negative dim."""
    original_dim = dim

    if dim < 0:
        dim += tensor_ndim

    if dim < 0 or dim >= tensor_ndim:
        raise ValueError(
            f"Invalid shard dim {original_dim} for tensor ndim {tensor_ndim}."
        )

    return dim


def extract_param_shard_spec(dtensor: DTensor) -> ParamShardSpec:
    """Extract all shard metadata and native process groups from one DTensor."""
    device_mesh = dtensor.device_mesh
    placements = dtensor.placements
    tensor_ndim = len(dtensor.shape)

    shard_axes: List[Tuple[int, int]] = []
    shard_pgs: List[dist.ProcessGroup] = []

    for mesh_dim_idx, placement in enumerate(placements):
        if placement.is_replicate():
            continue
        if not placement.is_shard():
            raise ValueError(f"Unsupported placement type in HSDP parameter grouping: {type(placement).__name__}.")
        shard_axes.append((mesh_dim_idx, _normalize_tensor_dim(placement.dim, tensor_ndim)))
        shard_pgs.append(device_mesh.get_group(mesh_dim_idx) if hasattr(device_mesh, "get_group") else None)

    axis_spec = ParamLayoutSpec(
        tensor_ndim=tensor_ndim,
        shard_axes=tuple(shard_axes),
    )

    return ParamShardSpec(
        device_mesh=device_mesh,
        shard_pgs=tuple(shard_pgs),
        axis_spec=axis_spec,
    )


def build_comm_domain_key(shard_spec: ParamShardSpec) -> CommDomainKey:
    """Build grouping key utilizing DeviceMesh properties."""
    mesh_rank_list = ()
    if hasattr(shard_spec.device_mesh, "rank_list"):
        mesh_rank_list = tuple(shard_spec.device_mesh.rank_list)

    return CommDomainKey(
        mesh_shape=tuple(getattr(shard_spec.device_mesh, "mesh_shape", None) or shard_spec.device_mesh.mesh.shape),
        mesh_rank_list=mesh_rank_list,
        shard_mesh_dims=shard_spec.axis_spec.shard_mesh_dims,
    )


def group_parameters_for_hsdp(
        params: List[DTensor],
) -> Tuple[List[DTensor], List[HSDPCommGroup]]:
    """Group parameters relying on native DeviceMesh topology."""
    no_comm_params: List[DTensor] = []
    groups: Dict[HSDPGroupKey, HSDPCommGroup] = {}

    for param_index, param in enumerate(params):
        if not isinstance(param, DTensor):
            no_comm_params.append(param)
            continue

        shard_spec = extract_param_shard_spec(param)
        comm_key = build_comm_domain_key(shard_spec)

        if not comm_key.has_shard_group:
            no_comm_params.append(param)
            continue

        group_key = HSDPGroupKey(
            comm_key=comm_key,
            axis_spec=shard_spec.axis_spec,  # ParamLayoutSpec
        )

        if group_key not in groups:
            groups[group_key] = HSDPCommGroup(
                comm_key=comm_key,
                layout_spec=shard_spec.axis_spec,
                shard_pgs=shard_spec.shard_pgs,
            )

        groups[group_key].add_param(param_index, param)

    return no_comm_params, list(groups.values())


@dataclass
class ShardAssignment:
    """One Muon batch with stable membership for shard collectives and swap."""

    all_records: List[ParamRecord]
    layout_spec: ParamLayoutSpec
    shard_pgs: Tuple[dist.ProcessGroup, ...] = ()
    is_shard: bool = field(init=False)
    trainable_records: List[ParamRecord] = field(init=False)

    def __post_init__(self) -> None:
        """Keep frozen parameters in the schedule but exclude them from updates."""
        self.is_shard = self.layout_spec.is_last2d_sharded
        self.trainable_records = [record for record in self.all_records if record.param.requires_grad]

    @property
    def trainable_params(self) -> List[DTensor]:
        """Return parameters participating in the update."""
        return [record.param for record in self.trainable_records]

    @property
    def all_params(self) -> List[DTensor]:
        """Return the complete batch in schedule order."""
        return [record.param for record in self.all_records]


def build_owner_by_size(
        records: List[ParamRecord],
        shard_sizes: Tuple[int, ...],
) -> Dict[int, Tuple[int, ...]]:
    """Assign trainable matrices to Newton-Schulz compute ranks across the shard grid."""
    if not records:
        return {}

    if not shard_sizes:
        return {record.index: () for record in records}

    dim_ranges = [range(s) for s in shard_sizes]
    all_coords = list(itertools.product(*dim_ranges))

    sorted_records = sorted(
        records,
        key=lambda record: (-record.param.numel(), record.index),
    )

    # The greedy strategy assigns the task to the node with the lowest load.
    coord_loads = {coord: 0 for coord in all_coords}
    owner_by_index: Dict[int, Tuple[int, ...]] = {}

    for record in sorted_records:
        best_coord = min(
            all_coords,
            key=lambda c: (coord_loads[c], c),
        )

        owner_by_index[record.index] = best_coord
        coord_loads[best_coord] += record.param.numel()

    return owner_by_index
