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
"""Consistent row validation within VP groups and pipeline stages."""

from __future__ import annotations

import torch
import torch.distributed as dist

from hyper_parallel.core.utils.communication import differentiable_all_reduce
from hyper_parallel.distributed.mesh import MeshContext
from .partition import VocabPartition


def communication_device(mesh: object) -> torch.device:
    """Use the mesh backend device for control and row staging tensors."""
    return torch.device(getattr(mesh, "device_type", "cpu"))


def stage_reduce_scalar(
    value: torch.Tensor, mesh_context: MeshContext | None, op: dist.ReduceOp = dist.ReduceOp.SUM,
    *, functional: bool = False,
) -> torch.Tensor:
    """Reduce a scalar in mesh-axis order, returning the result for functional graph capture."""
    mesh = getattr(mesh_context, "device_mesh", None)
    if mesh is None:
        return value
    for name in mesh.mesh_dim_names or ():
        axis = mesh[name]
        if axis.size() <= 1:
            continue
        if functional:
            value = differentiable_all_reduce(value, op, axis.get_group())
        else:
            dist.all_reduce(value, op=op, group=axis.get_group())
    return value


def stage_check(local_bad: bool, mesh_context: MeshContext | None) -> bool:
    """Agree on validation failures across a PP stage."""
    mesh = getattr(mesh_context, "device_mesh", None)
    flag = torch.tensor(int(local_bad), device=communication_device(mesh))
    return bool(stage_reduce_scalar(flag, mesh_context, dist.ReduceOp.MAX).item())


def validate_row_ids(
    ids: torch.Tensor, rows: int, partition: VocabPartition, *, owner_local: bool = False,
) -> None:
    """Agree on invalid IDs before entering the next owner collective."""
    if ids.dtype in (torch.int32, torch.int64):
        error = ((ids < 0) | (ids >= rows)).any().to(torch.int32)
    else:
        error = torch.full((), 2, device=ids.device, dtype=torch.int32)
    mesh_context = partition.mesh_context
    if getattr(mesh_context, "device_mesh", None) is not None:
        stage_reduce_scalar(error, mesh_context, dist.ReduceOp.MAX)
    elif partition.vp_size > 1:
        dist.all_reduce(error, op=dist.ReduceOp.MAX, group=partition.vp_group)
    code = error.item()
    if code == 2:
        raise TypeError("VP lookup requires int32 or int64 row IDs")
    if code:
        if owner_local:
            raise IndexError("VP routing delivered a row to the wrong owner")
        raise IndexError("VP lookup requested a row outside its logical table")
