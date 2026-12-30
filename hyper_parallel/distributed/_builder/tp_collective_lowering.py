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
"""Lower TP placement transitions to differentiable local-tensor collectives."""

import logging
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch
import torch.distributed as dist

from hyper_parallel.core.dtensor.placement_types import Partial, Placement, Replicate, Shard
from hyper_parallel.core.utils import communication

logger = logging.getLogger(__name__)


def classify_tp_transition(
    src: Sequence[Placement],
    dst: Sequence[Placement],
    mesh_dim_names: Sequence[str],
) -> Optional[dict]:
    """Classify one placement transition for the TP collective path.

    Single source of truth shared by the runtime lowerer
    (``TPCollectiveLowerer``) and the codegen boundary-form classifier
    (``hyper_parallel.codegen.plan.boundary_forms``), so the emit-time form
    decision and the install-time lowering can never disagree about what a
    transition means.

    Args:
        src: Source placements aligned to ``mesh_dim_names``.
        dst: Target placements aligned to ``mesh_dim_names``.
        mesh_dim_names: Axis names the placements resolve against.

    Returns:
        ``{"kind": "identity"}`` when no communication is needed;
        ``{"kind": "all_gather", "tensor_dim": d}`` for Shard -> Replicate on
        the tp axis; ``{"kind": "all_reduce", "reduce_op": "sum"}`` for
        Partial -> Replicate; ``{"kind": "local_shard", "tensor_dim": d}``
        for Replicate -> Shard; ``{"kind": "reduce_scatter", "tensor_dim": d,
        "reduce_op": "sum"}`` for Partial -> Shard; ``None`` when the
        transition is not lowerable on this path (a non-tp axis differs, the
        placement pair is unsupported, or the reduce op is not ``sum``).
    """
    if tuple(src) == tuple(dst):
        return {"kind": "identity"}
    if "tp" not in mesh_dim_names:
        return None
    tp_axis = tuple(mesh_dim_names).index("tp")
    if any(
        axis != tp_axis and src_placement != dst_placement
        for axis, (src_placement, dst_placement) in enumerate(zip(src, dst))
    ):
        return None

    src_tp = src[tp_axis]
    dst_tp = dst[tp_axis]
    if isinstance(src_tp, Replicate) and isinstance(dst_tp, Shard):
        return {"kind": "local_shard", "tensor_dim": dst_tp.dim}
    if isinstance(src_tp, Shard) and isinstance(dst_tp, Replicate):
        return {"kind": "all_gather", "tensor_dim": src_tp.dim}
    if isinstance(src_tp, Partial):
        if src_tp.reduce_op != "sum":
            return None
        if isinstance(dst_tp, Replicate):
            return {"kind": "all_reduce", "reduce_op": "sum"}
        if isinstance(dst_tp, Shard):
            return {
                "kind": "reduce_scatter",
                "tensor_dim": dst_tp.dim,
                "reduce_op": "sum",
            }
    return None


@dataclass
class TPExecutionOp:
    """Executable local-tensor operation for one TP placement transition."""

    kind: str
    group: object
    group_size: int
    group_rank: int
    tensor_dim: Optional[int] = None
    reduce_op: str = "sum"

    def _local_shard(self, tensor: torch.Tensor) -> torch.Tensor:
        """Select just this rank's view for even splits, preserving chunk semantics otherwise."""
        # Autograd forbids in-place writes through a split output, even
        # when there is only one chunk. A narrow view lacks this protection.
        if tensor.requires_grad:
            return torch.chunk(tensor, self.group_size, dim=self.tensor_dim)[self.group_rank]
        if self.group_size == 1 and self.group_rank == 0:
            tensor.size(self.tensor_dim)
            return tensor.view_as(tensor)
        length = tensor.size(self.tensor_dim)
        if length % self.group_size or not 0 <= self.group_rank < self.group_size:
            return torch.chunk(tensor, self.group_size, dim=self.tensor_dim)[self.group_rank]
        width = length // self.group_size
        return tensor.narrow(self.tensor_dim, self.group_rank * width, width)

    def execute(self, tensor: Any) -> Any:
        """Execute the differentiable operation selected during lowering.

        Args:
            tensor: Local input tensor before the TP layout transition.

        Returns:
            Local tensor in the destination placement.
        """
        if self.kind == "local_shard":
            return self._local_shard(tensor)
        if self.group_size == 1 and self.group_rank == 0 and self.reduce_op == "sum":
            # A collective owns its output even when it can skip communication.
            # contiguous() would alias an already contiguous input.
            if self.kind == "all_reduce":
                return tensor.clone(memory_format=torch.contiguous_format)
            if self.kind in ("all_gather", "reduce_scatter", "all_reduce_shard"):
                tensor.size(self.tensor_dim)
                result = tensor.clone(memory_format=torch.contiguous_format)
                if self.kind != "all_gather" and result.requires_grad:
                    return self._local_shard(result)
                return result
        if self.kind == "all_gather":
            return communication.differentiable_all_gather_concat(
                tensor,
                self.group,
                self.group_size,
                self.tensor_dim,
            )
        if self.kind == "all_reduce":
            return communication.differentiable_all_reduce(
                tensor,
                self.reduce_op,
                self.group,
            )
        if self.kind == "reduce_scatter":
            return communication.differentiable_reduce_scatter(
                tensor,
                self.group_size,
                self.tensor_dim,
                self.reduce_op,
                self.group,
            )
        if self.kind == "all_reduce_shard":
            reduced = communication.differentiable_all_reduce(
                tensor,
                self.reduce_op,
                self.group,
            )
            return self._local_shard(reduced)
        raise ValueError(f"Unsupported TP execution operation: {self.kind!r}")


@dataclass(frozen=True)
class TPCollectiveLowerer:
    """Lower supported TP-only placement differences to execution operations."""

    mesh_dim_names: tuple[str, ...]
    group: object
    group_size: int
    group_rank: int
    backend: str

    def __call__(
        self,
        src: Sequence[Placement],
        dst: Sequence[Placement],
    ) -> Optional[TPExecutionOp]:
        """Return an execution operation or ``None`` for the generic fallback."""
        result = classify_tp_transition(src, dst, self.mesh_dim_names)
        if result is None or result["kind"] == "identity":
            return None
        return self.execution_op(
            result["kind"],
            tensor_dim=result.get("tensor_dim"),
            reduce_op=result.get("reduce_op", "sum"),
        )

    def execution_op(
        self,
        kind: str,
        tensor_dim: Optional[int] = None,
        reduce_op: str = "sum",
    ) -> TPExecutionOp:
        """Build an execution operation using the native backend's lowering."""
        # Gloo has no reduce_scatter: lower to all_reduce + local chunk, the
        # same remap is used by placement-driven and explicit operation callers.
        if kind == "reduce_scatter" and "gloo" in self.backend:
            kind = "all_reduce_shard"
        return TPExecutionOp(
            kind=kind,
            group=self.group,
            group_size=self.group_size,
            group_rank=self.group_rank,
            tensor_dim=tensor_dim,
            reduce_op=reduce_op,
        )


def create_tp_collective_lowerer(
    mesh: Any,
    mesh_dim_names: Sequence[str],
    *,
    collective_backend: Optional[str] = None,
) -> Optional[TPCollectiveLowerer]:
    """Resolve immutable TP runtime metadata and create the boundary lowerer."""
    mesh_dim_names = tuple(mesh_dim_names)
    if "tp" not in mesh_dim_names:
        return None

    tp_mesh = mesh if mesh_dim_names == ("tp",) else mesh["tp"]
    group = tp_mesh.get_group()
    mesh_ranks = tuple(tp_mesh.rank_list)
    group_ranks = tuple(dist.get_process_group_ranks(group))
    if mesh_ranks != group_ranks:
        logger.warning(
            "TP mesh rank order %s differs from process group rank order %s; "
            "falling back to DTensor redistribution.",
            mesh_ranks,
            group_ranks,
        )
        return None

    backend = collective_backend or dist.get_backend(group)
    return TPCollectiveLowerer(
        mesh_dim_names=mesh_dim_names,
        group=group,
        group_size=tp_mesh.size(),
        group_rank=tp_mesh.get_local_rank(),
        backend=str(backend).lower(),
    )


__all__ = [
    "TPCollectiveLowerer",
    "TPExecutionOp",
    "classify_tp_transition",
    "create_tp_collective_lowerer",
]
