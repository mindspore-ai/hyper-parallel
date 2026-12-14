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
"""Owner intervals and borrowed process groups for vocabulary tables."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import torch.distributed as dist

from hyper_parallel.distributed.mesh import MeshContext, validate_vocab_degree


@dataclass(frozen=True)
class VocabPartition:
    """Describe a single table's logical range and owner-local physical interval."""

    logical_rows: int
    physical_rows: int
    vp_size: int = 1
    vp_rank: int = 0
    vp_group: dist.ProcessGroup | None = None
    mesh_context: MeshContext | None = None

    def __post_init__(self) -> None:
        """Validate geometry and verify the coordinates of any borrowed group."""
        validate_vocab_degree("vp_size", self.vp_size)
        if any(isinstance(value, bool) or not isinstance(value, Integral)
               for value in (self.logical_rows, self.physical_rows, self.vp_rank)):
            raise ValueError("VP row counts and local rank must be integers")
        if not 0 < self.logical_rows <= self.physical_rows or self.physical_rows % self.vp_size:
            raise ValueError(
                f"VP requires 0 < logical rows ({self.logical_rows}) <= physical rows ({self.physical_rows}) "
                f"and physical rows divisible by vp_size={self.vp_size}"
            )
        if not 0 <= self.vp_rank < self.vp_size:
            raise ValueError(f"VP rank {self.vp_rank} is outside vp_size={self.vp_size}")
        if self.vp_size > 1 and self.vp_group is None:
            raise ValueError("VP routing requires an explicit process group")
        if self.vp_group is not None and (
            self.vp_group.size() != self.vp_size or self.vp_group.rank() != self.vp_rank
        ):
            raise ValueError("VP process group size or local rank does not match the partition")
        if self.mesh_context is not None and getattr(self.mesh_context, "vp_size", self.vp_size) != self.vp_size:
            raise ValueError("VP partition degree does not match the job mesh")
        if self.mesh_context is not None and self.vp_size > 1:
            vp_mesh = getattr(self.mesh_context, "vp_mesh", None)
            if vp_mesh is None or vp_mesh.get_group() is not self.vp_group:
                raise ValueError("VP partition must use the job's VP process group")

    @classmethod
    def from_mesh(
        cls, mesh_context: MeshContext | None, logical_rows: int, physical_rows: int,
    ) -> VocabPartition:
        """Use a prebuilt VP view to bind this table to the local owner."""
        vp_size = getattr(mesh_context, "vp_size", 1)
        if vp_size == 1:
            return cls(logical_rows, physical_rows, mesh_context=mesh_context)
        vp_mesh = getattr(mesh_context, "vp_mesh", None)
        if vp_mesh is None:
            raise ValueError("VP routing requires a prebuilt VP mesh")
        return cls(logical_rows, physical_rows, vp_size, vp_mesh.get_local_rank(), vp_mesh.get_group(), mesh_context)

    @property
    def rows_per_owner(self) -> int:
        """Return the physical row count held by each owner."""
        return self.physical_rows // self.vp_size

    @property
    def global_row_start(self) -> int:
        """Return the first global row index in this owner's interval."""
        return self.vp_rank * self.rows_per_owner
