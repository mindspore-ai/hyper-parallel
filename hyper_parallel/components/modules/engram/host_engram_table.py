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
"""Owner-local FP32 Engram parameters and one-step sparse gradient storage."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel.core.distributed_checkpoint.metadata import CHUNK_INFO, ChunkInfo, ChunkStorageMetadata
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.distributed.vocab_parallel import VocabPartition
from .host_graph import active_host_graph
from .parallel_engram import host_lookup


def row_shard(param: torch.Tensor, shape: tuple[int, ...], start: int) -> torch.Tensor:
    """Return a detached row view clipped to the checkpoint's global shape.

    Args:
        param: Live owner-local CPU storage, possibly containing padding rows.
        shape: Global tensor shape in the checkpoint.
        start: First global row held by this owner.

    Returns:
        A view sharing storage with the input, annotated for DCP planning.
    """
    rows = max(0, min(param.shape[0], shape[0] - start))
    view = param[:rows].detach()
    start = min(start, shape[0])
    setattr(view, CHUNK_INFO,
            ChunkInfo(
                chunk=ChunkStorageMetadata(
                    offsets=(start,) + (0,) * (param.ndim - 1),
                    sizes=tuple(view.shape)
                ),
                global_shape=shape
            )
    )
    return view


class HostEngramTable(nn.Module):
    """Keep one VP owner's rows on CPU and stage only touched rows on device."""

    def __init__(self, *, source_weight: nn.Parameter, logical_rows: int,
                 max_pending_entries: int = 1000000,
                 max_sparse_rows_per_step: int = 1000000) -> None:
        """Validate the full meta weight and configure sparse entry budgets."""
        super().__init__()
        if source_weight.ndim != 2:
            raise ValueError("Host Engram source weight must be a matrix")
        physical_rows, width = source_weight.shape
        if not 0 < logical_rows <= physical_rows or width <= 0:
            raise ValueError("Invalid Engram table shape")
        if not source_weight.is_meta or source_weight.dtype != torch.float32:
            raise ValueError("Host Engram replacement requires a meta FP32 weight")
        if max_pending_entries <= 0 or max_sparse_rows_per_step <= 0:
            raise ValueError("Host Engram sparse budgets must be positive")
        self.weight = source_weight
        self.assets_digest = ""
        self.logical_rows = logical_rows
        self.physical_rows = physical_rows
        self.width = width
        self.max_pending_entries = max_pending_entries
        self.max_sparse_rows_per_step = max_sparse_rows_per_step
        self.partition: VocabPartition | None = None
        self.lookup_compute_dtype = torch.float32
        self.pending_chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.pending: torch.Tensor | None = None
        self.pending_error: str | None = None
        self.lookup_requests = 0
        self.lookup_unique_ids = 0
        self.forward_a2a_bytes = 0
        self.host_to_device_bytes = 0
        self.max_synced_nnz = 0
        self.coalesce_seconds = 0.0

    @property
    def rows_per_owner(self) -> int | None:
        """Return this owner's physical row count after layout binding."""
        return self.partition.rows_per_owner if self.partition is not None else None

    @property
    def global_row_start(self) -> int | None:
        """Return this owner's first global row after layout binding."""
        return self.partition.global_row_start if self.partition is not None else None

    @property
    def vp_rank(self) -> int:
        """Return the table owner's local VP coordinate."""
        return self.partition.vp_rank if self.partition is not None else 0

    @property
    def vp_size(self) -> int:
        """Return the number of table owners in one VP group."""
        return self.partition.vp_size if self.partition is not None else 1

    @property
    def vp_group(self) -> dist.ProcessGroup | None:
        """Return the borrowed group for the bound row partition."""
        return self.partition.vp_group if self.partition is not None else None

    def bind_planned_shard(
        self, *, vp_rank: int, vp_size: int, vp_group: dist.ProcessGroup | None = None,
        compute_dtype: torch.dtype = torch.float32, mesh_context: MeshContext | None = None,
    ) -> None:
        """Bind the planner's meta FP32 weight to its owner-local row interval."""
        partition = VocabPartition(self.logical_rows, self.physical_rows, vp_size, vp_rank, vp_group, mesh_context)
        if not self.weight.is_meta or self.weight.dtype != torch.float32:
            raise ValueError("Planner must leave a meta FP32 Host table")
        if tuple(self.weight.shape) != (partition.rows_per_owner, self.width):
            raise ValueError("Planner did not produce one VP row shard")
        self.partition = partition
        self.lookup_compute_dtype = compute_dtype

    def get_extra_state(self) -> dict[str, str]:
        """Persist asset identity through the ordinary module state dictionary."""
        return {"assets_digest": self.assets_digest}

    def set_extra_state(self, state: dict[str, str]) -> None:
        """Validate asset identity after loading."""
        if state.get("assets_digest") != self.assets_digest:
            raise ValueError("Host checkpoint asset digest mismatch")

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        """Expose the owner interval without annotating the live parameter."""
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self.partition is None:
            # Model replacement must preserve source keys before Host layout binding.
            destination.pop(prefix + "_extra_state", None)
            return
        destination[prefix + "weight"] = row_shard(
            destination[prefix + "weight"],
            (self.logical_rows, self.width),
            self.global_row_start,
        )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """Restore into the existing CPU parameter and discard pending gradients."""
        if local_metadata.get("assign_to_params_buffers", False):
            raise ValueError("Host Engram loading requires assign=False to preserve optimizer references")
        if self.rows_per_owner is not None:
            rows = max(0, min(self.rows_per_owner, self.logical_rows - self.global_row_start))
            value = state_dict.get(prefix + "weight")
            if isinstance(value, torch.Tensor) and tuple(value.shape) == (rows, self.width):
                target = self.weight.detach()
                target[:rows].copy_(value.detach())
                target[rows:].zero_()
                state_dict = dict(state_dict)
                state_dict[prefix + "weight"] = target
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs,
        )
        self.clear_step()

    def _apply(self, fn, recurse=True):
        """Keep the CPU parameter outside model-wide device and dtype changes."""
        weight = self._parameters.pop("weight")
        try:
            return super()._apply(fn, recurse=recurse)
        finally:
            self.register_parameter("weight", weight)

    def append_rows(self, local_ids: torch.Tensor, grad_rows: torch.Tensor) -> None:
        """Append owner-local CPU gradients without making a dense table grad.

        Args:
            local_ids: Owner-local row IDs.
            grad_rows: Gradient values for requested rows.
        """
        if self.rows_per_owner is None:
            raise RuntimeError("Host Engram table is not bound")
        if local_ids.device.type != "cpu" or grad_rows.device.type != "cpu":
            raise ValueError("Host Engram pending gradients must reside on CPU")
        if local_ids.dtype != torch.long or grad_rows.dtype != torch.float32:
            raise ValueError("Host Engram pending gradients require int64 IDs and FP32 values")
        if tuple(grad_rows.shape) != (local_ids.numel(), self.width):
            raise ValueError("Host Engram pending gradient shape mismatch")
        if local_ids.numel() and (local_ids.min() < 0 or local_ids.max() >= self.rows_per_owner):
            raise IndexError("Host Engram pending row is outside the owner shard")
        entries = sum(ids.numel() for ids, _ in self.pending_chunks) + local_ids.numel()
        if entries > self.max_pending_entries:
            # Autograd backward may run before other VP ranks have finished their
            # collectives. Report the failure at the aligned optimizer-step gate.
            self.pending_error = "Host Engram pending entry budget exceeded"
            return
        self.pending_chunks.append((local_ids.detach(), grad_rows.detach()))

    def coalesce_pending(self) -> torch.Tensor:
        """Combine microbatches and repeated rows into one sparse CPU tensor."""
        if self.rows_per_owner is None:
            raise RuntimeError("Host Engram table is not bound")
        if self.pending_error is not None:
            raise ValueError(self.pending_error)
        ids = (torch.cat([chunk[0] for chunk in self.pending_chunks]) if self.pending_chunks
               else torch.empty(0, dtype=torch.long))
        values = (torch.cat([chunk[1] for chunk in self.pending_chunks]) if self.pending_chunks
                  else torch.empty((0, self.width), dtype=torch.float32))
        result = torch.sparse_coo_tensor(ids.unsqueeze(0), values,
                                          (self.rows_per_owner, self.width)).coalesce()
        if result._nnz() > self.max_sparse_rows_per_step:  # pylint: disable=protected-access
            raise ValueError("Host Engram unique sparse row budget exceeded")
        if not torch.isfinite(result.values()).all():
            raise ValueError("Host Engram gradient contains non-finite values")
        return result

    def install_grad(self) -> None:
        """Expose only the prepared sparse gradient to SparseAdam."""
        if self.pending is None:
            raise RuntimeError("Host Engram sparse gradient has not been prepared")
        # An empty sparse gradient advances the shared bias-correction step without touching any row.
        self.weight.grad = self.pending

    def clear_step(self) -> None:
        """Release sparse gradients after the optimizer step."""
        self.weight.grad = None
        self.pending = None
        self.pending_chunks.clear()
        self.pending_error = None
        self.lookup_requests = 0
        self.lookup_unique_ids = 0
        self.forward_a2a_bytes = 0
        self.host_to_device_bytes = 0
        self.max_synced_nnz = 0
        self.coalesce_seconds = 0.0

    def reset_parameters(self) -> None:
        """Preserve already materialized CPU rows during model initialization."""

    def make_transforms(self) -> list:
        """Declare that this member keeps parameter names and layouts unchanged.

        Returns:
            An empty converter list, matching members whose initialization is
            fully owned by ``reset_parameters``.
        """
        return []

    def forward(self, global_ids: torch.Tensor) -> torch.Tensor:
        """Look up global row IDs through the owner-local CPU table.

        Args:
            global_ids: Global Engram row IDs to look up.
        """
        context = active_host_graph()
        if context is not None:
            return context.trace_lookup(self, global_ids)
        return host_lookup(self, global_ids)
