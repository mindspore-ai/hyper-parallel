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
"""Input ownership and gathered KV addresses for packed causal GQA."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate, groupby
from operator import attrgetter
from typing import Any

import numpy as np
import torch

from hyper_parallel.distributed.context_parallel.query_balance import (
    QueryTask, adaptive_causal_query_tasks, balanced_query_tasks,
)


def _expand(intervals: list[tuple[int, int]]) -> np.ndarray:
    """Expand (start, count) runs on the host without Python work per token."""
    starts, counts = np.asarray(intervals, dtype=np.int64).T
    offsets = np.cumsum(counts) - counts
    return np.arange(counts.sum(), dtype=np.int64) + np.repeat(starts - offsets, counts)


# Preserve the previous worst case of nine nested prefixes in a single document.
_MAX_PREFIX_ADDITIONS = 9 * 8 // 2
_GradientRuns = tuple[tuple[int, tuple[int, ...]], ...]


def _prefix_gradient_runs(tasks: tuple[QueryTask, ...]) -> _GradientRuns:
    """Split increasing document prefixes into intervals with the same contributors.

    For lengths 3, 5, 9, rows [0, 3) have three contributors, [3, 5) have
    two, and [5, 9) have one. Merge neighboring single-copy intervals even
    across documents, since their source rows are physically contiguous.
    """
    offset = 0
    runs = []
    for _, group in groupby(tasks, key=attrgetter("document")):
        starts, ends = [], []
        for task in group:
            starts.append(offset)
            ends.append(task.end)
            offset += task.end
        begin = 0
        for i, end in enumerate(ends):
            sources = tuple(start + begin for start in starts[i:])
            width = end - begin
            if (len(sources) == 1 and runs and len(runs[-1][1]) == 1
                    and runs[-1][1][0] + runs[-1][0] == sources[0]):
                previous, sources = runs.pop()
                width += previous
            runs.append((width, sources))
            begin = end
    return tuple(runs)


class _SelectPackedKV(torch.autograd.Function):
    """Reduce overlapping document prefixes in source order before one indexed write."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, indices: torch.Tensor, runs: _GradientRuns) -> torch.Tensor:
        """Save the shared addresses, CPU runs and original shape.

        Args:
            ctx: Autograd state for this invocation.
            tensor: Gathered rank-major KV.
            indices: Physical KV addresses for all document prefixes.
            runs: Source offsets for deterministic gradient reduction.
        """
        ctx.save_for_backward(indices)
        ctx.input_shape = tensor.shape
        ctx.runs = runs
        return tensor.index_select(1, indices)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        """Sum only reused rows in FP32, preserving the original dtype at the CP boundary.

        Args:
            ctx: Saved shape, addresses and reduction runs.
            grad: Prefix gradients in query segment order.
        """
        indices, = ctx.saved_tensors
        if not ctx.runs:
            return grad.new_zeros(ctx.input_shape).index_copy_(1, indices, grad), None, None
        addresses, values = [], []
        for width, sources in ctx.runs:
            start = sources[0]
            value = grad[:, start:start + width]
            if len(sources) > 1:
                value = value.float()
                for offset in sources[1:]:
                    value = value + grad[:, offset:offset + width].float()
                value = value.to(grad.dtype)
            addresses.append(indices[start:start + width])
            values.append(value)
        result = grad.new_zeros(ctx.input_shape).index_copy_(1, torch.cat(addresses), torch.cat(values, dim=1))
        return result, None, None


@dataclass(frozen=True, eq=False)
class PackedCPLayout:
    """Metadata for one packed batch shared by all local GQA layers.

    Tasks use document coordinates shared by Ulysses peers.
    Input indices select logical rows before embedding. KV indices
    address rank-major AllGather output directly.
    Only the latter tensor is needed by each layer. The inverse permutation
    used to construct it is temporary and never copied to the accelerator.
    """

    cp_size: int
    cp_rank: int
    cu_seq_lens: tuple[int, ...]
    tasks: tuple[QueryTask, ...]
    local_token_indices: torch.Tensor
    kv_indices: torch.Tensor
    q_ends: tuple[int, ...]
    kv_ends: tuple[int, ...]
    ulysses_cp_size: int = 1

    @cached_property
    def extra_prefixes(self) -> int:
        """Count local intervals beyond the first prefix of each document."""
        return len(self.tasks) - len({task.document for task in self.tasks})

    @property
    def unique_kv(self) -> bool:
        """All prefixes of the same document share at least the first key."""
        return self.extra_prefixes == 0

    @cached_property
    def within_gradient_budget(self) -> bool:
        """Bound partial additions before building the quadratic contributor lists."""
        counts = Counter(task.document for task in self.tasks)
        return sum(count * (count - 1) // 2 for count in counts.values()) <= _MAX_PREFIX_ADDITIONS

    @cached_property
    def gradient_runs(self) -> _GradientRuns:
        """Build compact host metadata once for all layers of this microbatch."""
        if self.unique_kv or not self.within_gradient_budget:
            return ()
        return _prefix_gradient_runs(self.tasks)

    def select_kv(self, tensor: torch.Tensor) -> torch.Tensor:
        """Gather KV and use a bounded deterministic backward for packed NPU training.

        Args:
            tensor: KV in gathered rank order.
        """
        if self.ulysses_cp_size == self.cp_size:
            return tensor
        if (tensor.device.type == "npu" and torch.are_deterministic_algorithms_enabled()
                and tensor.requires_grad and torch.is_grad_enabled()
                and tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and self.within_gradient_budget):
            return _SelectPackedKV.apply(tensor, self.kv_indices, self.gradient_runs)
        return tensor.index_select(1, self.kv_indices)

    def position_ids(self, reset: bool) -> torch.Tensor:
        """Generate [1, T] positions in physical input order when the source omitted them.

        Args:
            reset: Restart positions at each document boundary.
        """
        if not reset:
            return self.local_token_indices.unsqueeze(0)
        positions = _expand([(task.start, task.length) for task in self.tasks])
        if self.ulysses_cp_size == 1:
            return torch.from_numpy(positions).unsqueeze(0)
        # Ulysses peers own consecutive strips before the head exchange.
        width = self.local_token_indices.numel()
        begin = (self.cp_rank % self.ulysses_cp_size) * width
        return torch.from_numpy(positions[begin:begin + width].copy()).unsqueeze(0)

    def validate(self, rank: int, size: int, hidden_states: torch.Tensor, boundaries: tuple[int, ...]) -> None:
        """Reject stale or mismatched metadata before launching a collective.

        Args:
            rank: Local physical CP rank.
            size: Physical CP group size.
            hidden_states: Local hidden states before projection.
            boundaries: Global cumulative document offsets.
        """
        if (rank, size) != (self.cp_rank, self.cp_size):
            raise ValueError("Packed CP layout belongs to a different rank or CP group size")
        if (hidden_states.shape[:2] != (1, self.local_token_indices.numel())
                or self.q_ends[-1] != hidden_states.shape[1] * self.ulysses_cp_size
                or self.cu_seq_lens != boundaries):
            raise ValueError("Packed CP layout must match the local token count and global document boundaries")
        if self.kv_indices.device != hidden_states.device:
            raise ValueError("Packed CP KV indices must be on the same device as the hidden states")


def _integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_geometry(size: int, rank: int, ulysses: int) -> None:
    if not _integer(size) or size < 2 or not _integer(rank) or not 0 <= rank < size:
        raise ValueError("Packed CP requires at least two ranks and a valid local CP coordinate")
    if not _integer(ulysses) or ulysses < 1 or size % ulysses:
        raise ValueError("Ulysses must divide CP")


def _validate_offsets(offsets: tuple[int, ...], size: int) -> None:
    if (not isinstance(offsets, tuple) or len(offsets) < 2 or offsets[0] != 0
            or not all(_integer(offset) for offset in offsets)):
        raise ValueError("Packed CP requires integer global document boundaries starting at zero")
    if offsets[-1] % size:
        raise ValueError("Global token count must divide evenly across CP ranks")


def _plan_queries(lengths: tuple[int, ...], groups: int, mode: str, block_size: int | None,
                  zigzag_min_length: int | None) -> tuple[tuple[QueryTask, ...], ...]:
    if mode == "adaptive":
        if zigzag_min_length is not None:
            raise ValueError("adaptive derives its own zigzag threshold")
        return adaptive_causal_query_tasks(lengths, groups, block_size)
    if mode == "hybrid" and zigzag_min_length is None:
        block = 2048 if block_size is None else block_size
        if not _integer(block) or block < 1:
            raise ValueError("block_size must be a positive integer")
        zigzag_min_length = 2 * groups * block
    return balanced_query_tasks(lengths, groups, mode, block_size=block_size, zigzag_min_length=zigzag_min_length)


def build_packed_cp_layout(
        cu_seq_lens: tuple[int, ...], cp_size: int, cp_rank: int, *, mode: str, device: torch.device | str,
        block_size: int | None = None, zigzag_min_length: int | None = None, ulysses_cp_size: int = 1,
) -> PackedCPLayout:
    """Choose equal real input rows and compile one rank's right-aligned FA segments.

    Args:
        cu_seq_lens: Leading-zero global document offsets for the flattened packed batch.
        cp_size: Number of physical CP ranks, including Ulysses peers.
        cp_rank: Physical CP coordinate in [KV, Ulysses] order.
        ulysses_cp_size: Peers exchanging sequence for heads within one query group.
        mode: Per-document zigzag, equal-row greedy, hybrid or adaptive causal allocation.
        device: Device for the reusable gathered KV indices.
        block_size: Scheduling block width for greedy, hybrid or adaptive, default 2048.
        zigzag_min_length: Hybrid cutoff. Defaults to two blocks per logical query group.

    Returns:
        Immutable per-batch layout. No device buffers are cached between batches.
    """
    _validate_geometry(cp_size, cp_rank, ulysses_cp_size)
    _validate_offsets(cu_seq_lens, cp_size)
    groups = cp_size // ulysses_cp_size
    lengths = tuple(end - start for start, end in zip(cu_seq_lens, cu_seq_lens[1:]))
    plan = _plan_queries(lengths, groups, mode, block_size, zigzag_min_length)
    local = cu_seq_lens[-1] // cp_size
    if any(sum(task.length for task in row) != local * ulysses_cp_size for row in plan):
        raise ValueError("Packed CP requires equal real token counts on every rank")

    # Each Ulysses exchange concatenates adjacent input ranks. The outer
    # gather then concatenates groups in the same physical order.
    tasks = plan[cp_rank // ulysses_cp_size]
    if groups == 1:
        # Pure Ulysses has the full pack in original order on each head shard.
        rows = torch.arange(cp_rank * local, (cp_rank + 1) * local)
        return PackedCPLayout(cp_size, cp_rank, cu_seq_lens, tasks, rows,
                              torch.empty(0, dtype=torch.long, device=device),
                              cu_seq_lens[1:], cu_seq_lens[1:], ulysses_cp_size)

    physical = _expand([(cu_seq_lens[t.document] + t.start, t.length) for row in plan for t in row])
    inverse = np.empty_like(physical)
    inverse[physical] = np.arange(physical.size)
    logical_prefixes = _expand([(cu_seq_lens[t.document], t.end) for t in tasks])
    addresses = torch.from_numpy(inverse[logical_prefixes]).to(device)
    # Copy the small local slice so it cannot keep the full permutation alive.
    local_rows = torch.from_numpy(physical[cp_rank * local:(cp_rank + 1) * local].copy())
    return PackedCPLayout(
        cp_size, cp_rank, cu_seq_lens, tasks, local_rows, addresses,
        tuple(accumulate(t.length for t in tasks)), tuple(accumulate(t.end for t in tasks)), ulysses_cp_size,
    )
