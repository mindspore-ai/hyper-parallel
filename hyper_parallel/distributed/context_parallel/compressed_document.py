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
"""Document-local compression blocks and compact bank ownership for contiguous CP."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from typing import Any

import torch
import torch.distributed._functional_collectives as funcol
from torch.nn import functional

from hyper_parallel.core.utils.communication import _is_tracing_or_compiling, differentiable_all_to_all_single
from hyper_parallel.distributed.context_parallel.collectives import resolve_functional_result


@dataclass(frozen=True)
class CompressionBoundaryRoute:
    """Projected rows needed to complete a block owned by its final-token rank."""

    global_start: int
    send_offsets: tuple[int, ...]
    input_splits: tuple[int, ...]
    output_splits: tuple[int, ...]
    needs_exchange: bool


def _boundary_route(local_length: int, rank: int, intervals: tuple) -> CompressionBoundaryRoute:
    """Derive left-boundary exchanges; all ranks enter the same collective."""
    local_start = rank * local_length
    global_start, global_end = intervals[rank]
    offsets, sends, receives = [], [], []
    for peer, (start, end) in enumerate(intervals):
        first = max(local_start, start)
        count = max(0, min(local_start + local_length, end) - first) if peer != rank else 0
        offsets.append(first - local_start if count else 0)
        sends.append(count)
        peer_start = peer * local_length
        receives.append(max(0, min(peer_start + local_length, global_end) - max(peer_start, global_start))
                        if peer != rank else 0)
    needs_exchange = any(start < peer * local_length for peer, (start, _) in enumerate(intervals))
    return CompressionBoundaryRoute(global_start, tuple(offsets), tuple(sends), tuple(receives), needs_exchange)


@lru_cache(maxsize=128)
def compressed_document_offsets(boundaries: tuple[int, ...], ratio: int) -> tuple[int, ...]:
    """Return canonical K boundaries, dropping only incomplete document tails.

    Args:
        boundaries: Cumulative raw document boundaries, beginning at zero.
        ratio: Positive number of raw tokens per compressed block.

    Returns:
        Cumulative complete-block counts in document order, beginning at zero.
    """
    if ratio < 1 or len(boundaries) < 2 or boundaries[0] != 0 or any(
            end <= start for start, end in zip(boundaries, boundaries[1:])):
        raise ValueError("Compression requires a positive ratio and strictly increasing document boundaries")
    return (0, *accumulate((end-start)//ratio for start, end in zip(boundaries, boundaries[1:])))


@lru_cache(maxsize=128)
def compressed_owner_offsets(boundaries: tuple[int, ...], ratio: int, local_length: int) -> tuple[int, ...]:
    """Assign each complete block to the raw rank containing its last token.

    Args:
        boundaries: Cumulative raw document boundaries, beginning at zero.
        ratio: Positive number of raw tokens per compressed block.
        local_length: Equal positive raw-token count on each CP rank.

    Returns:
        Cumulative compressed-bank offsets for each rank and the final bank end.
    """
    keys = compressed_document_offsets(boundaries, ratio)
    if local_length <= 0 or boundaries[-1] % local_length:
        raise ValueError("Compression requires equal positive raw CP shard lengths")
    offsets = []
    for position in range(0, boundaries[-1], local_length):
        document = bisect_right(boundaries, position) - 1
        offsets.append(keys[document] + (position-boundaries[document])//ratio)
    return (*offsets, keys[-1])


@dataclass(frozen=True)
class DocumentCompressionPlan:
    """Immutable block ranges; never enumerate the full sequence on the CPU."""

    ratio: int
    local_length: int
    rank: int
    counts: tuple[int, ...]
    local_blocks: tuple[tuple[int, int], ...]
    route: CompressionBoundaryRoute

    def indices(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Reuse device indices for local blocks and their original rotary positions.

        Args:
            device: Device on which the row indices are consumed.

        Returns:
            Flattened pooling rows and block-start rows, relative to exchanged input.
        """
        # Cached eager tensors and trace-local FakeTensors cannot cross graphs.
        build = _compression_indices if _is_tracing_or_compiling() else _cached_compression_indices
        return build(self, device)


@dataclass
class CompactBankGather:
    """Complete one bank gather with at most one compacting index selection."""

    handle: Any
    tensor: torch.Tensor
    slots: torch.Tensor | None
    counts: tuple[int, ...]

    def wait(self) -> torch.Tensor:
        """Keep compaction in autograd so all consumers return gradients to owners.

        Returns:
            Complete compressed bank in canonical document order, without padding.
        """
        output = self.tensor if self.handle is None else self.handle.wait()
        return output if self.slots is None else _CompactBank.apply(output, self.slots, self.counts)


class _CompactBank(torch.autograd.Function):
    """Remove owner padding with a disjoint, copy-only gradient inverse."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, slots: torch.Tensor, counts: tuple[int, ...]) -> torch.Tensor:
        """Select only the unique valid rows of each owner container."""
        ctx.input_shape = tensor.shape
        ctx.counts = counts
        if isinstance(tensor.shape[1], torch.SymInt):
            ctx.save_for_backward(slots)
        return tensor.index_select(1, slots)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Copy each owner gradient into its padded range without reduction."""
        # Each compact row occurs once: index_add would perform an unnecessary
        # reduction and may allocate full-bank FP32 workspaces for BF16 inputs.
        if ctx.saved_tensors:
            # Dynamic slice copies can require data-dependent equality guards.
            slots, = ctx.saved_tensors
            return grad_output.new_zeros(ctx.input_shape).index_copy(1, slots, grad_output), None, None
        grad_input = grad_output.new_empty(ctx.input_shape)
        capacity = max(ctx.counts)
        cursor = 0
        for owner, count in enumerate(ctx.counts):
            start = owner * capacity
            if count:
                grad_input[:, start:start + count].copy_(grad_output[:, cursor:cursor + count])
            if count < capacity:
                grad_input[:, start + count:start + capacity].zero_()
            cursor += count
        return grad_input, None, None


def aligned_compression_plan(ratio: int, local_length: int, size: int, rank: int) -> DocumentCompressionPlan:
    """Plan a single aligned block grid without hashing or enumerating symbolic token lengths.

    The rank containing the last token owns the block. A nonempty owner only
    needs the prefix from its first block start to the local shard boundary.
    """
    offsets = tuple(peer * local_length // ratio for peer in range(size + 1))
    counts = tuple(end - start for start, end in zip(offsets, offsets[1:]))
    intervals = tuple(
        (offsets[peer] * ratio if count else peer * local_length, (peer + 1) * local_length)
        for peer, count in enumerate(counts)
    )
    blocks = ((offsets[rank] * ratio, counts[rank]),) if counts[rank] else ()
    return DocumentCompressionPlan(ratio, local_length, rank, counts, blocks,
                                   _boundary_route(local_length, rank, intervals))


@lru_cache(maxsize=128)
def document_compression_plan(boundaries: tuple[int, ...], ratio: int, local_length: int,
                              size: int, rank: int) -> DocumentCompressionPlan:
    """Assign complete blocks to the rank owning their final token.

    Work on document/rank intersections rather than all global token rows.
    The packed-sequence boundary validator owns interval validation.

    Args:
        boundaries: Cumulative raw document boundaries covering the global sequence.
        ratio: Number of raw tokens per compressed block, greater than one.
        local_length: Equal positive raw-token count on each CP rank.
        size: Number of contiguous CP shards.
        rank: Local rank within the CP group.

    Returns:
        Complete-block ownership, local block ranges, and boundary-exchange routing.
    """
    if ratio <= 1 or local_length <= 0 or not 0 <= rank < size:
        raise ValueError("document block planning requires ratio > 1 and a valid contiguous CP shard")
    if boundaries[0] != 0 or boundaries[-1] != size * local_length:
        raise ValueError("document boundaries must cover the complete contiguous CP sequence")
    owners = compressed_owner_offsets(boundaries, ratio, local_length)
    counts = tuple(end-start for start, end in zip(owners, owners[1:]))
    intervals = []
    for position in range(0, boundaries[-1], local_length):
        # Only the block containing the shard's first token can begin on an
        # earlier owner. Incomplete document tails never produce a row.
        document = bisect_right(boundaries, position) - 1
        first = position - (position - boundaries[document]) % ratio
        if first + ratio > min(boundaries[document + 1], position + local_length):
            first = position
        intervals.append((first, position + local_length))

    local_start, local_end = rank * local_length, (rank + 1) * local_length
    local_blocks = []
    for document in range(bisect_right(boundaries, local_start) - 1, bisect_left(boundaries, local_end)):
        start = boundaries[document]
        first = max(0, (local_start - start) // ratio)
        last = (min(boundaries[document + 1], local_end) - start) // ratio
        if last > first:
            local_blocks.append((start + first * ratio, last - first))
    return DocumentCompressionPlan(ratio, local_length, rank, tuple(counts), tuple(local_blocks),
                                   _boundary_route(local_length, rank, tuple(intervals)))


def _compression_indices(plan: DocumentCompressionPlan, device: torch.device) -> tuple:
    """Build pooling and rotary indices in the current execution context."""
    starts = [torch.arange(start, start + count * plan.ratio, plan.ratio, device=device)
              for start, count in plan.local_blocks]
    starts = torch.cat(starts) if starts else torch.empty(0, device=device, dtype=torch.long)
    starts = starts - plan.route.global_start
    rows = (starts.unsqueeze(1) + torch.arange(plan.ratio, device=device)).flatten()
    return rows.long(), starts.long()


def _build_bank_slots(counts: tuple[int, ...], device: torch.device) -> torch.Tensor | None:
    """Materialize global padding maps only for the all-gather reference path."""
    if all(count == counts[0] for count in counts):
        return None
    capacity = max(counts)
    return torch.cat([torch.arange(peer*capacity, peer*capacity+count, device=device)
                      for peer, count in enumerate(counts)])


_cached_compression_indices = lru_cache(maxsize=8)(torch.inference_mode(False)(_compression_indices))
_cached_bank_slots = lru_cache(maxsize=8)(torch.inference_mode(False)(_build_bank_slots))


def _bank_slots(counts: tuple[int, ...], device: torch.device) -> torch.Tensor | None:
    """Keep device maps local to the trace while retaining bounded eager caches."""
    build = _build_bank_slots if _is_tracing_or_compiling() else _cached_bank_slots
    return build(counts, device)


def launch_compressed_bank(tensor: torch.Tensor, counts: tuple[int, ...], launch: Any) -> CompactBankGather:
    """Launch equal-capacity containers and compact padding at the consumer boundary.

    Args:
        tensor: Locally owned bank [batch, keys, features].
        counts: Number of complete keys owned by each CP rank.
        launch: Existing differentiable sequence-gather launcher, taking tensor and dimension.
    """
    capacity = max(counts)
    if not capacity:
        return CompactBankGather(None, tensor, None, counts)
    padded = tensor if tensor.shape[1] == capacity else functional.pad(
        tensor, (0, 0, 0, capacity - tensor.shape[1]),
    )
    return CompactBankGather(launch(padded, 1), tensor, _bank_slots(counts, tensor.device), counts)


def exchange_compression_boundary(tensor: torch.Tensor, route: CompressionBoundaryRoute,
                                  context: Any) -> torch.Tensor:
    """Complete owned blocks with only their missing source rows.

    Every rank joins the exchange, including empty receivers, so backward
    returns gradients to all boundary-token owners.

    Args:
        tensor: Locally owned source rows [B,S,D].
        route: Peer send/receive intervals for complete block ownership.
        context: Bound CP communication context."""
    if not route.needs_exchange:
        return tensor
    local = tensor.movedim(1, 0).contiguous()
    parts = [local.narrow(0, offset, count)
             for offset, count in zip(route.send_offsets, route.input_splits) if count]
    send = torch.cat(parts, dim=0) if parts else local[:0]
    group = context.mesh.get_group()
    if _is_tracing_or_compiling():
        received = funcol.all_to_all_single_autograd(
            send, list(route.output_splits), list(route.input_splits), group,
        )
        received = resolve_functional_result(received)
    else:
        received = differentiable_all_to_all_single(
            send, list(route.input_splits), list(route.output_splits), group=group,
        )
    return torch.cat((received, local), dim=0).movedim(0, 1).contiguous()


@dataclass
class RawCompressedGather:
    """One in-flight payload; retain shape metadata rather than source activations."""

    pending: Any
    shapes: tuple[tuple[int, ...], ...]
    features: tuple[int, ...]
    counts: tuple[tuple[int, ...], ...]
    size: int
    capacity: int
    bank_dim: int

    def wait(self) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Wait once, then recover batch/document order for raw and pooled banks."""
        received, _ = self.pending.wait()
        self.pending = None
        batch, length = self.shapes[0][:2]
        main_elements = batch * length * sum(self.features)
        received = received.reshape(self.size, -1)
        main = received[:, :main_elements].reshape(self.size, batch, length, sum(self.features))
        main = main.transpose(0, 1).flatten(1, 2)
        outputs = tuple(piece.reshape(batch, length*self.size, *shape[2:])
                        for piece, shape in zip(main.split(self.features, dim=-1), self.shapes))
        pooled = received[:, main_elements:].reshape(self.size, self.capacity, self.bank_dim)
        offsets = [0]*self.size
        full_banks = []
        for row in self.counts:
            full_banks.append(torch.cat([pooled[peer, offset:offset+count]
                                        for peer, (offset, count) in enumerate(zip(offsets, row))], dim=0))
            offsets = [offset+count for offset, count in zip(offsets, row)]
        return outputs, tuple(full_banks)


def launch_raw_and_compressed(
    raw: tuple[torch.Tensor, ...], banks: tuple[torch.Tensor, ...],
    counts: tuple[tuple[int, ...], ...], context: Any,
) -> RawCompressedGather:
    """Launch raw KV and pooled indexer banks together, leaving independent Q work before wait.

    Args:
        raw: Source-owned [B,S,...] main-attention operands.
        banks: One [owned_blocks,D] indexer bank per batch item, in document order.
        counts: Per-batch complete-block counts on each CP rank.
        context: Existing CPContext; backward uses its SUM ReduceScatter.

    One payload preserves backward collective ordering even when KL is disabled.
    Capacity padding is transport-only and is removed before attention.
    """
    flat = [tensor.flatten(2) for tensor in raw]
    main = torch.cat(flat, dim=-1)
    owned = torch.cat(banks, dim=0)
    capacity = max(sum(row[peer] for row in counts) for peer in range(context.size))
    packed_bank = functional.pad(owned, (0, 0, 0, capacity-owned.shape[0]))
    payload = torch.cat((main.reshape(-1), packed_bank.reshape(-1))).unsqueeze(0)
    pending = context.launch_gather_sequence(payload, dim=1)
    return RawCompressedGather(pending, tuple(tuple(t.shape) for t in raw),
                               tuple(t.shape[-1] for t in flat), counts,
                               context.size, capacity, owned.shape[-1])


def gather_raw_and_compressed(
    raw: tuple[torch.Tensor, ...], banks: tuple[torch.Tensor, ...],
    counts: tuple[tuple[int, ...], ...], context: Any,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Gather raw KV and pooled banks synchronously using the same packing and autograd path."""
    return launch_raw_and_compressed(raw, banks, counts, context).wait()


def select_compressed_prefixes(
    banks: tuple[torch.Tensor, ...], documents: list[tuple[int, int, int]],
    local_length: int, rank: int, ratio: int,
) -> torch.Tensor:
    """Select pools for the document prefixes used by QueryPrefixPartition.

    Args:
        banks: Gathered complete-block banks, one per batch item.
        documents: Global (batch, start, end) document intervals.
        local_length: Number of source tokens owned by each CP rank.
        rank: Query owner's rank within CP.
        ratio: Number of original tokens per complete block."""
    begin, stop = rank*local_length, (rank+1)*local_length
    offsets = [0]*len(banks)
    selected = []
    for batch, start, end in documents:
        left, right = max(start, begin), min(end, stop)
        if left < right:
            count = (right-start)//ratio
            selected.append(banks[batch][offsets[batch]:offsets[batch]+count])
        offsets[batch] += (end-start)//ratio
    return torch.cat(selected, dim=0).unsqueeze(0)
