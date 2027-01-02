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
"""Pack sequence bank intervals and dispatch them with differentiable all-to-all-v."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from threading import RLock
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol

from hyper_parallel.core.utils.communication import _is_tracing_or_compiling, differentiable_all_to_all_single_async
from hyper_parallel.distributed.context_parallel.compressed_document import (
    compressed_document_offsets, compressed_owner_offsets,
)


@dataclass(frozen=True)
class SequenceDispatchRoute:
    """Row splits for compact intervals assembled from contiguous owner shards.

    Global start/end bound the requested ranges, including gaps when present.
    Self rows stay local. Remote rows are ordered by owner rank, so the local
    shard fits between the received prefix and suffix without tensor indices.
    Backward reverses the exchange and SUMs overlapping consumer contributions.
    """

    local_length: int
    global_start: int
    global_end: int
    local_output_start: int
    send_offsets: tuple[int, ...]
    input_splits: tuple[int, ...]
    output_splits: tuple[int, ...]
    needs_exchange: bool
    send_ranges: tuple[tuple[int, int], ...] = ()
    accumulate_fp32: bool = False

    @cached_property
    def _cached_hash(self) -> int:
        """Hash only cached eager routes. Trace-local routes can contain unhashable SymInts."""
        return hash((
            self.local_length, self.global_start, self.global_end, self.local_output_start,
            self.send_offsets, self.input_splits, self.output_splits, self.needs_exchange,
            self.send_ranges, self.accumulate_fp32,
        ))

    def __hash__(self) -> int:
        """Return a stable hash without revisiting fragmented document demands."""
        return self._cached_hash

    def owner_ranges(self) -> tuple[tuple[int, int], ...]:
        """Return send slices in destination-rank order, including multi-range peers."""
        return self.send_ranges or tuple(zip(self.send_offsets, self.input_splits))


def _validate_interval_owners(owners: tuple[int, ...], rank: int, intervals: tuple) -> None:
    """Keep each complete owner shard in its consumer bank, including empty shards."""
    if (len(owners) != len(intervals) + 1 or not intervals or owners[0] != 0
            or not 0 <= rank < len(intervals) or any(end < start for start, end in zip(owners, owners[1:]))):
        raise ValueError("Dispatch requires ordered owner offsets and a valid rank")
    for peer, (start, end) in enumerate(intervals):
        if not 0 <= start <= owners[peer] <= owners[peer + 1] <= end <= owners[-1]:
            raise ValueError("Dispatch intervals must cover their complete owner shard within the global bank")


def interval_route(
        local_length: int, rank: int, intervals: tuple[tuple[int, int], ...],
        *, owner_offsets: tuple[int, ...] | None = None,
) -> SequenceDispatchRoute:
    """Derive owner/consumer intersections; all ranks agree whether to exchange.

    Args:
        local_length: Actual row count owned by the current rank, possibly zero.
        rank: Current rank in sequence-shard order.
        intervals: One consumer interval per rank, containing its complete owner shard.
        owner_offsets: Canonical source boundaries; omitted for equal-sized raw shards.

    Returns:
        Per-peer row splits and the unchanged owner's position in its consumer bank.
    """
    owners = (tuple(peer * local_length for peer in range(len(intervals) + 1))
              if owner_offsets is None else owner_offsets)
    _validate_interval_owners(owners, rank, intervals)
    if owners[rank + 1] - owners[rank] != local_length:
        raise ValueError("Local bank length differs from the supplied owner offsets")
    local_start = owners[rank]
    global_start, global_end = intervals[rank]
    offsets, sends, receives = [], [], []
    for peer, (start, end) in enumerate(intervals):
        first = max(local_start, start)
        count = max(0, min(owners[rank + 1], end) - first) if peer != rank else 0
        offsets.append(first - local_start if count else 0)
        sends.append(count)
        receives.append(max(0, min(owners[peer + 1], global_end) - max(owners[peer], global_start))
                        if peer != rank else 0)
    needs_exchange = any(start != owners[peer] or end != owners[peer + 1]
                         for peer, (start, end) in enumerate(intervals))
    return SequenceDispatchRoute(local_length, global_start, global_end, local_start - global_start,
                                 tuple(offsets), tuple(sends), tuple(receives), needs_exchange)


def _receive_counts(requested: tuple, owners: tuple, rank: int) -> tuple[int, ...]:
    """Validate this consumer's ordered ranges and intersect them with source shards once."""
    counts = [0] * (len(owners) - 1)
    previous = 0
    for start, end in requested:
        if not previous <= start < end <= owners[-1]:
            raise ValueError("Dispatch ranges must be sorted, disjoint and within the global bank")
        previous = end
        for peer in range(bisect_right(owners, start) - 1, bisect_left(owners, end)):
            counts[peer] += min(end, owners[peer + 1]) - max(start, owners[peer])
    if counts[rank] != owners[rank + 1] - owners[rank]:
        raise ValueError("Dispatch ranges must cover the complete local shard")
    counts[rank] = 0
    return tuple(counts)


def multi_interval_route(owners: tuple[int, ...], rank: int, requested: tuple, sends: tuple,
                         needs_exchange: bool, *, accumulate_fp32: bool = False) -> SequenceDispatchRoute:
    """Build a compact route from one consumer's global ranges and one source's local sends.

    Args:
        owners: Validated source offsets, including the exclusive global end.
        rank: Rank in source order. Its local shard may be empty.
        requested: Ordered global (start, end) intervals for this consumer.
        sends: Local (offset, count) ranges by destination, excluding self.
        needs_exchange: Group-wide decision, including peers with no local traffic.
        accumulate_fp32: Sum half-precision consumer gradients in FP32 at owners.
    """
    size = len(owners) - 1
    if not 0 <= rank < size or len(sends) != size or sends[rank]:
        raise ValueError("Dispatch requires one send list per peer and a local bypass")
    receives = _receive_counts(requested, owners, rank)
    local_start = owners[rank]
    return SequenceDispatchRoute(
        owners[rank + 1] - local_start, requested[0][0] if requested else local_start,
        requested[-1][1] if requested else local_start, sum(receives[:rank]),
        (0,) * size, tuple(sum(count for _, count in ranges) for ranges in sends), receives,
        needs_exchange, tuple(item for ranges in sends for item in ranges), accumulate_fp32,
    )


@dataclass(frozen=True)
class SequenceDispatchGradient:
    """Reverse route for a contiguous differentiable slice of a dispatched bank.

    Rows outside this slice must only be used without gradients. This permits
    Indexer selection to request more K rows than the original owner's KL needs.
    The selected route still covers the source rank's complete local K shard.
    """

    route: SequenceDispatchRoute
    start: int

    @property
    def length(self) -> int:
        """Number of differentiable rows, including the local bypass."""
        return self.route.local_length + sum(self.route.output_splits)


@dataclass
class PendingOwnerGradient:
    """Keep both transport buffers alive until the original owner can sum its gradients."""

    local: torch.Tensor
    route: SequenceDispatchRoute
    send: torch.Tensor | None = None
    received: torch.Tensor | None = None
    handle: Any = None

    def wait(self) -> torch.Tensor:
        """Finish the transfer and accumulate in the same order as the direct backward."""
        if self.handle is None:
            return self.local
        self.handle.wait()
        cursor = 0
        for offset, count in self.route.owner_ranges():
            if count:
                self.local.narrow(0, offset, count).add_(self.received.narrow(0, cursor, count))
                cursor += count
        self.local = self.local.to(self.send.dtype)
        self.handle = self.send = self.received = None
        return self.local


def launch_owner_gradient(grad: torch.Tensor, route: SequenceDispatchRoute, group: Any) -> PendingOwnerGradient:
    """Start the restricted return of a compact owner gradient.

    Args:
        grad: Sequence-first KL gradient with no selection-only rows.
        route: Original owner's differentiable prefix route.
        group: Existing CP process group.
    """
    first, last = route.local_output_start, route.local_output_start + route.local_length
    if not route.needs_exchange:
        return PendingOwnerGradient(grad[first:last].clone(memory_format=torch.contiguous_format), route)
    send = torch.cat((grad[:first], grad[last:]), dim=0)
    received = grad.new_empty((sum(route.input_splits), *grad.shape[1:]))
    accumulation_dtype = (torch.float32 if route.accumulate_fp32 and grad.dtype in (torch.float16, torch.bfloat16)
                          else grad.dtype)
    # Explicit clone protects same-dtype gradients on NPU; widening already allocates.
    local_grad = grad[first:last]
    local = (local_grad.clone(memory_format=torch.contiguous_format)
             if accumulation_dtype == local_grad.dtype
             else local_grad.to(dtype=accumulation_dtype, memory_format=torch.contiguous_format))
    handle = dist.all_to_all_single(
        received, send, output_split_sizes=list(route.input_splits),
        input_split_sizes=list(route.output_splits), group=group, async_op=True,
    )
    return PendingOwnerGradient(local, route, send, received, handle)


def _dispatch_gradient(grad: torch.Tensor, route: SequenceDispatchRoute, group: Any) -> torch.Tensor:
    """Reverse a demand route and immediately consume the owner gradient."""
    return launch_owner_gradient(grad, route, group).wait()


class _SequenceDispatchWait(torch.autograd.Function):
    """Attach remote bank rows to their owners without retaining send buffers."""

    @staticmethod
    def forward(ctx: Any, local: torch.Tensor, received: torch.Tensor, handle: Any,
                route: SequenceDispatchRoute, group: Any, gradient: SequenceDispatchGradient | None) -> torch.Tensor:
        """Wait before exposing received data and insert the uncommunicated local rows.

        Args:
            ctx: Autograd context retaining the explicit gradient bridge.
            local: Local source rows participating in this communication route.
            received: Remote rows in peer order, ready after waiting on the handle.
            handle: Asynchronous communication handle owning the remote transfer.
            route: Immutable source intervals and peer splits for this dispatch.
            group: Process group shared by all ranks participating in the exchange.
            gradient: Optional restricted reverse route for owner-side learning.
        """
        ctx.route = route
        ctx.gradient = gradient
        ctx.group = group
        handle.wait()
        before = route.local_output_start
        return torch.cat((received[:before], local, received[before:]), dim=0)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple:
        """Reverse dispatch, summing local contributions then remote peers in rank order.

        Args:
            ctx: Autograd context retaining the explicit gradient bridge.
            grad: Incoming gradient in the consumer layout.
        """
        route = ctx.route
        if ctx.gradient is not None:
            route = ctx.gradient.route
            grad = grad.narrow(0, ctx.gradient.start, ctx.gradient.length)
        return _dispatch_gradient(grad, route, ctx.group), None, None, None, None, None


class _SequenceDispatchOwnerWait(torch.autograd.Function):
    """Expose selection storage separately from the original owner's KL autograd edge."""

    @staticmethod
    def forward(ctx: Any, local: torch.Tensor, received: torch.Tensor | None, handle: Any,
                route: SequenceDispatchRoute, group: Any, gradient: SequenceDispatchGradient) -> tuple:
        """Share forward storage without expanding a KL gradient to worker-only rows.

        Args:
            ctx: Autograd context retaining the explicit gradient bridge.
            local: Local source rows participating in this communication route.
            received: Remote rows in peer order, ready after waiting on the handle.
            handle: Asynchronous communication handle owning the remote transfer.
            route: Immutable source intervals and peer splits for this dispatch.
            group: Process group shared by all ranks participating in the exchange.
            gradient: Optional restricted reverse route for owner-side learning.
        """
        ctx.route = gradient.route
        ctx.group = group
        if received is None:
            bank = local.detach()
        else:
            handle.wait()
            before = route.local_output_start
            bank = torch.cat((received[:before], local, received[before:]), dim=0)
        owner = bank.narrow(0, gradient.start, gradient.length)
        ctx.mark_non_differentiable(bank)
        ctx.set_materialize_grads(False)
        return bank, owner

    @staticmethod
    def backward(ctx: Any, selection_grad: None, owner_grad: torch.Tensor) -> tuple:
        """Shared KL consumers accumulate on the same owner edge before exchange.

        Args:
            ctx: Autograd context retaining the explicit gradient bridge.
            selection_grad: Unused gradient for the detached selection bank.
            owner_grad: Gradient from original-owner KL consumers.
        """
        del selection_grad
        return _dispatch_gradient(owner_grad, ctx.route, ctx.group), None, None, None, None, None


@dataclass
class AsyncSequenceDispatch:
    """Single-use launch handle owning send storage until the communication completes."""

    local: torch.Tensor
    send: torch.Tensor | None
    received: torch.Tensor | None
    handle: Any
    route: SequenceDispatchRoute
    group: Any
    sequence_dim: int
    gradient: SequenceDispatchGradient | None = None
    waited: bool = False

    def wait(self) -> torch.Tensor:
        """Finish the exchange and return the compact bank in its original layout."""
        if self.waited:
            raise RuntimeError("a sequence dispatch handle cannot be waited twice")
        self.waited = True
        output = self.local
        if self.received is not None:
            if self.handle is None:
                # Tensor consumption waits for the public collective while retaining its autograd edge.
                before = self.route.local_output_start
                prefix, suffix = self.received.split((before, self.received.shape[0] - before), dim=0)
                output = torch.cat((prefix, self.local, suffix), dim=0)
            else:
                output = _SequenceDispatchWait.apply(
                    self.local, self.received, self.handle, self.route, self.group, self.gradient,
                )
        self.send = None
        self.received = None
        return output.movedim(0, self.sequence_dim).contiguous()

    def wait_with_gradient(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a detached selection bank and a differentiable owner prefix.

        Requires an explicit restricted gradient route. Full/Reindex layers must
        share the second output for KL; only no-grad selection uses the first.
        This avoids allocating a zero gradient for worker-only selection rows.
        """
        if self.waited:
            raise RuntimeError("a sequence dispatch handle cannot be waited twice")
        if self.gradient is None:
            raise ValueError("separate selection and KL outputs require a dispatch gradient route")
        self.waited = True
        bank, owner = _SequenceDispatchOwnerWait.apply(
            self.local, self.received, self.handle, self.route, self.group, self.gradient,
        )
        self.send = None
        self.received = None
        return (bank.movedim(0, self.sequence_dim).contiguous(),
                owner.movedim(0, self.sequence_dim).contiguous())


def async_sequence_dispatch(tensor: torch.Tensor, sequence_dim: int,
                            route: SequenceDispatchRoute, group: Any, *,
                            gradient: SequenceDispatchGradient | None = None) -> AsyncSequenceDispatch:
    """Launch variable row exchange with an autograd edge attached at wait.

    Args:
        tensor: Contiguous local owner shard of a raw, compressed or Index K bank.
        sequence_dim: Sequence dimension; feature dimensions are transported unchanged.
        route: Immutable per-batch routing agreed by every member of the CP group.
        group: Existing framework-owned CP process group, in sequence-shard rank order.
        gradient: Optional restricted reverse route; all other output rows must have zero gradient.
    """
    if gradient is None and _is_tracing_or_compiling():
        return launch_differentiable_sequence_dispatch(tensor, sequence_dim, route, group)
    if not -tensor.ndim <= sequence_dim < tensor.ndim:
        raise ValueError("sequence dispatch dimension is outside the input tensor dimensions")
    sequence_dim %= tensor.ndim
    if tensor.shape[sequence_dim] != route.local_length:
        raise ValueError("sequence dispatch owner length does not match the bank's physical layout")
    if gradient is not None:
        total = route.local_length + sum(route.output_splits)
        if (gradient.route.local_length != route.local_length or gradient.start < 0
                or gradient.start + gradient.length > total
                or (route.local_length and
                    gradient.start + gradient.route.local_output_start != route.local_output_start)):
            raise ValueError("Dispatch gradient slice must retain the complete local shard in its original position")
    local = tensor.movedim(sequence_dim, 0).contiguous()
    if not route.needs_exchange:
        return AsyncSequenceDispatch(local, None, None, None, route, group, sequence_dim, gradient)
    send = pack_sequence_rows(local.detach(), route)
    received = local.new_empty((sum(route.output_splits), *local.shape[1:]))
    handle = dist.all_to_all_single(
        received, send, output_split_sizes=list(route.output_splits),
        input_split_sizes=list(route.input_splits), group=group, async_op=True,
    )
    return AsyncSequenceDispatch(local, send, received, handle, route, group, sequence_dim, gradient)


def launch_differentiable_sequence_dispatch(tensor: torch.Tensor, sequence_dim: int,
                                            route: SequenceDispatchRoute, group: Any) -> AsyncSequenceDispatch:
    """Launch a fully differentiable exchange for banks whose remote rows require gradients.

    Packing, local bypass and assembly retain ordinary autograd edges. The public
    collective reverses its splits in backward. Both transport and ordinary
    packing gradients keep the input dtype; no explicit FP32 owner buffer is
    introduced. The route's accumulate_fp32 flag applies only to custom dispatch.

    Args:
        tensor: Floating-point owner shard of main KV or Index K without query redistribution.
        sequence_dim: Sequence dimension; feature dimensions are transported unchanged.
        route: Immutable per-batch routing agreed by every member of the CP group.
        group: Existing framework-owned CP process group, in sequence-shard rank order.

    Returns:
        Single-use handle; wait consumes the asynchronous tensor and assembles the bank.
    """
    if not -tensor.ndim <= sequence_dim < tensor.ndim:
        raise ValueError("sequence dispatch dimension is outside the input tensor dimensions")
    sequence_dim %= tensor.ndim
    if tensor.shape[sequence_dim] != route.local_length:
        raise ValueError("sequence dispatch owner length does not match the bank's physical layout")
    local = tensor.movedim(sequence_dim, 0).contiguous()
    if not route.needs_exchange:
        return AsyncSequenceDispatch(local, None, None, None, route, group, sequence_dim)
    if _is_tracing_or_compiling():
        # Keep both transport readiness and overlapping slice gradients in FX.
        parts = [local.narrow(0, offset, count) for offset, count in route.owner_ranges() if count]
        send = torch.cat(parts, dim=0) if parts else local[:0]
        received = funcol.all_to_all_single_autograd(
            send, list(route.output_splits), list(route.input_splits), group,
        )
        return AsyncSequenceDispatch(local, send, received, None, route, group, sequence_dim)
    send = pack_sequence_rows(local, route)
    received = differentiable_all_to_all_single_async(
        send, list(route.input_splits), list(route.output_splits), group,
    )
    return AsyncSequenceDispatch(local, send, received, None, route, group, sequence_dim)


def _build_sliding_window_route(boundaries: tuple[int, ...], local_length: int, size: int,
                                rank: int, window: int) -> SequenceDispatchRoute:
    """Plan the same-document left halo; every rank agrees whether to exchange."""
    if local_length <= 0 or size <= 0 or not 0 <= rank < size or window <= 0:
        raise ValueError("SWA dispatch requires positive dimensions and a valid CP rank")
    if (len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != local_length * size
            or any(end <= start for start, end in zip(boundaries, boundaries[1:]))):
        raise ValueError("SWA document boundaries must span the full contiguous CP sequence")
    intervals = tuple(
        (max(boundaries[bisect_right(boundaries, peer * local_length) - 1], peer * local_length - window + 1),
         (peer + 1) * local_length)
        for peer in range(size)
    )
    return interval_route(local_length, rank, intervals)


_cached_sliding_window_route = lru_cache(maxsize=128)(_build_sliding_window_route)


def sliding_window_route(boundaries: tuple[int, ...], local_length: int, size: int,
                         rank: int, window: int) -> SequenceDispatchRoute:
    """Keep symbolic lengths in the current graph and reuse concrete routes across batches."""
    symbolic = isinstance(local_length, torch.SymInt) or any(isinstance(x, torch.SymInt) for x in boundaries)
    build = _build_sliding_window_route if symbolic else _cached_sliding_window_route
    return build(boundaries, local_length, size, rank, window)


@lru_cache(maxsize=128)
def document_prefix_route(boundaries: tuple[int, ...], local_length: int, size: int,
                          rank: int, ratio: int) -> SequenceDispatchRoute:
    """Route main KV prefixes with complete-block ownership."""
    if ratio not in (1, 2) or local_length <= 0 or size <= 0 or not 0 <= rank < size:
        raise ValueError("Main KV dispatch requires a supported ratio and equal positive raw CP shards")
    if (len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != local_length * size
            or any(end <= start for start, end in zip(boundaries, boundaries[1:]))):
        raise ValueError("Main KV document boundaries must span the complete contiguous CP sequence")
    keys = compressed_document_offsets(boundaries, ratio)
    owners = compressed_owner_offsets(boundaries, ratio, local_length)
    intervals = tuple(
        (keys[bisect_right(boundaries, peer * local_length) - 1], owners[peer + 1])
        for peer in range(size)
    )
    return interval_route(owners[rank + 1] - owners[rank], rank, intervals, owner_offsets=owners)


@dataclass(frozen=True)
class QueryPrefixPartition:
    """Valid local Q rows and document prefixes in a batch-major global bank.

    This plan does not communicate and owns no model tensors or loss policy.
    Each query interval is right-aligned with its selected original-token KV
    prefix. Documents absent from a rank do not become fake kernel inputs.
    """

    q_lengths: tuple[int, ...]
    k_lengths: tuple[int, ...]
    query_rows: torch.Tensor
    key_rows: torch.Tensor
    document_starts: torch.Tensor

    @property
    def sequence_lengths(self) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
        """Lengths consumed by packed operators, or None for an empty local Q shard."""
        return (self.q_lengths, self.k_lengths) if self.q_lengths else None

    @classmethod
    def build(cls, documents: list[tuple[int, int, int]], local_length: int, size: int,
              rank: int, device: torch.device) -> QueryPrefixPartition:
        """Map validated (batch, start, end) document ranges to one contiguous CP shard."""
        if local_length < 1 or size < 1 or not 0 <= rank < size:
            raise ValueError("query prefix partition requires a positive shard length and a valid rank")
        global_length = local_length * size
        begin, stop = rank*local_length, (rank+1)*local_length
        q_rows, k_rows, starts, q_lengths, k_lengths = [], [], [], [], []
        for b, start, end in documents:
            left, right = max(start, begin), min(end, stop)
            if left >= right:
                continue
            q_rows.extend(range(b*local_length+left-begin, b*local_length+right-begin))
            k_rows.extend(range(b*global_length+start, b*global_length+right))
            starts.extend([start]*(right-left))
            q_lengths.append(right-left)
            k_lengths.append(right-start)
        tensors = [torch.tensor(values, dtype=torch.long, device=device) for values in (q_rows, k_rows, starts)]
        return cls(tuple(q_lengths), tuple(k_lengths), *tensors)

    def local_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Exclude padding values before projection; zero ranks still participate in AG."""
        if not self.q_lengths:
            # Empty NPU index_copy is not a reliable zero-initialization operation.
            # Keep an empty input edge without reading padding or launching that copy.
            return torch.zeros_like(hidden_states) + hidden_states[..., :0].sum()
        flat = hidden_states.flatten(0, 1)
        clean = torch.zeros_like(flat).index_copy(0, self.query_rows, flat.index_select(0, self.query_rows))
        return clean.reshape_as(hidden_states)

    def query(self, tensor: torch.Tensor) -> torch.Tensor:
        """Compact only this rank's valid query tokens."""
        return tensor.flatten(0, 1).index_select(0, self.query_rows).unsqueeze(0)

    def restore(self, compact: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Restore physical local rows, including zeros for padding."""
        return torch.zeros_like(reference).flatten(0, 1).index_copy(
            0, self.query_rows, compact.squeeze(0)).reshape_as(reference)

    def key(self, gathered: torch.Tensor) -> torch.Tensor:
        """Select this rank's document prefixes from an already gathered [B,S,...] bank."""
        return gathered.flatten(0, 1).index_select(0, self.key_rows).unsqueeze(0)


def merge_row_ranges(ranges: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Merge adjacent storage intervals in payload order, preserving overlaps.

    Args:
        ranges: Ordered (start, count) pairs. A repeated row remains repeated.
    """
    merged = []
    for start, count in ranges:
        if not count:
            continue
        if merged and merged[-1][0] + merged[-1][1] == start:
            previous, length = merged[-1]
            merged[-1] = (previous, length + count)
        else:
            merged.append((start, count))
    return tuple(merged)


def expand_row_indices(ranges: tuple[tuple[int, int], ...]) -> torch.Tensor:
    """Expand (start, count) pairs into a single CPU index vector.

    Args:
        ranges: Ordered source intervals, including any repeated rows.
    """
    if not ranges:
        return torch.empty(0, dtype=torch.long, device="cpu")
    intervals = np.asarray(ranges, dtype=np.int64)
    counts = intervals[:, 1]
    offsets = np.cumsum(counts) - counts
    rows = np.repeat(intervals[:, 0] - offsets, counts)
    rows += np.arange(rows.size, dtype=np.int64)
    return torch.from_numpy(rows)


@dataclass(frozen=True)
class RowIndexPlan:
    """Immutable (start, count) pairs in packed order."""

    ranges: tuple[tuple[int, int], ...]
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Avoid rehashing thousands of ranges on every layer and LRU promotion."""
        object.__setattr__(self, "_cached_hash", hash(self.ranges))

    def __hash__(self) -> int:
        """Reuse the hash while equality still checks every interval."""
        return self._cached_hash


class RowIndexCache:
    """Bound immutable row-address storage and isolate producer streams."""

    def __init__(self, maximum_bytes: int) -> None:
        """Create a byte-bounded cache of immutable address vectors."""
        self.maximum_bytes = maximum_bytes
        self.retained_bytes = 0
        self.entries = OrderedDict()
        self.lock = RLock()

    @torch.inference_mode(False)
    def get(self, plan: RowIndexPlan, device: torch.device) -> torch.Tensor:
        """Return a ready address vector; oversized vectors remain uncached.

        Args:
            plan: Immutable source intervals in payload order.
            device: Device on which immutable metadata will be consumed.
        """
        stream = None if device.type == "cpu" else torch.get_device_module(device).current_stream(device)
        key = (plan, device, stream)
        with self.lock:
            cached = self.entries.get(key)
            if cached is not None:
                self.entries.move_to_end(key)
                return cached
            value = expand_row_indices(plan.ranges).to(device=device)
            size = value.untyped_storage().nbytes()
            if size <= self.maximum_bytes:
                while self.entries and (self.retained_bytes + size > self.maximum_bytes or len(self.entries) >= 32):
                    _, removed = self.entries.popitem(last=False)
                    self.retained_bytes -= removed.untyped_storage().nbytes()
                self.entries[key] = value
                self.retained_bytes += size
            return value

    def clear(self) -> None:
        """Release cached addresses without invalidating in-flight tensor references."""
        with self.lock:
            self.entries.clear()
            self.retained_bytes = 0


@lru_cache(maxsize=128)
def prepare_sequence_pack(route: SequenceDispatchRoute) -> RowIndexPlan:
    """Validate and coalesce (start, count) pairs in peer order.

    Args:
        route: Immutable source intervals and peer splits for this dispatch.
    """
    ranges = route.owner_ranges()
    for start, count in ranges:
        if count < 0 or (count and (start < 0 or start + count > route.local_length)):
            raise ValueError("Sequence pack ranges must lie within the local source bank")
    if sum(count for _, count in ranges) != sum(route.input_splits):
        raise ValueError("Sequence pack ranges do not match collective input splits")
    return RowIndexPlan(merge_row_ranges(ranges))


_PACK_ROWS = RowIndexCache(64 * 1024 * 1024)


def pack_sequence_rows(local: torch.Tensor, route: SequenceDispatchRoute) -> torch.Tensor:
    """Gather a fresh contiguous send buffer without per-interval tensor operations.

    Only immutable addresses are cached. The dispatch caller retains the returned
    buffer until the collective finishes. Differentiable callers retain the gather edge.

    Args:
        local: Local source rows participating in this communication route.
        route: Immutable source intervals and peer splits for this dispatch.
    """
    plan = prepare_sequence_pack(route)
    if local.shape[0] != route.local_length:
        raise ValueError("Sequence pack source length differs from its prepared route")
    if not plan.ranges:
        return local[:0]
    return local.index_select(0, _PACK_ROWS.get(plan, local.device))
