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
"""No-grad query-task redistribution for compressed Indexer selection.

Main attention, teacher and KL retain the original sequence ownership. Selection
exchanges low-rank query residuals, merge weights and original rotary embeddings;
receivers project Indexer Q and return integer TopK results. The canonical Index K
bank remains differentiable and is never repacked by this communication layer.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import lru_cache
from heapq import heapify, heappop, heapreplace
from itertools import accumulate
from operator import attrgetter
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.distributed.context_parallel.sequence_dispatch import expand_row_indices, merge_row_ranges


def resolve_indexer_balance_block_size(mode: str, block_size: int | None) -> int | None:
    """Resolve the greedy-pool query block option, defaulting to 2048 rows.

    Args:
        mode: Indexer selection strategy.
        block_size: Optional number of real query rows per block. Only greedy and
            hybrid accept an explicit value, which must be a positive integer.
    """
    if mode not in ("none", "zigzag", "greedy", "hybrid"):
        raise ValueError("indexer_load_balance must be 'none', 'zigzag', 'greedy' or 'hybrid'")
    if block_size is not None:
        if mode not in ("greedy", "hybrid"):
            raise ValueError("indexer_balance_block_size requires indexer_load_balance='greedy' or 'hybrid'")
        if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size < 1:
            raise ValueError("indexer_balance_block_size must be a positive integer")
    return (2048 if block_size is None else block_size) if mode in ("greedy", "hybrid") else None


def validate_indexer_hybrid_threshold(mode: str, min_length: int | None) -> None:
    """Require an explicit raw-token document threshold only for hybrid scheduling.

    The threshold selects complete zigzag fragments independently of CP size and
    the greedy block size. No performance threshold is chosen implicitly.

    Args:
        mode: Selected Indexer load-balancing strategy.
        min_length: Explicit positive raw-token document threshold for hybrid.
    """
    if mode != "hybrid":
        if min_length is not None:
            raise ValueError("indexer_zigzag_min_length requires indexer_load_balance='hybrid'")
    elif not isinstance(min_length, int) or isinstance(min_length, bool) or min_length < 1:
        raise ValueError(
            "indexer_load_balance='hybrid' requires an explicit positive integer indexer_zigzag_min_length"
        )


@dataclass(frozen=True, order=True)
class IndexerTask:
    """A contiguous query interval in the original document coordinates."""

    document: int
    start: int
    end: int

    @property
    def length(self) -> int:
        """Return the number of real query rows, excluding any synthetic padding."""
        return self.end - self.start


def _merge_tasks(tasks: list[IndexerTask]) -> tuple[IndexerTask, ...]:
    merged = []
    for task in sorted(tasks, key=attrgetter("document", "start", "end")):
        if merged and merged[-1].document == task.document and merged[-1].end == task.start:
            merged[-1] = IndexerTask(task.document, merged[-1].start, task.end)
        elif task.length:
            merged.append(task)
    return tuple(merged)


def _work_prefix(length: int, ratio: int) -> int:
    """Sum floor(i / ratio) for i in [1, length], using closed forms for ratios 1 and 2."""
    if ratio == 1:
        return length * (length + 1) // 2
    if ratio == 2:
        return length * length // 4
    groups, tail = divmod(length, ratio)
    return ratio * groups * (groups - 1) // 2 + groups * (tail + 1)


def _task_work(task: IndexerTask, ratio: int) -> int:
    return _work_prefix(task.end, ratio) - _work_prefix(task.start, ratio)


def _zigzag_tasks(lengths: tuple[int, ...], size: int) -> list[list[IndexerTask]]:
    """Assign paired document chunks and evenly distribute their leading remainders."""
    assignments = [[] for _ in range(size)]
    remainders = []
    for document, length in enumerate(lengths):
        chunk, remainder = divmod(length, 2 * size)
        if remainder:
            remainders.append(IndexerTask(document, 0, remainder))
        if chunk:
            for rank in range(size):
                for slot in (rank, 2 * size - 1 - rank):
                    start = remainder + slot * chunk
                    assignments[rank].append(IndexerTask(document, start, start + chunk))
    # All ranks already own equally many paired rows. Distribute the real
    # remainder rows evenly without inserting tokens into any document.
    capacity = sum(task.length for task in remainders) // size
    rank, used = 0, 0
    for task in remainders:
        start = task.start
        while start < task.end:
            if used == capacity:
                rank += 1
                used = 0
            end = min(task.end, start + capacity - used)
            assignments[rank].append(IndexerTask(task.document, start, end))
            used += end - start
            start = end
    return assignments


def _row_groups(tasks: list[IndexerTask], width: int) -> Iterator[tuple[IndexerTask, ...]]:
    """Partition a virtual concatenation, preserving document coordinates and row order."""
    if width < 1:
        raise ValueError("Indexer row group width must be positive")
    group = []
    space = width
    for task in tasks:
        start = task.start
        while start < task.end:
            stop = min(start + space, task.end)
            group.append(task if stop - start == task.length else IndexerTask(task.document, start, stop))
            space -= stop - start
            start = stop
            if not space:
                yield tuple(group)
                group = []
                space = width
    if group:
        yield tuple(group)


@lru_cache(maxsize=128)
def _initial_tasks(lengths: tuple[int, ...], size: int, block: int,
                   min_length: int | None, route_rank: int | None = None) -> tuple:
    """Build the common block pool and only the pairs needed for the requested routes."""
    assignments = [[] for _ in range(size)]
    first, last = 0, len(lengths)
    if route_rank is not None:
        boundaries = (0, *accumulate(lengths))
        local = boundaries[-1] // size
        first = bisect_right(boundaries, route_rank * local) - 1
        last = bisect_left(boundaries, (route_rank + 1) * local)
    blocks, prefixes = [], []
    for document, length in enumerate(lengths):
        if min_length is not None and length >= max(2 * size, min_length):
            chunk, remainder = divmod(length, 2 * size)
            # Keep all receivers of local Q/K rows, but only our own worker's
            # pair for documents outside this source shard.
            for rank in (range(size) if first <= document < last else (route_rank,)):
                for slot in (rank, 2 * size - 1 - rank):
                    start = remainder + slot * chunk
                    assignments[rank].append(IndexerTask(document, start, start + chunk))
            pool_length = remainder
        else:
            pool_length = length
        prefix = pool_length % block
        if prefix:
            prefixes.append(IndexerTask(document, 0, prefix))
        blocks.extend((IndexerTask(document, start, start + block),) for start in range(prefix, pool_length, block))

    prefixes.sort(key=attrgetter("length"), reverse=True)
    tail = ()
    for group in _row_groups(prefixes, block):
        if sum(task.length for task in group) == block:
            blocks.append(group)
        else:
            tail = group
    return tuple(tuple(tasks) for tasks in assignments), tuple(blocks), tail


def _group_work(group: tuple[IndexerTask, ...], ratio: int) -> int:
    """Count causal pairs independently in each original document of a scheduling block."""
    return sum(_task_work(task, ratio) for task in group)


def _assign_blocks(lengths: tuple[int, ...], size: int, ratio: int, block: int,
                   min_length: int | None, route_rank: int | None = None) -> list[list[IndexerTask]]:
    """Assign whole blocks, then split only the last incomplete round evenly by real rows."""
    initial, blocks, tail = _initial_tasks(lengths, size, block, min_length, route_rank)
    assignments = [list(tasks) for tasks in initial]
    if not blocks and not tail:
        return assignments
    # Mirrored chunks have equal total work at r1 and r2. For an odd chunk
    # length their starts have opposite parity, cancelling the r2 rounding.
    # Subtract this common cost before allocating the pool, even on a rank
    # that only expanded its own pairs for some documents.
    costs = [0] * size if ratio in (1, 2) else [_group_work(tasks, ratio) for tasks in initial]
    quota, extra = divmod(len(blocks), size)
    ordered = sorted(((_group_work(group, ratio), group) for group in blocks),
                     key=lambda item: item[0], reverse=True)
    # Reserve the highest-cost excess blocks for the last round so they can
    # be shared. A worker leaves the heap after receiving its full block quota.
    available = [(cost, 0, rank) for rank, cost in enumerate(costs)]
    heapify(available)
    for work, group in ordered[extra:]:
        cost, used, rank = available[0]
        assignments[rank].extend(group)
        costs[rank] = cost + work
        if used + 1 == quota:
            heappop(available)
        else:
            heapreplace(available, (costs[rank], used + 1, rank))

    # Fewer than size blocks remain. The total is divisible by size even
    # when neither the original pool nor one worker's share divides by block.
    rest = [task for _, group in ordered[:extra] for task in group]
    rest.extend(tail)
    if rest:
        width = (extra * block + sum(task.length for task in tail)) // size
        shares = sorted(_row_groups(rest, width), key=lambda group: _group_work(group, ratio), reverse=True)
        for rank, share in zip(sorted(range(size), key=costs.__getitem__), shares, strict=True):
            assignments[rank].extend(share)
    return assignments


def _validate_task_plan(lengths: tuple[int, ...], size: int, ratio: int, mode: str,
                        block_size: int | None) -> int | None:
    """Keep input validation identical for direct and all-worker planning."""
    if size < 1 or ratio < 1 or not lengths or min(lengths) < 1 or sum(lengths) % size:
        raise ValueError("Indexer balance needs positive document lengths/ratio and an equal contiguous CP partition")
    block = resolve_indexer_balance_block_size(mode, block_size)
    if mode not in ("zigzag", "greedy", "hybrid"):
        raise ValueError("Indexer task mode must be 'zigzag', 'greedy' or 'hybrid'")
    return block


@lru_cache(maxsize=128)
def indexer_task_plan(lengths: tuple[int, ...], size: int, ratio: int, mode: str,
                      block_size: int | None = None, zigzag_min_length: int | None = None) -> tuple:
    """Assign real queries using zigzag, greedy or a shared-budget hybrid plan.

    Args:
        lengths: Global document lengths in packed order.
        size: CP group size; total packed tokens must divide this value.
        ratio: Compression ratio used by the unchanged Indexer kernel.
        mode: 'zigzag' pairs document tails and heads after removing the leading
            remainder; 'greedy' weights blocks by the number of causal Q/K pairs;
            'hybrid' keeps long-document zigzag fragments and balances their
            leading remainders and all shorter documents in a shared pool.
        block_size: Exact number of original Q rows per scheduling block. Greedy
            and hybrid default to 2048. Only an incomplete final round is pooled
            and divided by real rows. Omit this option for zigzag.
        zigzag_min_length: Hybrid-only minimum document length in original tokens.
            Must be specified explicitly. Eligible fragments remain whole,
            independently of block_size. Documents shorter than 2*size enter the
            shared pool because they have no complete zigzag fragments.

    Returns:
        Sorted, disjoint tasks covering exactly the original local query count per worker.
    """
    block = _validate_task_plan(lengths, size, ratio, mode, block_size)
    validate_indexer_hybrid_threshold(mode, zigzag_min_length)
    if mode == "zigzag":
        assignments = _zigzag_tasks(lengths, size)
    else:
        assignments = _assign_blocks(lengths, size, ratio, block, zigzag_min_length)
    return tuple(_merge_tasks(tasks) for tasks in assignments)


@lru_cache(maxsize=128)
def indexer_route_tasks(lengths: tuple[int, ...], size: int, rank: int, ratio: int, mode: str,
                        block_size: int | None, zigzag_min_length: int | None) -> tuple:
    """Return routing tasks and whether paired fragments require a group exchange.

    The local worker's assignment is complete. Remote assignments may omit
    pairs outside the local source's documents. Use indexer_task_plan for a
    complete view of all workers.

    Args:
        lengths: Global raw document lengths.
        size: Number of CP ranks.
        rank: Local source and worker rank.
        ratio: Raw tokens per compressed key.
        mode: Validated allocation strategy.
        block_size: Greedy pool block size.
        zigzag_min_length: Hybrid long-document threshold.
    """
    if mode == "none":
        return ((),) * size, False
    if mode != "hybrid" or ratio not in (1, 2) or size == 1:
        return indexer_task_plan(lengths, size, ratio, mode, block_size, zigzag_min_length), False
    block = _validate_task_plan(lengths, size, ratio, mode, block_size)
    validate_indexer_hybrid_threshold(mode, zigzag_min_length)
    if max(lengths) < max(2 * size, zigzag_min_length):
        return indexer_task_plan(lengths, size, ratio, mode, block, zigzag_min_length), False
    assignments = _assign_blocks(lengths, size, ratio, block, zigzag_min_length, rank)
    # All workers need at least the first key of a paired document, including
    # workers whose own shard contains no rows of that document.
    return tuple(_merge_tasks(tasks) for tasks in assignments), True


def _segments(tasks: tuple, lengths: tuple[int, ...], ratio: int) -> tuple:
    key_bases = (0, *accumulate(length // ratio for length in lengths))
    result, cursor = [], 0
    for task in tasks:
        base = key_bases[task.document]
        result.append((cursor, cursor + task.length, base, base + task.end // ratio, task.end % ratio))
        cursor += task.length
    return tuple(result)


def _send_ranges(tasks: tuple, boundaries: tuple[int, ...], owner: int, local: int) -> tuple:
    """Find only tasks intersecting this owner in each sorted worker assignment."""
    first, last = owner * local, (owner + 1) * local
    start = bisect_right(tasks, first, key=lambda task: boundaries[task.document] + task.end)
    result = []
    for index in range(start, len(tasks)):
        task = tasks[index]
        begin, end = boundaries[task.document] + task.start, boundaries[task.document] + task.end
        if begin >= last:
            break
        begin, end = max(first, begin), min(last, end)
        result.append((begin - first, end - begin))
    return tuple(result)


def _receive_ranges(tasks: tuple, boundaries: tuple[int, ...], size: int, local: int) -> tuple:
    """Index a worker's tasks by owner once, retaining its original packed offsets."""
    owners, cursor = [[] for _ in range(size)], 0
    for task in tasks:
        begin, end = boundaries[task.document] + task.start, boundaries[task.document] + task.end
        for owner in range(begin // local, (end - 1) // local + 1):
            first, last = max(begin, owner * local), min(end, (owner + 1) * local)
            owners[owner].append((first - owner * local, cursor + first - begin, last - first))
        cursor += task.length
    return tuple(tuple(rows) for rows in owners)


def _append_ordered_task(tasks: list[IndexerTask], document: int, start: int, end: int) -> None:
    """Merge an already ordered interval without sorting the worker's tasks."""
    if start >= end:
        return
    if tasks and tasks[-1].document == document and tasks[-1].end == start:
        tasks[-1] = IndexerTask(document, tasks[-1].start, end)
    else:
        tasks.append(IndexerTask(document, start, end))


@lru_cache(maxsize=128)
def _zigzag_rank_tasks(lengths: tuple[int, ...], size: int, rank: int) -> tuple[IndexerTask, ...]:
    """Construct only this worker's paired chunks and share of leading remainders."""
    capacity = sum(length % (2 * size) for length in lengths) // size
    first, last = rank * capacity, (rank + 1) * capacity
    pooled, tasks = 0, []
    for document, length in enumerate(lengths):
        chunk, remainder = divmod(length, 2 * size)
        _append_ordered_task(tasks, document, max(0, first - pooled), min(remainder, last - pooled))
        pooled += remainder
        if chunk:
            for slot in (rank, 2 * size - 1 - rank):
                start = remainder + slot * chunk
                _append_ordered_task(tasks, document, start, start + chunk)
    return tuple(tasks)


def _zigzag_intersections(length: int, size: int, pooled: int, capacity: int,
                          begin: int, end: int) -> Iterator[tuple[int, int, int]]:
    """Yield each destination intersecting an owner's interval in one document."""
    chunk, remainder = divmod(length, 2 * size)
    # Positive remainders imply positive capacity after validating total % size.
    while begin < min(end, remainder):
        peer = (pooled + begin) // capacity
        stop = min(end, remainder, (peer + 1) * capacity - pooled)
        yield peer, begin, stop - begin
        begin = stop
    while begin < end:
        slot = (begin - remainder) // chunk
        peer = min(slot, 2 * size - 1 - slot)
        stop = min(end, remainder + (slot + 1) * chunk)
        yield peer, begin, stop - begin
        begin = stop


def _zigzag_send_ranges(lengths: tuple[int, ...], size: int, rank: int, boundaries: tuple) -> tuple:
    """Invert zigzag placement for local rows instead of visiting all workers."""
    local = boundaries[-1] // size
    pooled = (0, *accumulate(length % (2 * size) for length in lengths))
    capacity = pooled[-1] // size
    first, last = rank * local, (rank + 1) * local
    sends = [[] for _ in range(size)]
    document = bisect_right(boundaries, first) - 1
    while document < len(lengths) and boundaries[document] < last:
        for peer, start, count in _zigzag_intersections(
                lengths[document], size, pooled[document], capacity,
                max(0, first - boundaries[document]), min(lengths[document], last - boundaries[document])):
            sends[peer].append((boundaries[document] + start - first, count))
        document += 1
    return tuple(tuple(ranges) for ranges in sends)


@dataclass(frozen=True)
class IndexerRoute:
    """Immutable interval ordering and collective splits, without per-token Python IDs."""

    segments: tuple
    input_splits: tuple[int, ...]
    output_splits: tuple[int, ...]
    send_ranges: tuple[tuple[int, int], ...]
    receive_ranges: tuple[tuple[int, int], ...]
    local_source_ranges: tuple[tuple[int, int], ...]
    local_target_ranges: tuple[tuple[int, int], ...]
    query_count: int
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Hash immutable metadata once; equality still checks every routing field."""
        object.__setattr__(self, "_cached_hash", hash((
            self.segments, self.input_splits, self.output_splits, self.send_ranges,
            self.receive_ranges, self.local_source_ranges, self.local_target_ranges, self.query_count,
        )))

    def __hash__(self) -> int:
        """Avoid rescanning a long route on each device-index cache lookup."""
        return self._cached_hash


@lru_cache(maxsize=128)
def _zigzag_transport(lengths: tuple[int, ...], size: int, rank: int) -> IndexerRoute:
    """Share raw-Q transport across ratios; only K segments depend on compression."""
    boundaries = (0, *accumulate(lengths))
    tasks = _zigzag_rank_tasks(lengths, size, rank)
    sends = _zigzag_send_ranges(lengths, size, rank, boundaries)
    receives = _receive_ranges(tasks, boundaries, size, boundaries[-1] // size)
    return _route_from_ranges(tasks, lengths, rank, 1, sends, receives)


@lru_cache(maxsize=128)
def indexer_route(lengths: tuple[int, ...], size: int, rank: int, ratio: int, mode: str,
                  block_size: int | None = None, zigzag_min_length: int | None = None) -> IndexerRoute:
    """Keep self-owned tasks local and communicate the remaining rows in owner order.

    Args:
        lengths: Shared document lengths in raw tokens.
        size: Number of ranks in the CP group.
        rank: Current rank within the CP group.
        ratio: Compression ratio used by the Indexer.
        mode: Zigzag, greedy or hybrid task allocation.
        block_size: Exact greedy block length before the final partial round.
        zigzag_min_length: Hybrid-only long-document threshold.

    Returns:
        Immutable input/result route with a local-task bypass.
    """
    if not 0 <= rank < size:
        raise ValueError("Indexer balance rank must be inside its CP group")
    if mode == "zigzag":
        _validate_task_plan(lengths, size, ratio, mode, block_size)
        validate_indexer_hybrid_threshold(mode, zigzag_min_length)
        transport = _zigzag_transport(lengths, size, rank)
        if ratio == 1:
            return transport
        return replace(transport, segments=_segments(_zigzag_rank_tasks(lengths, size, rank), lengths, ratio))
    assignments, _ = indexer_route_tasks(lengths, size, rank, ratio, mode, block_size, zigzag_min_length)
    return _route_from_tasks(assignments, lengths, rank, ratio)


def _route_from_tasks(assignments: tuple, lengths: tuple[int, ...], rank: int, ratio: int) -> IndexerRoute:
    size = len(assignments)
    boundaries, local = (0, *accumulate(lengths)), sum(lengths) // size
    receives = _receive_ranges(assignments[rank], boundaries, size, local)
    sends = tuple(_send_ranges(tasks, boundaries, rank, local) if peer != rank else ()
                  for peer, tasks in enumerate(assignments))
    return _route_from_ranges(assignments[rank], lengths, rank, ratio, sends, receives)


def _route_from_ranges(tasks: tuple, lengths: tuple[int, ...], rank: int, ratio: int,
                       sends: tuple, receives: tuple) -> IndexerRoute:
    """Preserve peer ordering and local bypass for either task-planning path.

    Merging storage intervals does not merge attention documents or change peer
    splits. Each index vector retains exactly the original row order.
    """
    inputs, outputs, send_ranges, receive_ranges = [], [], [], []
    for peer, (sent, received) in enumerate(zip(sends, receives)):
        if peer == rank:
            inputs.append(0)
            outputs.append(0)
            continue
        inputs.append(sum(count for _, count in sent))
        outputs.append(sum(count for _, _, count in received))
        send_ranges.extend(sent)
        receive_ranges.extend((start, count) for _, start, count in received)
    sent, received = merge_row_ranges(send_ranges), merge_row_ranges(receive_ranges)
    sources = merge_row_ranges((start, count) for start, _, count in receives[rank])
    targets = merge_row_ranges((start, count) for _, start, count in receives[rank])
    return IndexerRoute(
        _segments(tasks, lengths, ratio), tuple(inputs), tuple(outputs), sent, received, sources, targets,
        sum(task.length for task in tasks),
    )


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _device_rows(route: IndexerRoute, device: torch.device) -> tuple:
    return tuple(expand_row_indices(ranges).to(device=device) for ranges in
                 (route.send_ranges, route.receive_ranges, route.local_source_ranges, route.local_target_ranges))


def _exchange_rows(tensor: torch.Tensor, route: IndexerRoute, group: Any, rows: tuple) -> torch.Tensor:
    """Exchange remote rows and place local bypass rows in worker task order."""
    send_rows, receive_rows, local_sources, local_targets = rows
    send = tensor.index_select(0, send_rows).contiguous()
    received = tensor.new_empty((sum(route.output_splits), *tensor.shape[1:]))
    work = dist.all_to_all_single(received, send, list(route.output_splits), list(route.input_splits),
                                  group=group, async_op=True)
    output = tensor.new_empty((route.query_count, *tensor.shape[1:]))
    output.index_copy_(0, local_targets, tensor.index_select(0, local_sources))
    work.wait()
    output.index_copy_(0, receive_rows, received)
    return output


def _exchange_inputs(inputs: tuple[torch.Tensor, ...], route: IndexerRoute, group: Any, rows: tuple) -> tuple:
    """Pack fields of equal dtype together without rounding the original RoPE values."""
    by_dtype = {}
    for index, tensor in enumerate(inputs):
        by_dtype.setdefault(tensor.dtype, []).append(index)
    outputs = [None] * len(inputs)
    for indices in by_dtype.values():
        widths = [inputs[index].shape[-1] for index in indices]
        packed = torch.cat([inputs[index][0] for index in indices], dim=-1)
        received = _exchange_rows(packed, route, group, rows)
        for index, value in zip(indices, received.split(widths, dim=-1)):
            outputs[index] = value.unsqueeze(0).contiguous()
    return tuple(outputs)


@torch.no_grad()
def balanced_indexer_select(query_residual: torch.Tensor, weights: torch.Tensor,
                            position_embeddings: tuple[torch.Tensor, torch.Tensor], selector: Callable,
                            lengths: tuple[int, ...], ratio: int, mode: str, group: Any,
                            block_size: int | None = None, zigzag_min_length: int | None = None) -> torch.Tensor:
    """Redistribute low-rank selection inputs and return TopK to the original owners.

    Args:
        query_residual: Local low-rank query residual [1, local tokens, q_lora_rank].
        weights: Local merge weights [1, local tokens, heads].
        position_embeddings: Original per-token cos/sin, each [1, local tokens, rotary/2].
            All payload dtypes are preserved; tensors of equal dtype share a collective.
        selector: Callable (qr, weights, (cos, sin), segments) that projects Indexer Q
            with the current layer parameters and selects against the planned Index K bank.
            It runs without autograd; owner-side Q and weights retain their KL gradients.
        lengths: Global original document lengths; no per-document CP padding is added.
        ratio: Compression ratio used by this selection layer.
        mode: 'zigzag', 'greedy' or 'hybrid', identical on all CP ranks.
        group: Original sequence-ordered CP process group.
        block_size: Greedy task length in original query rows; see indexer_task_plan.
        zigzag_min_length: Hybrid-only minimum original document length.
    """
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    inputs = (query_residual, weights, *position_embeddings)
    if (len(position_embeddings) != 2 or query_residual.ndim != 3 or query_residual.shape[0] != 1
            or query_residual.shape[1] * size != sum(lengths)):
        raise ValueError("Indexer balance requires batch one and equal contiguous source query shards")
    if any(tensor.ndim != 3 or tensor.shape[:2] != query_residual.shape[:2]
           or tensor.device != query_residual.device for tensor in inputs):
        raise ValueError("Indexer qr, weights and rotary embeddings must have matching batch/token axes and device")
    route = indexer_route(lengths, size, rank, ratio, mode, block_size,
                           zigzag_min_length)
    rows = _device_rows(route, query_residual.device)
    balanced_qr, balanced_weights, cos, sin = _exchange_inputs(inputs, route, group, rows)
    selected = selector(balanced_qr, balanced_weights, (cos, sin), route.segments)[0]
    send_rows, receive_rows, local_sources, local_targets = rows
    send = selected.index_select(0, receive_rows).contiguous()
    received = selected.new_empty((sum(route.input_splits), selected.shape[-1]))
    work = dist.all_to_all_single(received, send, list(route.input_splits), list(route.output_splits),
                                  group=group, async_op=True)
    output = selected.new_empty((query_residual.shape[1], selected.shape[-1]))
    output.index_copy_(0, local_sources, selected.index_select(0, local_targets))
    work.wait()
    output.index_copy_(0, send_rows, received)
    return output.unsqueeze(0)


@dataclass
class _PendingRows:
    """Own communication buffers until the receive is safe to consume."""

    send: torch.Tensor | None
    received: torch.Tensor | None
    output: torch.Tensor | None
    receive_rows: torch.Tensor
    work: Any
    consumed: bool = False

    @torch.no_grad()
    def wait(self) -> torch.Tensor:
        """Wait once, then restore received rows and release transfer storage."""
        if self.consumed:
            raise RuntimeError("Indexer communication handle cannot be consumed twice")
        self.consumed = True
        self.work.wait()
        output = self.output
        output.index_copy_(0, self.receive_rows, self.received)
        self.send = self.received = self.output = self.work = None
        return output


@dataclass
class IndexerInputExchange:
    """One balanced query dispatch with original routing and dtype groups."""

    route: IndexerRoute
    rows: tuple
    group: Any
    owner_queries: int
    transfers: tuple
    fields: tuple
    widths: tuple
    consumed: bool = False

    @torch.no_grad()
    def wait(self) -> tuple:
        """Restore qr, weights and original RoPE after all input launches."""
        if self.consumed:
            raise RuntimeError("Indexer input exchange cannot be consumed twice")
        self.consumed = True
        outputs = [None] * len(self.widths)
        for transfer, indices in zip(self.transfers, self.fields):
            merged = transfer.wait()
            for index, value in zip(indices, merged.split([self.widths[i] for i in indices], dim=-1)):
                outputs[index] = value.unsqueeze(0).contiguous()
        self.transfers = ()
        return tuple(outputs)

    @torch.no_grad()
    def launch_result(self, selected: torch.Tensor) -> _PendingRows:
        """Return selection IDs while owner-side differentiable projections run.

        Args:
            selected: TopK IDs with one row per worker query, in worker order.
        """
        send_rows, receive_rows, local_sources, local_targets = self.rows
        send = selected.index_select(0, receive_rows).contiguous()
        received = selected.new_empty((sum(self.route.input_splits), selected.shape[-1]))
        work = dist.all_to_all_single(
            received, send, list(self.route.input_splits), list(self.route.output_splits),
            group=self.group, async_op=True,
        )
        output = selected.new_empty((self.owner_queries, selected.shape[-1]))
        output.index_copy_(0, local_sources, selected.index_select(0, local_targets))
        return _PendingRows(send, received, output, send_rows, work)


@torch.no_grad()
def launch_indexer_inputs(
        query_residual: torch.Tensor, weights: torch.Tensor, embeddings: tuple,
        lengths: tuple[int, ...], ratio: int, mode: str, group: Any,
        block_size: int | None = None, zigzag_min_length: int | None = None,
        *, prepared_route: IndexerRoute | None = None,
) -> IndexerInputExchange:
    """Launch all selection input fields without waiting for worker readiness.

    Args:
        query_residual: Owner qr, shaped [1, local Q, q_lora_rank].
        weights: Owner Indexer merge weights.
        embeddings: Original cos/sin; retain their dtypes and positions.
        lengths: Global document lengths for contiguous CP ownership.
        ratio: Key compression ratio.
        mode: Existing zigzag, greedy or hybrid task assignment.
        group: CP process group.
        block_size: Greedy task length in original query rows.
        zigzag_min_length: Hybrid long-document threshold.
        prepared_route: Validated batch-owned route supplied by the CP adapter.

    Returns:
        Single-use handle retaining transfer storage until wait.
    """
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    inputs = (query_residual, weights, *embeddings)
    if (len(embeddings) != 2 or query_residual.ndim != 3 or query_residual.shape[0] != 1
            or query_residual.shape[1] * size != sum(lengths)):
        raise ValueError("Indexer balance requires batch one and equal contiguous source query shards")
    if any(value.ndim != 3 or value.shape[:2] != query_residual.shape[:2]
           or value.device != query_residual.device for value in inputs):
        raise ValueError("Indexer qr, weights and rotary embeddings must share token axes and device")
    route = prepared_route
    if route is None:
        route = indexer_route(lengths, size, rank, ratio, mode, block_size, zigzag_min_length)
    rows = _device_rows(route, query_residual.device)
    send_rows, receive_rows, local_sources, local_targets = rows
    grouped = {}
    for index, value in enumerate(inputs):
        grouped.setdefault(value.dtype, []).append(index)
    transfers, fields = [], []
    for indices in grouped.values():
        packed = torch.cat([inputs[index][0] for index in indices], dim=-1)
        send = packed.index_select(0, send_rows).contiguous()
        received = packed.new_empty((sum(route.output_splits), packed.shape[-1]))
        work = dist.all_to_all_single(
            received, send, list(route.output_splits), list(route.input_splits), group=group, async_op=True,
        )
        output = packed.new_empty((route.query_count, packed.shape[-1]))
        output.index_copy_(0, local_targets, packed.index_select(0, local_sources))
        transfers.append(_PendingRows(send, received, output, receive_rows, work))
        fields.append(tuple(indices))
    return IndexerInputExchange(route, rows, group, query_residual.shape[1], tuple(transfers),
                                tuple(fields), tuple(value.shape[-1] for value in inputs))
