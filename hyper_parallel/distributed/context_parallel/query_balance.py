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
"""Shared document query scheduling and reversible row routes for CP operators."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from heapq import heapify, heappop, heapreplace
from itertools import accumulate
from operator import attrgetter


@dataclass(frozen=True, order=True)
class QueryTask:
    """A contiguous query interval in the original document coordinates."""

    document: int
    start: int
    end: int

    @property
    def length(self) -> int:
        """Return the number of real query rows, excluding any synthetic padding."""
        return self.end - self.start


def _merge_tasks(tasks: list[QueryTask]) -> tuple[QueryTask, ...]:
    merged = []
    for task in sorted(tasks, key=attrgetter("document", "start", "end")):
        if merged and merged[-1].document == task.document and merged[-1].end == task.start:
            merged[-1] = QueryTask(task.document, merged[-1].start, task.end)
        elif task.length:
            merged.append(task)
    return tuple(merged)


def _zigzag_tasks(lengths: tuple[int, ...], size: int) -> list[list[QueryTask]]:
    """Assign paired document chunks and evenly distribute their leading remainders."""
    assignments = [[] for _ in range(size)]
    remainders = []
    for document, length in enumerate(lengths):
        chunk, remainder = divmod(length, 2 * size)
        if remainder:
            remainders.append(QueryTask(document, 0, remainder))
        if chunk:
            for rank in range(size):
                for slot in (rank, 2 * size - 1 - rank):
                    start = remainder + slot * chunk
                    assignments[rank].append(QueryTask(document, start, start + chunk))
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
            assignments[rank].append(QueryTask(task.document, start, end))
            used += end - start
            start = end
    return assignments


def _validate_query_lengths(lengths: tuple[int, ...], size: int) -> None:
    if (not isinstance(size, int) or isinstance(size, bool) or size < 1 or not lengths
            or any(not isinstance(length, int) or isinstance(length, bool) or length < 1 for length in lengths)
            or sum(lengths) % size):
        raise ValueError("query plans require positive lengths and equal contiguous source shards")


@lru_cache(maxsize=128)
def query_task_plan(
        lengths: tuple[int, ...], size: int, load_balance: str = "none",
) -> tuple[tuple[QueryTask, ...], ...]:
    """Assign document-local queries with bounded worker capacity.

    Args:
        lengths: Positive global document lengths in packed order, shared by all ranks.
        size: Number of workers; total tokens must divide size.
        load_balance: Contiguous 'none' or per-document 'zigzag'.

    Returns:
        Sorted disjoint query intervals per worker. Zigzag keeps equal row counts.
    """
    _validate_query_lengths(lengths, size)
    if load_balance not in ("none", "zigzag"):
        raise ValueError("load_balance must be none or zigzag")
    local = sum(lengths) // size
    if load_balance == "none":
        boundaries = (0, *accumulate(lengths))
        return tuple(tuple(QueryTask(document, max(rank * local, begin) - begin,
                                      min((rank + 1) * local, end) - begin)
                           for document, (begin, end) in enumerate(zip(boundaries, boundaries[1:]))
                           if max(rank * local, begin) < min((rank + 1) * local, end))
                     for rank in range(size))
    assignments = _zigzag_tasks(lengths, size)
    return tuple(_merge_tasks(tasks) for tasks in assignments)


def _work_prefix(length: int, ratio: int) -> int:
    """Sum floor(i / ratio) for i in [1, length], using closed forms for ratios 1 and 2."""
    if ratio == 1:
        return length * (length + 1) // 2
    if ratio == 2:
        return length * length // 4
    groups, tail = divmod(length, ratio)
    return ratio * groups * (groups - 1) // 2 + groups * (tail + 1)


def _task_work(task: QueryTask, ratio: int) -> int:
    return _work_prefix(task.end, ratio) - _work_prefix(task.start, ratio)


def _row_groups(tasks: list[QueryTask], width: int) -> Iterator[tuple[QueryTask, ...]]:
    """Partition a virtual concatenation, preserving document coordinates and row order."""
    if width < 1:
        raise ValueError("Query row group width must be positive")
    group = []
    space = width
    for task in tasks:
        start = task.start
        while start < task.end:
            stop = min(start + space, task.end)
            group.append(task if stop - start == task.length else QueryTask(task.document, start, stop))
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
                    assignments[rank].append(QueryTask(document, start, start + chunk))
            pool_length = remainder
        else:
            pool_length = length
        prefix = pool_length % block
        if prefix:
            prefixes.append(QueryTask(document, 0, prefix))
        blocks.extend((QueryTask(document, start, start + block),) for start in range(prefix, pool_length, block))

    prefixes.sort(key=attrgetter("length"), reverse=True)
    tail = ()
    for group in _row_groups(prefixes, block):
        if sum(task.length for task in group) == block:
            blocks.append(group)
        else:
            tail = group
    return tuple(tuple(tasks) for tasks in assignments), tuple(blocks), tail


def _group_work(group: tuple[QueryTask, ...], ratio: int) -> int:
    """Count causal pairs independently in each original document of a scheduling block."""
    return sum(_task_work(task, ratio) for task in group)


def _assign_blocks(lengths: tuple[int, ...], size: int, ratio: int, block: int,
                   min_length: int | None, route_rank: int | None = None) -> list[list[QueryTask]]:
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


def _block_width(value: int | None) -> int:
    if value is None:
        return 2048
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("block_size must be a positive integer")
    return value


def _check_zigzag_threshold(mode: str, zigzag_min_length: int | None) -> None:
    if mode == "hybrid":
        if (not isinstance(zigzag_min_length, int) or isinstance(zigzag_min_length, bool)
                or zigzag_min_length < 1):
            raise ValueError("hybrid requires a positive zigzag_min_length")
    elif zigzag_min_length is not None:
        raise ValueError("zigzag_min_length requires hybrid")


def balanced_query_tasks(
        lengths: tuple[int, ...], size: int, mode: str, *, block_size: int | None = None,
        zigzag_min_length: int | None = None, ratio: int = 1,
) -> tuple[tuple[QueryTask, ...], ...]:
    """Plan equal real rows for packed causal attention or compressed Indexer selection.

    Args:
        lengths: Positive document lengths in the original logical order.
        size: Number of workers. Only the total row count must divide evenly.
        mode: Per-document zigzag, greedy blocks or a hybrid of both.
        block_size: Width of the greedy pool blocks. Defaults to 2048.
        zigzag_min_length: Inclusive document threshold required in hybrid mode.
        ratio: Key compression ratio. Dense causal GQA uses one.

    Returns:
        Per-worker intervals sorted by document and position, with adjacent intervals merged.
    """
    if not isinstance(ratio, int) or isinstance(ratio, bool) or ratio < 1:
        raise ValueError("ratio must be a positive integer")
    if mode == "zigzag":
        if block_size is not None or zigzag_min_length is not None:
            raise ValueError("zigzag does not use block_size or zigzag_min_length")
        return query_task_plan(lengths, size, "zigzag")
    if mode not in ("greedy", "hybrid"):
        raise ValueError("Expected zigzag, greedy or hybrid query allocation")
    _validate_query_lengths(lengths, size)
    block = _block_width(block_size)
    _check_zigzag_threshold(mode, zigzag_min_length)
    if size == 1:
        return query_task_plan(lengths, size)
    rows = _assign_blocks(lengths, size, ratio, block, zigzag_min_length)
    return tuple(_merge_tasks(row) for row in rows)


def hybrid_query_route_tasks(lengths: tuple[int, ...], size: int, rank: int, ratio: int,
                             block: int, min_length: int) -> tuple[tuple[QueryTask, ...], ...]:
    """Build only the hybrid tasks needed to route a single source shard.

    The local worker is complete. For other workers, paired fragments that
    cannot intersect this source may be omitted. Only ratios one and two have
    equal pair work on all workers and allow this shortcut.

    Args:
        lengths: Document lengths in logical order.
        size: Number of query workers.
        rank: Local source rank.
        ratio: Key compression ratio.
        block: Greedy block width.
        min_length: Inclusive document length for zigzag.

    Returns:
        Per-worker fragments required for local routing.
    """
    if ratio not in (1, 2) or not 0 <= rank < size:
        raise ValueError("Partial hybrid routing requires a valid rank and compression ratio 1 or 2")
    assignments = _assign_blocks(lengths, size, ratio, block, min_length, rank)
    return tuple(_merge_tasks(tasks) for tasks in assignments)


def _causal_peaks(plan: tuple[tuple[QueryTask, ...], ...]) -> tuple[int, int, int]:
    """Peak causal work, materialized KV rows and segment count after adjacent runs merge."""
    return (max(_group_work(row, 1) for row in plan),
            max(sum(task.end for task in row) for row in plan),
            max(map(len, plan)))


def _refine_tail_width(block: int, quota: int, longest: int, average: int) -> int:
    """Limit refinement to about eight blocks per rank and stop once the tail fits."""
    width = block
    while width > 1 and quota < 8 * width:
        tail_work = _work_prefix(longest, 1) - _work_prefix(max(0, longest - width), 1)
        if tail_work <= average:
            break
        width //= 2
    return width


def adaptive_causal_query_tasks(
        lengths: tuple[int, ...], size: int, block_size: int | None = None,
) -> tuple[tuple[QueryTask, ...], ...]:
    """Compare a packed causal GQA hybrid plan with at most one finer plan.

    Args:
        lengths: Positive global lengths in document order.
        size: Number of workers with equal real row quotas.
        block_size: Initial greedy block width, default 2048.

    Returns:
        The original hybrid plan unless finer blocks reduce the peak pair count
        within the row and segment limits. The limits are planning heuristics,
        not device memory guarantees.
    """
    block = _block_width(block_size)
    _validate_query_lengths(lengths, size)
    cutoff = 2 * size * block
    base = balanced_query_tasks(lengths, size, "hybrid", block_size=block, zigzag_min_length=cutoff)
    quota = sum(lengths) // size
    if size == 1 or quota >= 8 * block or block == 1:
        return base
    document_work = tuple(_work_prefix(length, 1) for length in lengths)
    average = sum(document_work) // size
    longest = max((length for length in lengths if length < cutoff), default=0)
    width = _refine_tail_width(block, quota, longest, average)
    if width == block:
        return base
    work, rows, segments = _causal_peaks(base)
    if work <= (sum(document_work) + size - 1) // size:
        return base
    # Stop at the first failed worker. Merging adjacent ranges preserves
    # causal work but must happen before charging KV rows and segment counts.
    row_limit = max(rows, 2 * quota + max(lengths))
    segment_limit = segments + 2 * sum(cost > average for cost in document_work)
    candidate = []
    for tasks in _assign_blocks(lengths, size, 1, width, 2 * size * width):
        row = _merge_tasks(tasks)
        if len(row) > segment_limit or sum(t.end for t in row) > row_limit or _group_work(row, 1) >= work:
            return base
        candidate.append(row)
    return tuple(candidate)


def _distribute_leading_remainder(assignments, document, workers, remainder):
    """Spread a document's leading remainder over only its participating ranks."""
    base, extra = divmod(remainder, len(workers))
    start = 0
    for index, worker in enumerate(workers):
        count = base + (index < extra)
        if count:
            assignments[worker].append(QueryTask(document, start, start + count))
        start += count


def _subring_zigzag(assignments, document, length, workers):
    """Pair causal head/tail chunks across the ranks intersecting one document."""
    chunk, remainder = divmod(length, 2 * len(workers))
    _distribute_leading_remainder(assignments, document, workers, remainder)
    for index, worker in enumerate(workers):
        for slot in (index, 2 * len(workers) - 1 - index):
            start = remainder + slot * chunk
            if chunk:
                assignments[worker].append(QueryTask(document, start, start + chunk))


@lru_cache(maxsize=128)
def query_task_plan_in_document_rings(
        lengths: tuple[int, ...], size: int, load_balance: str = "none",
) -> tuple[tuple[QueryTask, ...], ...]:
    """Balance each document only among CP ranks that intersect that document.

    Unlike ``query_task_plan``, this planner preserves the document's contiguous
    source-owner subring. It is used with document-pruned KV transport, so no
    query is moved to a rank outside the document's active ring.
    """
    if (not isinstance(size, int) or isinstance(size, bool) or size < 1
            or not lengths or any(not isinstance(length, int) or isinstance(length, bool) or length < 1
                                  for length in lengths)
            or sum(lengths) % size):
        raise ValueError("document subrings require positive lengths and equal contiguous source shards")
    if load_balance not in ("none", "zigzag"):
        raise ValueError("load_balance must be none or zigzag")
    local = sum(lengths) // size

    assignments = [[] for _ in range(size)]
    boundaries = (0, *accumulate(lengths))
    for document, (begin, end) in enumerate(zip(boundaries, boundaries[1:])):
        first = begin // local
        last = (end - 1) // local
        workers = tuple(range(first, last + 1))
        length = end - begin
        if load_balance == "none":
            for worker in workers:
                left = max(begin, worker * local) - begin
                right = min(end, (worker + 1) * local) - begin
                assignments[worker].append(QueryTask(document, left, right))
        elif load_balance == "zigzag":
            _subring_zigzag(assignments, document, length, workers)
    return tuple(_merge_tasks(tasks) for tasks in assignments)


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


@dataclass(frozen=True)
class QueryRoute:
    """Device-independent row ordering and matching variable collective splits."""

    input_splits: tuple[int, ...]
    output_splits: tuple[int, ...]
    send_rows: tuple[int, ...]
    receive_rows: tuple[int, ...]
    local_sources: tuple[int, ...]
    local_targets: tuple[int, ...]
    query_count: int


def query_route_ranges(assignments: tuple, lengths: tuple[int, ...], rank: int) -> tuple[tuple, tuple]:
    """Return compact owner-to-worker transfers for sorted, disjoint query tasks.

    Send ranges contain (source, count) for each remote worker. Receive ranges
    contain (source, target, count) per owner, including the local bypass.

    Args:
        assignments: Disjoint document intervals per destination rank.
        lengths: Document lengths in original order.
        rank: CP coordinate of the local input shard.
    """
    size = len(assignments)
    boundaries, local = (0, *accumulate(lengths)), sum(lengths) // size
    if not 0 <= rank < size:
        raise ValueError("rank must belong to the task plan")
    receives = _receive_ranges(assignments[rank], boundaries, size, local)
    sends = tuple(_send_ranges(tasks, boundaries, rank, local) if peer != rank else ()
                  for peer, tasks in enumerate(assignments))
    return sends, receives


@lru_cache(maxsize=128)
def query_route(assignments: tuple, lengths: tuple[int, ...], rank: int) -> QueryRoute:
    """Build a reversible owner-to-worker row route with local rows bypassing communication.

    Args:
        assignments: Complete query task plan for all workers.
        lengths: Document lengths in original order.
        rank: Local CP coordinate.
    """
    sends, receives = query_route_ranges(assignments, lengths, rank)
    return query_route_from_ranges(assignments[rank], rank, sends, receives)


def query_route_from_ranges(tasks: tuple, rank: int,
                       sends: tuple, receives: tuple) -> QueryRoute:
    """Preserve peer ordering and local bypass for either task-planning path."""
    send_rows, receive_rows, inputs, outputs = [], [], [], []
    for peer, sent in enumerate(sends):
        sent = sent if peer != rank else ()
        received = receives[peer] if peer != rank else ()
        inputs.append(sum(count for _, count in sent))
        outputs.append(sum(count for _, _, count in received))
        send_rows.extend(row for start, count in sent for row in range(start, start + count))
        receive_rows.extend(row for _, start, count in received for row in range(start, start + count))
    sources = tuple(row for start, _, count in receives[rank] for row in range(start, start + count))
    targets = tuple(row for _, start, count in receives[rank] for row in range(start, start + count))
    return QueryRoute(tuple(inputs), tuple(outputs),
                        tuple(send_rows), tuple(receive_rows), sources, targets,
                        sum(task.length for task in tasks))
