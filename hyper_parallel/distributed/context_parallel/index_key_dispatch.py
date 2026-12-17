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
"""Document-prefix Index K demand, compact coordinates and differentiable dispatch."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import accumulate
from operator import attrgetter

import torch

from hyper_parallel.distributed.context_parallel.compressed_document import (
    compressed_document_offsets, compressed_owner_offsets,
)
from hyper_parallel.distributed.context_parallel.indexer_balance import (
    indexer_route_tasks, resolve_indexer_balance_block_size, validate_indexer_hybrid_threshold,
)
from hyper_parallel.distributed.context_parallel.sequence_dispatch import (
    SequenceDispatchGradient, SequenceDispatchRoute,
    document_prefix_route, expand_row_indices, multi_interval_route,
)


@dataclass(frozen=True)
class IndexKeyPlan:
    """One source bank's deduplicated worker-LI and owner-KL prefix union.

    Prefix entries are (global document start, required global end, compact start).
    Owner range records the original Q owner's contiguous KL interval and its
    compact start. The gradient route excludes selection-only rows because
    worker TopK is evaluated without gradients. The attention adapter owns
    TopK coordinates: CSA2 uses bank IDs, while DSA uses document-local IDs.

    Attributes:
        dispatch: Forward union route for worker selection and original-owner KL.
        prefixes: (global start, global end, compact start) for each needed document
            prefix; all coordinates count compressed Index K rows, with exclusive ends.
        owner_range: (global start, global end, compact start) of the original Q
            owner's KL view, spanning its relevant documents in bank order.
        global_length: Valid Index K rows across all owners, excluding AG padding.
        signature: Document lengths, CP size/rank, ratio and balancing options used
            to reject incompatible consumers of a shared source bank.
        gradient: Original-owner KL reverse route and its offset within the compact
            bank; balanced selection-only rows do not allocate reverse payloads.
    """

    dispatch: SequenceDispatchRoute
    prefixes: tuple[tuple[int, int, int], ...]
    owner_range: tuple[int, int, int]
    global_length: int
    signature: tuple
    gradient: SequenceDispatchGradient

    @lru_cache(maxsize=128)
    def map_segments(self, segments: tuple) -> tuple:
        """Translate document prefixes while retaining each query's causal residual.

        Args:
            segments: Query ranges and corresponding document key prefixes.
        """
        lookup = {start: (end, offset) for start, end, offset in self.prefixes}
        mapped = []
        for start, end, key_start, key_end, residual in segments:
            if key_end == key_start:
                offset = lookup.get(key_start, (0, 0))[1]
            else:
                if key_start not in lookup or key_end > lookup[key_start][0]:
                    raise ValueError("Index K dispatch plan does not cover this consumer's document prefix")
                offset = lookup[key_start][1]
            mapped.append((start, end, offset, offset + key_end - key_start, residual))
        return tuple(mapped)

    @lru_cache(maxsize=32)
    @torch.inference_mode(False)
    def global_positions(self, device: torch.device) -> torch.Tensor:
        """Retain reference TopK's original logical slots, including score ties.

        Args:
            device: Device on which immutable metadata will be consumed.
        """
        if len(self.prefixes) == 1:
            start, end, _ = self.prefixes[0]
            return torch.arange(start, end, device=device, dtype=torch.long)
        ranges = tuple((start, end - start) for start, end, _ in self.prefixes)
        return expand_row_indices(ranges).to(device=device)

    def owner_view(self, key: torch.Tensor) -> torch.Tensor:
        """Expose the owner's KL prefix as a differentiable view of the compact bank.

        Args:
            key: Compact differentiable Index K bank received by this Q owner.
        """
        start, end, offset = self.owner_range
        return key.narrow(1, offset, end - start)


def _validate_key_layout(lengths: tuple[int, ...], size: int, ratio: int) -> None:
    """Validate raw ownership independently of document compression and task allocation."""
    if (size < 1 or ratio < 1 or not lengths or min(lengths) < 1 or sum(lengths) % size):
        raise ValueError("Index K dispatch requires positive documents and equal contiguous raw CP shards")


def _zigzag_key_count(document: tuple, rank: int, local: int, size: int, ratio: int, capacity: int) -> int:
    """Union one worker's final visible key with its original owner's KL prefix."""
    start, end, _, chunk, remainder, pooled = document
    owner_end = min(end, (rank + 1) * local)
    owner = (owner_end - start) // ratio if max(start, rank * local) < owner_end else 0
    if chunk:
        worker = (remainder + (2 * size - rank) * chunk) // ratio
    else:
        worker_end = min(pooled + remainder, (rank + 1) * capacity)
        worker = (worker_end - pooled) // ratio if max(pooled, rank * capacity) < worker_end else 0
    return max(owner, worker)


def _zigzag_send_ranges(documents: tuple, owners: tuple, rank: int, local: int,
                         ratio: int, capacity: int) -> tuple:
    """Inspect only documents intersecting this source's physical compressed shard."""
    source_start, source_end = owners[rank:rank + 2]
    sends = []
    for peer in range(len(owners) - 1):
        ranges = []
        if peer != rank:
            for document in documents:
                key_start = document[2]
                count = _zigzag_key_count(document, peer, local, len(owners) - 1, ratio, capacity)
                first, last = max(key_start, source_start), min(key_start + count, source_end)
                if first < last or key_start < source_start == source_end < key_start + count:
                    # Preserve the generic route's zero-length intersection for empty owners.
                    ranges.append((first - source_start, last - first))
        sends.append(tuple(ranges))
    return tuple(sends)


def _zigzag_key_route(lengths: tuple, boundaries: tuple, keys: tuple, owners: tuple,
                       rank: int, ratio: int, owner_route: SequenceDispatchRoute) -> tuple:
    """Construct an exact zigzag route without materializing every rank's prefixes."""
    size, local = len(owners) - 1, boundaries[-1] // (len(owners) - 1)
    capacity = sum(length % (2 * size) for length in lengths) // size
    documents, pooled = [], 0
    for start, end, key_start, length in zip(boundaries, boundaries[1:], keys, lengths):
        chunk, remainder = divmod(length, 2 * size)
        documents.append((start, end, key_start, chunk, remainder, pooled))
        pooled += remainder
    requested = []
    for document in documents:
        count = _zigzag_key_count(document, rank, local, size, ratio, capacity)
        if count:
            requested.append((document[2], document[2] + count))
    requested = tuple(requested)
    source_start, source_end = owners[rank:rank + 2]
    first, last = bisect_right(keys, source_start) - 1, bisect_left(keys, source_end)
    source_documents = tuple(documents[first:last])
    sends = _zigzag_send_ranges(source_documents, owners, rank, local, ratio, capacity)
    # A complete zigzag pair gives every worker a nonempty prefix (r1/r2).
    # Without any pair, the remainder pool equals the original contiguous Q shards.
    needs_exchange = owner_route.needs_exchange or (size > 1 and any(item[3] for item in documents))
    return sends, requested, needs_exchange


def _requested_prefixes(boundaries: tuple, keys: tuple, owner_route: SequenceDispatchRoute,
                        tasks: tuple, rank: int, ratio: int) -> tuple:
    """Keep the longest prefix per document for local KL and worker selection."""
    local = boundaries[-1] // len(owner_route.input_splits)
    first = bisect_right(boundaries, rank * local) - 1
    last = bisect_left(boundaries, (rank + 1) * local)
    ends = {doc: min(keys[doc + 1], owner_route.global_end) for doc in range(first, last)}
    for task in tasks:
        doc = task.document
        ends[doc] = max(ends.get(doc, 0), keys[doc] + task.end // ratio)
    return tuple((keys[doc], end) for doc, end in sorted(ends.items()) if keys[doc] < end)


def _task_send_ranges(assignments: tuple, boundaries: tuple, keys: tuple,
                      owners: tuple, rank: int, ratio: int) -> tuple:
    """Intersect peer demands with the source shard without building their entire banks."""
    start, end = owners[rank:rank + 2]
    first, last = bisect_right(keys, start) - 1, bisect_left(keys, end)
    size = len(assignments)
    if first >= last:
        return ((),) * size
    local = boundaries[-1] // size
    document = attrgetter("document")
    sends = []
    for peer, tasks in enumerate(assignments):
        if peer == rank:
            sends.append(())
            continue
        lo = bisect_left(tasks, first, key=document)
        hi = bisect_left(tasks, last, lo=lo, key=document)
        # Sorted tasks visit each document in increasing Q order. Its last task
        # therefore supplies the largest visible prefix.
        stops = {t.document: keys[t.document] + t.end // ratio for t in tasks[lo:hi]}
        # A later owner's KL prefix can intersect only the last document in
        # this shard. It may extend the LI prefix even when the peer owns no tasks here.
        if peer > rank and peer * local < boundaries[last]:
            stops[last - 1] = max(stops.get(last - 1, 0), owners[peer + 1])
        sends.append(tuple((max(keys[doc], start) - start, min(stop, end) - max(keys[doc], start))
                           for doc, stop in stops.items() if stop > max(keys[doc], start)))
    return tuple(sends)


def _has_remote_keys(assignments: tuple, keys: tuple, owners: tuple, ratio: int) -> bool:
    """Check all destinations when KL itself is local, even for a rank with no sends."""
    for peer, tasks in enumerate(assignments):
        for task in tasks:
            count = task.end // ratio
            start = keys[task.document]
            if count and (start < owners[peer] or start + count > owners[peer + 1]):
                return True
    return False


@lru_cache(maxsize=128)
def index_key_plan(lengths: tuple[int, ...], size: int, rank: int, ratio: int,
                   mode: str = "none", block_size: int | None = None,
                   zigzag_min_length: int | None = None) -> IndexKeyPlan:
    """Plan one compact Index K bank shared by Full and Reindex layers.

    Args:
        lengths: Natural global packed document lengths, without token padding.
        size: Sequence-ordered CP group size.
        rank: Local CP rank.
        ratio: Source bank and selection compression ratio.
        mode: none/zigzag/greedy/hybrid query allocation, identical on all consumers.
        block_size: Greedy-pool query block option for greedy/hybrid.
        zigzag_min_length: Hybrid-only minimum original document length.

    Returns:
        A cached metadata plan. It contains no current-step bank values or TopK results.
    """
    _validate_key_layout(lengths, size, ratio)
    block_size = resolve_indexer_balance_block_size(mode, block_size)
    validate_indexer_hybrid_threshold(mode, zigzag_min_length)
    local = sum(lengths) // size
    boundaries = (0, *accumulate(lengths))
    owners = compressed_owner_offsets(boundaries, ratio, local)
    keys = compressed_document_offsets(boundaries, ratio)
    gradient_route = replace(document_prefix_route(boundaries, local, size, rank, ratio), accumulate_fp32=True)
    if mode == "zigzag":
        sends, requested, exchange = _zigzag_key_route(lengths, boundaries, keys, owners, rank, ratio, gradient_route)
    else:
        assignments, paired = indexer_route_tasks(lengths, size, rank, ratio, mode, block_size, zigzag_min_length)
        requested = _requested_prefixes(boundaries, keys, gradient_route, assignments[rank], rank, ratio)
        sends = _task_send_ranges(assignments, boundaries, keys, owners, rank, ratio)
        exchange = paired or gradient_route.needs_exchange or _has_remote_keys(assignments, keys, owners, ratio)
    dispatch = multi_interval_route(owners, rank, requested, sends, exchange, accumulate_fp32=True)
    offsets = (0, *accumulate(end - start for start, end in requested))
    prefixes = tuple((start, end, offset) for (start, end), offset in zip(requested, offsets))
    owner_start, owner_end = gradient_route.global_start, gradient_route.global_end
    owner_offset = (next(offset for start, _, offset in prefixes if start == owner_start)
                    if owner_start < owner_end else 0)
    signature = (lengths, size, rank, ratio, mode, block_size, zigzag_min_length)
    # Worker selection has no backward. Only the original Q owner's KL prefix contributes dK.
    gradient = SequenceDispatchGradient(gradient_route, owner_offset)
    return IndexKeyPlan(dispatch, prefixes, (owner_start, owner_end, owner_offset), keys[-1], signature, gradient)
