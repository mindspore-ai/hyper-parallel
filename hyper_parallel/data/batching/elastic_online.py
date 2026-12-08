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
"""Replay checkpointed logical Online streams independently of physical DP ranks."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Iterator, Mapping
from itertools import chain, islice
from math import gcd
from typing import Any


def online_state(state: Mapping[str, Any]) -> Mapping[str, Any]:
    """Unwrap the repeating loader's source-pass bookkeeping.

    Args:
        state: Finite or repeating Online loader checkpoint.
    """
    return state.get("dataloader", state)


def _row_streams(source: Mapping[str, Any], drop_last: bool) -> Iterator[dict[str, Any]]:
    """Read logical cursors in packed rows, including earlier micro-batch cursors."""
    for entry in source["streams"]:
        if "rows_read" in entry:
            yield entry
        else:
            width = online_state(entry["state"])["batch_size"]
            if saved_packed_rows(entry["state"], drop_last, width) is None:
                yield entry
            else:
                yield {"rank": entry["rank"], "rows_read": entry["position"] * width, "state": entry["state"]}


def finite_source_draining(source: Mapping[str, Any]) -> bool:
    """Read EOF from the packing checkpoint or its saved source iterator.

    Args:
        source: Native packing state after unwrapping a finite source pass.
    """
    return bool(source.get("draining") or source["source_dataloader"].get("_iterator_finished"))


def saved_packed_rows(state: Mapping[str, Any], drop_last: bool, width: int) -> int | None:
    """Return the delivered row count, or None for an unmeasured legacy finite tail.

    Args:
        state: Native finite or repeating Online checkpoint with a delivered group count.
        drop_last: Whether the loader discarded incomplete groups.
        width: Packed rows per full group in this checkpoint.
    """
    source = online_state(state)
    if "rows_yielded" in source:
        return source["rows_yielded"]
    batches = source["batches_yielded"]
    if (not drop_last and width > 1 and batches and "dataloader" not in state and not source["buffer"]
            and finite_source_draining(source)):
        return None
    return batches * width


def _next_row(elastic: Mapping[str, Any], batch_size: int) -> int:
    """Read an absolute physical cursor, converting snapshots written in micro-batch slots."""
    if "next_row" in elastic:
        return elastic["next_row"]
    return elastic["next_slot"] * batch_size


def _checkpoint_streams(state: Mapping[str, Any], drop_last: bool) -> tuple[int, int | None, Iterable[dict]]:
    """Read original stream positions and the physical round that produced them."""
    source = online_state(state)
    width, rank = source["batch_size"], source["dp_rank"]
    elastic = source.get("elastic_online")
    if elastic is None:
        size = source["dp_world_size"]
        rows = saved_packed_rows(state, drop_last, width)
        if rows is None:
            return size, None, ({"rank": rank, "position": source["batches_yielded"], "state": state},)
        return size, rows * size, ({"rank": rank, "rows_read": rows, "state": state},)
    cursor = None
    if "next_row" in elastic or "next_slot" in elastic:
        cursor = _next_row(elastic, width) - rank * width
    return elastic["size"], cursor, _row_streams(elastic, drop_last)


def _merge_readers(states: Iterable[Mapping[str, Any]], drop_last: bool) -> tuple[dict[int, Any], int, int]:
    """Collect the furthest copy of each original stream and verify the saved step boundary."""
    latest = {}
    layouts = set()
    reader_cursors = {}
    for state in states:
        source = online_state(state)
        if "batch_size" not in source or source.get("global_batch_size") is None:
            raise ValueError("Elastic Online resume requires saved per-reader batch sizes")
        size, cursor, entries = _checkpoint_streams(state, drop_last)
        elastic = source.get("elastic_online", {})
        saved_batch = source["batch_size"]
        layouts.add((size, source["dp_world_size"], saved_batch, source["global_batch_size"],
                     elastic.get("step_offset", 0)))
        rank = source["dp_rank"]
        if cursor is not None:
            reader_cursors[rank] = max(cursor, reader_cursors.get(rank, cursor))
        for entry in entries:
            if "rows_read" not in entry:
                raise ValueError(
                    "Cannot repartition an older finite Online checkpoint without its last packed batch size"
                )
            rank = entry["rank"]
            if rank not in latest or entry["rows_read"] > latest[rank]["rows_read"]:
                latest[rank] = entry
    if len(layouts) != 1:
        raise ValueError("Online checkpoint requires one consistent saved reader layout")
    size, saved_dp, _, saved_global_batch, step_offset = layouts.pop()
    if set(latest) != set(range(size)):
        raise ValueError("Online checkpoint is missing logical data-parallel streams")
    widths = {online_state(entry["state"])["batch_size"] for entry in latest.values()}
    if len(widths) != 1:
        raise ValueError("Online checkpoint contains inconsistent logical packing widths")
    width = widths.pop()
    consumed = sum(entry["rows_read"] for entry in latest.values())
    if (consumed - step_offset) % saved_global_batch:
        raise ValueError("Elastic Online resume requires a complete global optimizer-step boundary")
    cycles, tail = divmod(consumed, width * size)
    for rank, entry in latest.items():
        expected = cycles * width + min(width, max(0, tail - rank * width))
        if entry["rows_read"] != expected:
            raise ValueError("Online checkpoint reader positions do not form a contiguous packed-row prefix")
    if reader_cursors and (len(reader_cursors) != saved_dp or set(reader_cursors.values()) != {consumed}):
        raise ValueError("Online checkpoint readers disagree on the committed global row cursor")

    return latest, width, consumed


def reshard_online_state(states: Iterable[Mapping[str, Any]], *, dp_rank: int, dp_size: int,
                         batch_size: int, global_batch_size: int, drop_last: bool = False) -> dict[str, Any]:
    """Repartition the committed global packed-row prefix at a saved optimizer boundary.

    Args:
        states: Online snapshots from the saved reader ranks.
        dp_rank: Current data-parallel coordinate.
        dp_size: Current data-parallel size.
        batch_size: Packed rows per target micro-batch.
        global_batch_size: Packed rows per target optimizer step.
        drop_last: The packing policy used for the saved and resumed finite source.
    """
    if any(isinstance(value, bool) or not isinstance(value, int)
           for value in (dp_rank, dp_size, batch_size, global_batch_size)):
        raise ValueError("Online reader rank and batch dimensions must be integers")
    if not 0 <= dp_rank < dp_size:
        raise ValueError("Online reader dp_rank must be in [0, dp_size)")
    if batch_size <= 0 or global_batch_size <= 0 or global_batch_size % (dp_size * batch_size):
        raise ValueError("Online global_batch_size must be positive and divisible by dp_size * batch_size")
    latest, width, consumed = _merge_readers(states, drop_last)
    size = len(latest)
    first = consumed + dp_rank * batch_size
    # A logical lane and this rank both repeat modulo the gcd of their row strides.
    # Keep a lane only if its interval overlaps this rank's interval on that cycle.
    period = gcd(size * width, dp_size * batch_size)
    streams = []
    for rank, entry in latest.items():
        distance = (rank * width - first) % period
        if distance < batch_size or period - distance < width:
            streams.append(entry)
    return {"size": size, "next_row": first, "step_offset": consumed % global_batch_size, "streams": streams}


class _LogicalReader:
    """Checkpointable row cursor on one original sampler and packing buffer."""

    def __init__(self, entry: Mapping[str, Any], factory: Callable[[Mapping[str, Any]], Any],
                 split_groups: bool) -> None:
        self.rank = entry["rank"]
        self.position = entry.get("rows_read", 0)
        self.saved = entry
        self.source = None
        self.factory = factory
        self.split_groups = split_groups
        # An unmeasured legacy tail is exhausted. Preserve its original cursor on local rollback.
        self.rows: Iterator[Any] | None = None if "rows_read" in entry else iter(())

    def _open(self) -> Iterator[Any]:
        """Materialize a source only when this physical rank first visits it."""
        self.source = self.factory(self.saved["state"])
        self.saved = None
        if self.split_groups:
            return self.source.iter_selected_rows(self.position % self.source.batch_size)
        return chain.from_iterable(self.source.iter_selected_batches())

    def take(self, start: int, count: int) -> list[Any]:
        """Advance selection to a local row interval without encoding skipped rows."""
        if self.rows is None:
            self.rows = self._open()
        for _ in islice(self.rows, start - self.position):
            self.position += 1
        selected = list(islice(self.rows, count))
        self.position += len(selected)
        return selected

    def state_dict(self) -> dict[str, Any]:
        """Record an unopened or live source and the row offset into its packing group."""
        if self.source is None:
            return copy.deepcopy(self.saved)
        return {"rank": self.rank, "rows_read": self.position, "state": self.source.state_dict()}


class ElasticOnlineStreams:
    """Deliver consecutive packed rows from the original streams in the target micro-batch shape."""

    def __init__(self, state: Mapping[str, Any], *, dp_size: int, batch_size: int, drop_last: bool,
                 factory: Callable[[Mapping[str, Any]], Any], encode: Callable[[list], Any]) -> None:
        """Resume the physical row cursor independently of each logical source cursor."""
        self.size = state["size"]
        self.next_row = _next_row(state, batch_size)
        self.step_offset = state.get("step_offset", 0)
        self.batch_size = batch_size
        self.stride = dp_size * batch_size
        self.drop_last = drop_last
        self.encode = encode
        entries = list(_row_streams(state, drop_last))
        self.width = online_state(entries[0]["state"])["batch_size"]
        split_groups = bool(self.batch_size % self.width or self.next_row % self.width)
        self.readers = {entry["rank"]: _LogicalReader(entry, factory, split_groups) for entry in entries}

    def __iter__(self) -> Iterator[Any]:
        """Keep the committed stream schedule across training epochs."""
        return self

    def __next__(self) -> Any:
        """Collate once after selecting this micro-batch across original packing groups."""
        rows = []
        first = self.next_row
        stop = first + self.batch_size
        while first < stop:
            slot, offset = divmod(first, self.width)
            group, rank = divmod(slot, self.size)
            count = min(self.width - offset, stop - first)
            rows.extend(self.readers[rank].take(group * self.width + offset, count))
            first += count
        if not rows or (self.drop_last and len(rows) != self.batch_size):
            raise StopIteration
        batch = self.encode(rows)
        # Keep DP ownership of scheduled slots even when a finite source has fewer rows.
        # The logical readers record the actual number delivered for the optimizer boundary.
        self.next_row += self.stride
        return batch

    def state_dict(self) -> dict[str, Any]:
        """Save each reader at its original packing boundary plus its exact row position."""
        return {"size": self.size, "next_row": self.next_row, "step_offset": self.step_offset,
                "streams": [reader.state_dict() for reader in self.readers.values()]}

    def close(self) -> None:
        """Stop the producers of opened logical streams before replacing this iterator."""
        for reader in self.readers.values():
            if reader.source is not None:
                reader.source.close()
