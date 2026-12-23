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

import torch.distributed as dist


def online_state(state: Mapping[str, Any]) -> Mapping[str, Any]:
    """Unwrap the repeating loader's source-pass bookkeeping.

    Args:
        state: Finite or repeating Online loader checkpoint.
    """
    return state.get("dataloader", state)


def _row_streams(source: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Read logical cursors in packed rows, including earlier micro-batch cursors."""
    for entry in source["streams"]:
        if "rows_read" in entry:
            yield entry
        else:
            width = online_state(entry["state"])["batch_size"]
            yield {"rank": entry["rank"], "rows_read": entry["position"] * width, "state": entry["state"]}


def _checkpoint_streams(state: Mapping[str, Any]) -> tuple[int, Iterable[dict[str, Any]]]:
    """Expose original packing streams from a native or previously repartitioned snapshot."""
    source = online_state(state)
    if "elastic_online" in source:
        elastic = source["elastic_online"]
        return elastic["size"], _row_streams(elastic)
    return source["dp_world_size"], ({
        "rank": source["dp_rank"], "rows_read": source["batches_yielded"] * source["batch_size"], "state": state,
    },)


def _next_row(elastic: Mapping[str, Any], batch_size: int) -> int:
    """Read an absolute physical cursor, converting snapshots written in micro-batch slots."""
    if "next_row" in elastic:
        return elastic["next_row"]
    return elastic["next_slot"] * batch_size


def _physical_cursor(source: Mapping[str, Any]) -> int | None:
    """Return the global start of this reader round, before adding its DP rank offset."""
    batch_size = source["batch_size"]
    elastic = source.get("elastic_online")
    if elastic is None:
        return source["batches_yielded"] * batch_size * source["dp_world_size"]
    if "next_row" in elastic or "next_slot" in elastic:
        return _next_row(elastic, batch_size) - source["dp_rank"] * batch_size
    # The earliest elastic format saved only logical stream positions.
    return None


def _merge_readers(states: Iterable[Mapping[str, Any]]) -> tuple[dict[int, Any], int, int]:
    """Collect the furthest copy of each original stream and verify the saved step boundary."""
    latest = {}
    layouts = set()
    reader_cursors = {}
    for state in states:
        source = online_state(state)
        if "batch_size" not in source or source.get("global_batch_size") is None:
            raise ValueError("Elastic Online resume requires saved per-reader batch sizes")
        size, entries = _checkpoint_streams(state)
        elastic = source.get("elastic_online", {})
        saved_batch = source["batch_size"]
        layouts.add((size, source["dp_world_size"], saved_batch, source["global_batch_size"],
                     elastic.get("step_offset", 0)))
        rank = source["dp_rank"]
        cursor = _physical_cursor(source)
        if cursor is not None:
            reader_cursors[rank] = max(cursor, reader_cursors.get(rank, cursor))
        for entry in entries:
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
    cycles, tail = divmod(consumed, width * size)
    for rank, entry in latest.items():
        expected = cycles * width + min(width, max(0, tail - rank * width))
        if entry["rows_read"] != expected:
            raise ValueError("Online checkpoint reader positions do not form a contiguous packed-row prefix")
    if reader_cursors and (len(reader_cursors) != saved_dp or set(reader_cursors.values()) != {consumed}):
        raise ValueError("Online checkpoint readers disagree on the committed global row cursor")
    if (consumed - step_offset) % saved_global_batch:
        raise ValueError("Elastic Online resume requires a complete global optimizer-step boundary")

    return latest, width, consumed


def reshard_online_state(states: Iterable[Mapping[str, Any]], *, dp_rank: int, dp_size: int,
                         batch_size: int, global_batch_size: int) -> dict[str, Any]:
    """Repartition the committed global packed-row prefix at a saved optimizer boundary.

    Args:
        states: Online snapshots from the saved reader ranks.
        dp_rank: Current data-parallel coordinate.
        dp_size: Current data-parallel size.
        batch_size: Packed rows per target micro-batch.
        global_batch_size: Packed rows per target optimizer step.
    """
    latest, width, consumed = _merge_readers(states)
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
        self.position = entry["rows_read"]
        self.saved = entry["state"]
        self.source = None
        self.factory = factory
        self.split_groups = split_groups
        self.rows: Iterator[Any] | None = None

    def _open(self) -> Iterator[Any]:
        """Materialize a source only when this physical rank first visits it."""
        self.source = self.factory(self.saved)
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
        state = copy.deepcopy(self.saved) if self.source is None else self.source.state_dict()
        return {"rank": self.rank, "rows_read": self.position, "state": state}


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
        entries = list(_row_streams(state))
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
        self.next_row += self.stride
        return batch

    def state_dict(self) -> dict[str, Any]:
        """Save each reader at its original packing boundary plus its exact row position."""
        return {"size": self.size, "next_row": self.next_row, "step_offset": self.step_offset,
                "streams": [reader.state_dict() for reader in self.readers.values()]}


class SharedOnlineStreams:
    """Read each original packing stream once in a synchronous CPU data-parallel group."""

    def __init__(self, states: Iterable[Mapping[str, Any]], *, dp_rank: int, dp_size: int, batch_size: int,
                 factory: Callable[[Mapping[str, Any]], Any], encode: Callable[[list], Any]) -> None:
        """Assign stable ownership independently of the destination of the next batch."""
        if (not dist.is_initialized() or dist.get_backend() != "gloo"
                or dist.get_world_size() != dp_size or dist.get_rank() != dp_rank):
            raise ValueError("Shared readers require the default CPU group to match the DP layout")
        entries, width, consumed = _merge_readers(states)
        if width != batch_size or consumed % width:
            raise ValueError("Shared readers require complete fixed-width packing groups")
        self.rank = dp_rank
        self.dp_size = dp_size
        self.width = width
        self.consumed = consumed
        self.size = len(entries)
        self.encode = encode
        self.readers = {rank: _LogicalReader(entry, factory, False) for rank, entry in entries.items()
                        if rank % dp_size == dp_rank}

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        """Propagate source failures to all ranks in the same exchange as the packed batches."""
        outgoing = {}
        failure = None
        try:
            for destination in range(self.dp_size):
                group, lane = divmod(self.consumed // self.width + destination, self.size)
                if lane in self.readers:
                    rows = self.readers[lane].take(group * self.width, self.width)
                    if len(rows) != self.width:
                        raise RuntimeError("Unexpected end of repeating stream")
                    outgoing[destination] = self.encode(rows)
        except Exception as error:  # All participants must enter the collective even on read errors.
            failure = f"Reader {self.rank} failed: {error}"
            outgoing.clear()
        received = [None] * self.dp_size
        dist.all_gather_object(received, (failure, outgoing))
        for error, _ in received:
            if error is not None:
                raise RuntimeError(error)
        lane = (self.consumed // self.width + self.rank) % self.size
        batch = received[lane % self.dp_size][1][self.rank]
        self.consumed += self.dp_size * self.width
        return batch

    def state_dict(self) -> dict[str, Any]:
        """Save only owned lanes, including empty owner sets on expansion."""
        return {"shared": True, "size": self.size, "next_row": self.consumed + self.rank * self.width,
                "step_offset": 0, "streams": [reader.state_dict() for reader in self.readers.values()]}
