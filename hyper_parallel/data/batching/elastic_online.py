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
from math import gcd
from typing import Any


def online_state(state: Mapping[str, Any]) -> Mapping[str, Any]:
    """Unwrap the repeating loader's source-pass bookkeeping.

    Args:
        state: Finite or repeating Online loader checkpoint.
    """
    return state.get("dataloader", state)


def reshard_online_state(states: Iterable[Mapping[str, Any]], *, dp_rank: int, dp_size: int,
                         batch_size: int, global_batch_size: int) -> dict[str, Any]:
    """Select this rank's logical readers at the saved global step boundary.

    Args:
        states: Online snapshots from the saved reader ranks.
        dp_rank: Current data-parallel coordinate.
        dp_size: Current data-parallel size.
        batch_size: Packed rows per micro-batch.
        global_batch_size: Packed rows per optimizer step.
    """
    size = 0
    latest = {}
    for state in states:
        source = online_state(state)
        elastic = source.get("elastic_online")
        source_size = elastic["size"] if elastic else source["dp_world_size"]
        if size and size != source_size:
            raise ValueError("Online checkpoint contains inconsistent logical stream counts")
        size = source_size
        if source.get("batch_size") != batch_size or source.get("global_batch_size") != global_batch_size:
            raise ValueError("Elastic Online resume requires unchanged micro and global batch sizes")
        entries = elastic["streams"] if elastic else [
            {"rank": source["dp_rank"], "position": source.get("batches_yielded", 0), "state": state}
        ]
        for entry in entries:
            rank = entry["rank"]
            if rank not in latest or entry["position"] > latest[rank]["position"]:
                latest[rank] = entry
    if not size or set(latest) != set(range(size)):
        raise ValueError("Online checkpoint is missing logical data-parallel streams")
    positions = {entry["position"] for entry in latest.values()}
    if len(positions) != 1:
        raise ValueError("Elastic Online resume requires a complete global optimizer-step boundary")
    stride = gcd(size, dp_size)
    return {
        "size": size,
        "next_slot": positions.pop() * size + dp_rank,
        "streams": [entry for rank, entry in latest.items() if rank % stride == dp_rank % stride],
    }


class ElasticOnlineStreams:
    """Schedule the original logical streams on the current data-parallel rank."""

    def __init__(self, state: Mapping[str, Any], *, dp_size: int,
                 factory: Callable[[int, int, Mapping[str, Any]], Any]) -> None:
        """Resume this rank's absolute slot and its independent reader positions."""
        self.size = state["size"]
        self.next_slot = state["next_slot"]
        self.dp_size = dp_size
        self.factory = factory
        self.saved = {entry["rank"]: entry["state"] for entry in state["streams"]}
        self.positions = {entry["rank"]: entry["position"] for entry in state["streams"]}
        self.streams: dict[int, Any] = {}
        self.iterators: dict[int, Iterator[Any]] = {}

    def __iter__(self) -> Iterator[Any]:
        """Keep the committed stream schedule across training epochs."""
        return self

    def __next__(self) -> Any:
        """Advance source selection to the assigned slot and encode only its rows."""
        ordinal, rank = divmod(self.next_slot, self.size)
        if rank not in self.streams:
            stream = self.factory(rank, self.size, self.saved[rank])
            self.streams[rank] = stream
            self.iterators[rank] = stream.iter_selected_batches()
            del self.saved[rank]
        iterator = self.iterators[rank]
        while self.positions[rank] < ordinal:
            next(iterator)
            self.positions[rank] += 1
        batch = self.streams[rank].encode_selected_batch(next(iterator))
        self.positions[rank] += 1
        self.next_slot += self.dp_size
        return batch

    def state_dict(self) -> dict[str, Any]:
        """Save absolute positions for both local rollback and later repartitioning."""
        return {"size": self.size, "next_slot": self.next_slot, "streams": [
            {"rank": rank, "position": position,
             "state": self.streams[rank].state_dict() if rank in self.streams else copy.deepcopy(self.saved[rank])}
            for rank, position in self.positions.items()
        ]}
