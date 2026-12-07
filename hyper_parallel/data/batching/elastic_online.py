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
from collections.abc import Callable, Iterator, Mapping, Sequence
from math import gcd
from typing import Any


def online_state(state: Mapping[str, Any]) -> Mapping[str, Any]:
    """Unwrap the repeating loader's source-pass bookkeeping.

    Args:
        state: Finite or repeating Online loader checkpoint.
    """
    return state.get("dataloader", state)


def _merge_streams(states: Sequence[Mapping[str, Any]], batch_size: int,
                   global_batch_size: int) -> tuple[int, dict[int, Any]]:
    """Choose the furthest delivered copy of every logical stream."""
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
    return size, latest


class ElasticOnlineStreams:
    """Schedule the original packed micro-batches on a new data-parallel mesh.

    Logical streams retain their sampler, packing buffer and source pass. Expansion
    may replay earlier micro-batches locally to reach this rank's assigned slot;
    these replays never reach the model. Checkpoint consolidation selects the most
    advanced copy of each stream at the completed optimizer-step boundary.
    """

    def __init__(self, states: Sequence[Mapping[str, Any]], *, dp_rank: int,
                 dp_size: int, batch_size: int, global_batch_size: int,
                 factory: Callable[[int, int, Mapping[str, Any]], Any]) -> None:
        """Restore logical readers while retaining the original global batch contract."""
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.factory = factory
        self.streams: dict[int, Any] = {}
        self.iterators: dict[int, Iterator[Any]] = {}
        self.positions: dict[int, int] = {}
        self.next_slot = dp_rank
        self.saved: dict[int, Mapping[str, Any]] = {}
        self.size, latest = _merge_streams(states, batch_size, global_batch_size)
        if set(latest) != set(range(self.size)):
            raise ValueError("Online checkpoint is missing logical data-parallel streams")
        if len({entry["position"] for entry in latest.values()}) != 1:
            raise ValueError("Elastic Online resume requires a complete global optimizer-step boundary")
        self.offset = next(iter(latest.values()))["position"]
        # A rank visits precisely this congruence class, even for non-divisor DP changes.
        stride = gcd(self.size, self.dp_size)
        self.saved = {rank: entry["state"] for rank, entry in latest.items()
                      if rank % stride == self.dp_rank % stride}

    def __iter__(self) -> Iterator[Any]:
        """Keep the committed stream schedule across training epochs."""
        return self

    def __next__(self) -> Any:
        """Return the next original packed micro-batch assigned to this physical rank."""
        rank = self.next_slot % self.size
        ordinal = self.next_slot // self.size
        if rank not in self.streams:
            stream = self.factory(rank, self.size, self.saved[rank])
            self.streams[rank] = stream
            self.iterators[rank] = iter(stream)
            self.positions[rank] = 0
        while self.positions[rank] <= ordinal:
            batch = next(self.iterators[rank])
            self.positions[rank] += 1
        self.next_slot += self.dp_size
        return batch

    def state_dict(self) -> dict[str, Any]:
        """Capture each locally owned logical stream, including untouched streams."""
        return {"size": self.size, "streams": [
            {"rank": rank, "position": self.offset + self.positions.get(rank, 0),
             "state": self.streams[rank].state_dict() if rank in self.streams else copy.deepcopy(state)}
            for rank, state in sorted(self.saved.items())
        ]}
