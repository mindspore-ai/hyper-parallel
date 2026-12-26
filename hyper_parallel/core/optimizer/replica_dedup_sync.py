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
"""Synchronize replica weights on the caller stream or overlap transfers with later updates."""

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Iterator, Optional, Union

import torch
import torch.distributed as dist

from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.core.optimizer.replica_dedup_planner import ReplicaDomain, Segment, Window, check_agreement

_BatchKey = Union[str, tuple[str, int]]


@dataclass(eq=False)
class _Transfer:
    domain: ReplicaDomain
    segments: list[list[Segment]]
    width: int
    source: Optional[int] = None

    def parts(self) -> Iterator[Segment]:
        """Iterate effective model intervals, excluding collective padding."""
        return (part for parts in self.segments for part in parts)


class ReplicaSync:
    """Use one transfer plan for synchronous writeback, staged updates and DCP restore."""

    def __init__(self, windows: dict[_BatchKey, list[Window]], device: Optional[torch.device] = None) -> None:
        """Create an optional communication stream after fixing the collective order."""
        self.batches = {key: self._transfers(group) for key, group in windows.items()}
        self.device = device
        self.stream = None
        self.scratch = None
        if device is not None:
            self._verify_order()
            self.backend = torch.get_device_module(device)
            self.stream = self.backend.Stream(device=device)

    @property
    def overlap(self) -> bool:
        """Whether independent updates can submit work on a dedicated stream."""
        return self.stream is not None

    @staticmethod
    def _copy_segments(segments: list[Segment], buffer: torch.Tensor, pack: bool) -> None:
        """Pack model intervals into a flat buffer or unpack them into the model."""
        for part in segments:
            model = part.shard.local.view(-1).narrow(0, part.start, part.length)
            data = buffer.narrow(0, part.offset, part.length)
            if pack:
                data.copy_(model)
            else:
                model.copy_(data)

    @staticmethod
    def _broadcast_chunks(parts: list[Segment], width: int) -> Iterator[list[Segment]]:
        """Split large broadcasts without changing the matrix update boundary."""
        batch = []
        used = 0
        for part in parts:
            consumed = 0
            while consumed < part.length:
                length = min(part.length - consumed, width - used)
                batch.append(Segment(part.shard, part.start + consumed, length, used))
                used += length
                consumed += length
                if used == width:
                    yield batch
                    batch, used = [], 0
        if batch:
            yield batch

    @classmethod
    def _transfers(cls, windows: list[Window]) -> list[_Transfer]:
        """Keep the optimizer's window order and split Whole broadcasts by source."""
        transfers = []
        for window in windows:
            domain = window.domain
            if not window.whole:
                transfers.append(_Transfer(domain, window.segments, window.width))
                continue
            for owner, parts in enumerate(window.segments):
                for chunk in cls._broadcast_chunks(parts, window.width):
                    segments = [[] for _ in domain.ranks]
                    segments[owner] = chunk
                    transfers.append(_Transfer(domain, segments, sum(s.length for s in chunk), owner))
        return transfers

    def _verify_order(self) -> None:
        """Check that peers will submit the same sequence of replica transfers."""
        signatures = defaultdict(list)
        for name, transfers in self.batches.items():
            for op in transfers:
                if op.domain.group is None:
                    continue
                layout = [[(s.shard.name, s.start, s.length, s.offset) for s in parts] for parts in op.segments]
                signatures[op.domain.group].append((name, op.source, op.width, layout))
        for group, signature in signatures.items():
            check_agreement(group, signature, "replica transfer")

    @staticmethod
    def _write_back(parts: list[Segment], target: Optional[torch.Tensor] = None) -> None:
        """Copy owned updates to model storage or the gather input buffer."""
        for part in parts:
            shard = part.shard
            if target is None and shard.param.dtype == shard.model.dtype:
                continue
            data = to_local_if_dtensor(shard.param).view(-1)
            source = data.narrow(0, part.start - shard.start, part.length)
            if target is None:
                shard.local.view(-1).narrow(0, part.start, part.length).copy_(source)
            else:
                # Convert owned masters directly into the send buffer. Unpack restores all model intervals.
                target.narrow(0, part.offset, part.length).copy_(source)

    def _buffer(self, op: _Transfer, count: int, async_op: bool) -> torch.Tensor:
        """Reuse scratch storage on the communication stream and isolate synchronous transfers."""
        sample = next(op.parts()).shard.local
        if not async_op:
            # A restore may run on a different stream from the training scratch buffer.
            return sample.new_empty(count)
        size = count * sample.element_size()
        if self.scratch is None or self.scratch.numel() < size:
            self.scratch = sample.new_empty(size, dtype=torch.uint8)
        return self.scratch[:size].view(sample.dtype)

    def _broadcast(self, op: _Transfer, async_op: bool) -> None:
        """Broadcast one owner's updates, packing only when multiple segments share a transfer."""
        domain = op.domain
        parts = op.segments[op.source]
        if len(parts) == 1:
            part = parts[0]
            data = part.shard.local.view(-1).narrow(0, part.start, part.length)
        else:
            data = self._buffer(op, op.width, async_op)
            if domain.rank == op.source:
                self._copy_segments(parts, data, True)
        work = dist.broadcast(data, src=domain.ranks[op.source], group=domain.group, async_op=async_op)
        if async_op:
            work.wait()
        if len(parts) > 1 and domain.rank != op.source:
            self._copy_segments(parts, data, False)

    def _all_gather(self, op: _Transfer, async_op: bool) -> None:
        """Gather padded intervals and unpack the valid segments in logical replica order."""
        domain = op.domain
        buffer = self._buffer(op, op.width * (len(domain.ranks) + 1), async_op)
        source = buffer[:op.width].zero_()
        self._write_back(op.segments[domain.rank], source)
        output = buffer[op.width:]
        work = dist.all_gather_into_tensor(output, source, group=domain.group, async_op=async_op)
        if async_op:
            work.wait()
        for actual, parts in zip(domain.gather_order, op.segments):
            self._copy_segments(parts, output.narrow(0, actual * op.width, op.width), False)

    def _communicate(self, op: _Transfer, async_op: bool) -> None:
        """Apply local updates and submit the required replica transfer on the current stream."""
        if op.source is not None or op.domain.group is None:
            self._write_back(op.segments[op.domain.rank])
        if op.domain.group is None:
            return
        transfer = self._broadcast if op.source is not None else self._all_gather
        if async_op:
            transfer(op, True)
        else:
            label = "broadcast" if op.source is not None else "all_gather"
            with torch.profiler.record_function(f"optimizer.replica.{label}"):
                transfer(op, False)

    def submit(self, name: _BatchKey, *, synchronous: bool = False) -> None:
        """Submit one batch, forcing caller-stream execution for checkpoint restore."""
        async_op = self.overlap and not synchronous
        if async_op:
            self.stream.wait_stream(self.backend.current_stream(self.device))
        with self.backend.stream(self.stream) if async_op else nullcontext():
            for op in self.batches[name]:
                self._communicate(op, async_op)

    def finish(self) -> None:
        """Make staged writes visible to the caller before step returns."""
        if self.stream is not None:
            self.backend.current_stream(self.device).wait_stream(self.stream)
