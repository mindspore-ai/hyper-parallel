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
"""Head-sharded KDA and GDN summary exchange with an ordered scan between groups."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import Any, NamedTuple

import torch
import torch.distributed as dist

from hyper_parallel.components.ops._linear_attention.kimi_delta_attention_triton import (
    merge_affine_summaries, scan_all_entries,
)
from ..linear_attention_utils.summary_exchange import GatheredSummaryHeads, SummaryHeads
from .cp_recursive_doubling import (
    KDAStateRecursiveDoubling, RDResetPlan, _compact_transfer, _validate_backward_summary, _validate_summary,
    build_reset_plan,
)


class _Step(NamedTuple):
    """One exclusive-prefix round. A packet reaching the document start only needs S."""

    destination: int | None
    source: int | None
    send_state: bool
    receive_state: bool
    extend: bool


def _entry_groups(plan: RDResetPlan, width: int) -> tuple[int, int]:
    """Return the current group and the group where its first document starts."""
    length = plan.local_length * width
    group = plan.local_rank // width
    first = bisect_right(plan.offsets, group * length) - 1
    return group, plan.offsets[first] // length


def _outer_steps(plan: RDResetPlan, width: int) -> list[_Step]:
    """Plan sends for the group's last document and receives for its first.

    Args:
        plan: Directional rank metadata, already mirrored in backward.
        width: Number of consecutive state ranks per group.
    """
    length = plan.local_length * width
    group, first = _entry_groups(plan, width)
    offsets = plan.offsets
    tail = bisect_left(offsets, (group + 1) * length) - 1
    start, last = offsets[tail] // length, (offsets[tail + 1] - 1) // length
    steps = []
    distance = 1
    while group + distance <= last or group - distance >= first:
        # Each receive extends the exclusive entry. Extend the outgoing suffix
        # only when it will be sent again and no reset separates the intervals.
        steps.append(_Step(
            group + distance if group + distance <= last else None,
            group - distance if group - distance >= first else None,
            group - start < distance,
            group - first < 2 * distance,
            group + 2 * distance <= last and group - distance >= start,
        ))
        distance *= 2
    return steps


def _compose(later: torch.Tensor, earlier: torch.Tensor) -> torch.Tensor:
    """Compose ordered maps [S,M] or evaluate the later map at an earlier state."""
    width = later.shape[-2]
    result = later[..., width:].contiguous() @ earlier
    result[..., :width].add_(later[..., :width])
    return result


def _prefix_maps(maps: torch.Tensor) -> torch.Tensor:
    """Build the first g-1 inclusive prefixes without waiting for the group entry."""
    prefix = maps[:-1]
    distance = 1
    while distance < len(prefix):
        suffix = _compose(prefix[distance:], prefix[:-distance])
        prefix = torch.cat((prefix[:distance], suffix))
        distance *= 2
    return prefix


def _prefix_before_wait(maps: torch.Tensor, handle: Any, prefix: torch.Tensor | None = None) -> torch.Tensor:
    """Build independent prefixes once and drain the current receive even on a local error."""
    try:
        return _prefix_maps(maps) if prefix is None else prefix
    finally:
        if handle is not None:
            handle.wait()


def _group_exit(maps: torch.Tensor) -> torch.Tensor:
    """Reduce adjacent intervals in chronological order, preserving an odd tail."""
    while len(maps) > 1:
        count = len(maps) // 2
        pairs = _compose(maps[1::2], maps[:2 * count:2])
        maps = torch.cat((pairs, maps[-1:])) if len(maps) % 2 else pairs
    return maps


class GroupedStateScan(KDAStateRecursiveDoubling):
    """Distribute summary heads inside a group and scan matching lanes across groups.

    The same directional scan accepts native S/M or G/N. The Triton adapter
    retains just the local through-transition for the reverse G/M^T scan.
    """

    def __init__(self, group: Any, rank: int, ranks: tuple[int, ...], local: Any, outer: Any,
                 *, protocol: str, triton_scan: bool, summary_exchange: str) -> None:
        """Bind the state mesh and its two axes.

        Args:
            group: State process group after optional Ulysses.
            rank: Local index along the sequence.
            ranks: Chronological global ranks of the state mesh.
            local: Process group holding consecutive sequence intervals.
            outer: Strided group owning the same head shard.
            protocol: Exchange group maps by AllGather or recursive doubling.
            summary_exchange: Distribution method for the local summary group.
            triton_scan: Use the shared Triton kernel when the group covers the domain.
        """
        super().__init__(group, rank, ranks)
        self.protocol = protocol
        self.layout_type = GatheredSummaryHeads if summary_exchange == "allgather" else SummaryHeads
        self.triton_scan = triton_scan
        self.local = local
        self.outer = outer
        self.group_size = dist.get_world_size(local)
        self.lane = tuple(dist.get_process_group_ranks(outer))
        if self.lane != ranks[rank % self.group_size::self.group_size]:
            raise ValueError("Outer peers must own the same head shard in sequence order")

    def _gather(self, packet: torch.Tensor):
        """Every nonempty lane participates, even groups with no cross-document dependency."""
        buf = packet.new_empty((len(self.lane), *packet.shape[1:]))
        handle = dist.all_gather_into_tensor(buf, packet, group=self.outer, async_op=True)
        return buf, handle

    def _resolve_gather(self, maps: torch.Tensor, plan: RDResetPlan, reverse: bool) -> torch.Tensor:
        """Collect all exits, but scan only groups crossed by the first document."""
        group, first = _entry_groups(plan, self.group_size)
        tail = (group + 1) * self.group_size - 1
        send = plan.shift_peers(tail)[0] is not None
        packet = _group_exit(maps) if send else torch.zeros_like(maps[:1])
        buf, handle = self._gather(packet)
        prefix = _prefix_before_wait(maps, handle)

        count = group - first
        if not count:
            return self._apply_prefix(prefix, None)
        if count == 1:
            # A single predecessor contributes its state directly, even for reverse scans.
            peer = len(self.lane) - group if reverse else group - 1
            return self._apply_prefix(prefix, buf[peer:peer + 1, ..., :128])
        # Keep the local slot for the exclusive index. Matrices in reverse maps
        # are already M.T or N, so both directions use the forward merge.
        if reverse:
            buf = buf[len(self.lane) - group - 1:len(self.lane) - first].flip(0)
        else:
            buf = buf[first:group + 1]
        if self.triton_scan:
            entry = merge_affine_summaries(buf[..., :128], buf[..., 128:], count, True).unsqueeze(0)
        else:
            entry = buf[:1, ..., :128]
            for i in range(1, count):
                entry = _compose(buf[i:i + 1], entry)
        return self._apply_prefix(prefix, entry)

    @staticmethod
    def _apply_prefix(prefix: torch.Tensor, entry: torch.Tensor | None) -> torch.Tensor:
        """Restore one exclusive state per chronological interval."""
        if entry is None:
            states = prefix[..., :128]
            return torch.cat((torch.zeros_like(states[:1]), states))
        return torch.cat((entry, _compose(prefix, entry)))

    def _resolve_rd(self, maps: torch.Tensor, steps: list[_Step], reverse: bool) -> torch.Tensor:
        """Accumulate the exclusive group entry directly and evaluate all local prefixes."""
        lane = self.lane[::-1] if reverse else self.lane
        packet = _group_exit(maps) if steps and steps[0].destination is not None else None
        entry = None
        prefix = None
        for step in steps:
            received = recv_handle = send_handle = None
            if step.source is not None:
                columns = maps.size(-2) if step.receive_state else maps.size(-1)
                received = maps.new_empty((1, *maps.shape[1:-1], columns))
                recv_handle = dist.irecv(received, src=lane[step.source], group=self.outer)
            if step.destination is not None:
                payload = packet[..., :maps.size(-2)].contiguous() if step.send_state else packet
                send_handle = dist.isend(payload, dst=lane[step.destination], group=self.outer)
            # HCCL can progress on its communication stream while the caller
            # builds these prefixes. Only applying them needs the group entry.
            try:
                prefix = _prefix_before_wait(maps, recv_handle, prefix)
                if received is not None:
                    entry = received if entry is None else _compose(entry, received)
                    if step.extend:
                        packet = _compose(packet, received)
            finally:
                if send_handle is not None:
                    send_handle.wait()
        if prefix is None:
            prefix = _prefix_maps(maps)
        return self._apply_prefix(prefix, entry)

    def _resolve(self, maps: torch.Tensor, plan: RDResetPlan, reverse: bool) -> torch.Tensor:
        """Use physical rank order at both collectives, independently of the scan direction."""
        if not maps.shape[2]:
            # All peers on this outer lane have the same empty head assignment.
            return maps.new_empty((*maps.shape[:-1], 128))
        if len(self.lane) == 1 and self.triton_scan:
            return scan_all_entries(maps, reverse)
        if reverse:
            maps = maps.flip(0)
        if len(self.lane) == 1:
            entries = self._apply_prefix(_prefix_maps(maps), None)
        elif self.protocol == "allgather":
            entries = self._resolve_gather(maps, plan, reverse)
        else:
            entries = self._resolve_rd(maps, _outer_steps(plan, self.group_size), reverse)
        return entries.flip(0) if reverse else entries

    def _outgoing_map(
        self, packed: torch.Tensor | None, state_shape: tuple[int, ...], plan: RDResetPlan, destination: int | None,
    ) -> torch.Tensor:
        """Supply one fixed-size map per local member, cutting the transition at a reset."""
        batch, heads, key, value = state_shape
        shape = (batch, heads, key, 2 * value)
        if destination is None:
            return torch.zeros(shape, device=self.device, dtype=torch.float32)
        if packed is None or packed.shape != shape or packed.device != self.device or packed.dtype != torch.float32:
            raise ValueError("Grouped scan requires an FP32 affine map for every consumed exit")
        if not plan.is_transfer_active(plan.local_rank):
            # An entry for document A must not affect the exit for B. Keep S
            # and zero M on a copy so the producer and checkpoint retain their data.
            packed = packed.clone()
            packed[..., value:].zero_()
        return packed

    def scan_affine(
        self, packed: torch.Tensor | None, plan: RDResetPlan, state_shape: tuple[int, ...], reverse: bool = False,
    ) -> torch.Tensor | None:
        """Redistribute affine maps, scan them, then restore each rank's full entry.

        Args:
            packed: Directional [B,H,128,256] map, optional for an unused exit.
            plan: Rank-level document plan for this direction.
            state_shape: Full B/H/K/V shape, including receive-only ranks.
            reverse: Mirror sequence order while retaining physical head ownership.
        """
        rank = self.size - 1 - self.rank if reverse else self.rank
        width = self.group_size
        batch, heads, key, value = state_shape
        if plan.size != self.size or plan.local_rank != rank or heads < 1 or (key, value) != (128, 128):
            raise ValueError("Grouped scan requires matching rank metadata and K128/V128 heads")
        destination, source = plan.shift_peers(rank)
        first = rank // width * width
        layout = self.layout_type(self.local, width, self.rank % width, heads)
        # Local collectives are skipped only by unanimous decision within a group.
        if destination is None and source is None and all(
                plan.shift_peers(i) == (None, None) for i in range(first, first + width)):
            if self.protocol == "allgather" and len(self.lane) > 1 and layout.count:
                packet = torch.zeros((1, batch, layout.count, key, 2 * value), device=self.device, dtype=torch.float32)
                _, handle = self._gather(packet)
                handle.wait()
            return None
        packed = self._outgoing_map(packed, state_shape, plan, destination)
        with torch.autocast(device_type=self.device.type, enabled=False):
            maps = layout.distribute(packed)
            entries = self._resolve(maps, plan, reverse)
            result = layout.restore(entries)
        return result if source is not None else None

    def forward(
        self, state: torch.Tensor | None, matrix: torch.Tensor | None,
        plan: RDResetPlan | None = None, state_shape: tuple[int, ...] | None = None,
    ) -> tuple[torch.Tensor | None, tuple[torch.Tensor, ...]]:
        """Scan Triton summaries and retain M only for an interval traversed both ways.

        Args:
            state: Local S, optional for a dead exit.
            matrix: Local M for the same interval.
            plan: Packed forward plan, or None for dense input.
            state_shape: Dimensions for receive-only packed ranks.
        """
        plan = plan or self.directional_plan(None, 1)
        packed = None
        if state is None and (state_shape is None or matrix is not None):
            raise ValueError("Missing state requires packed shape metadata and an absent transition")
        if state is not None:
            _validate_summary(state, self.device, state_shape)
            _validate_summary(matrix, self.device, state.shape)
            if plan.shift_peers(self.rank)[0] is not None:
                packed = torch.cat((state, matrix), dim=-1)
        shape = state_shape or tuple(state.shape)
        entry = self.scan_affine(packed, plan, shape)
        if entry is None and state_shape is None:
            entry = torch.zeros_like(state)
        through = plan.shift_peers(self.rank)[0] is not None and plan.is_transfer_active(self.rank)
        return entry, (_compact_transfer(matrix),) if through else ()

    def backward(
        self, gradient: torch.Tensor | None, cache: tuple[torch.Tensor, ...],
        plan: RDResetPlan | None = None, state_shape: tuple[int, ...] | None = None,
    ) -> torch.Tensor | None:
        """Scan gradients in reverse. A reset needs only G, with a zero transition.

        Args:
            gradient: Local G for the first document.
            cache: Local M when the interval carries a state through.
            plan: The forward invocation's packed plan, or None for dense input.
            state_shape: Dimensions for receive-only packed ranks.
        """
        plan = plan or self.directional_plan(None, 1)
        through = plan.shift_peers(self.rank)[0] is not None and plan.is_transfer_active(self.rank)
        _validate_backward_summary(gradient, cache, int(through), self.device, state_shape)
        reverse = build_reset_plan(plan.offsets, plan.local_length, self.size, self.rank, reverse=True)
        packed = None
        if gradient is not None and reverse.shift_peers(reverse.local_rank)[0] is not None:
            matrix = cache[0].transpose(-2, -1) if cache else torch.zeros_like(gradient)
            packed = torch.cat((gradient, matrix), dim=-1)
        shape = state_shape or tuple(gradient.shape)
        entry = self.scan_affine(packed, reverse, shape, reverse=True)
        if entry is None and state_shape is None:
            return torch.zeros_like(gradient)
        return entry
