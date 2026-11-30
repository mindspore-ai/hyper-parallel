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
"""Device interval geometry shared by complete and chunked MoonEP transport."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyper_parallel.distributed.expert_parallel.moonep.routing.device_planning_tables import (
    TableGraph,
    peer_round_quotas,
)


@dataclass(frozen=True)
class RouteGeometry:
    """Placement tables created by build_token_route_geometry and consumed while compiling a plan.

    R is the EP size, E the global expert count and S=E/R+replica capacity.
    All counters describe selection rows, not unique token rows. Expert ids
    are global except send_ids, which indexes this rank's home expert prefix.
    These tensors survive graph export until the plan/chunk maps are compiled.
    """

    # [R, E]: source intervals in each expert's global selection axis.
    source_starts: torch.Tensor
    # [E, R]: cumulative destination quota on the same expert axis.
    target_ends: torch.Tensor
    # [E, R]: this source's rows per expert and destination.
    send_rows: torch.Tensor
    # [R, E]: rows from each source received on this rank.
    receive_rows: torch.Tensor
    # [R, R]: aggregate selection rows from source to destination.
    peer_rows: torch.Tensor
    # [S]: home experts then sorted replica slots, including inactive capacity.
    active: torch.Tensor
    # [S]: actual rows per slot; zero marks an unused replica slot.
    groups: torch.Tensor
    # [R]: home matrices sent to each destination.
    weight_send: torch.Tensor
    # [R]: replica matrices received from each home rank.
    weight_recv: torch.Tensor
    # [E]: local home ids in peer order; only weight_send.sum() is valid.
    send_ids: torch.Tensor
    # Scalar: largest total selection count received by any rank.
    max_receive_rows: torch.Tensor

    def to_graph_args(self) -> tuple[torch.Tensor, ...]:
        """Export the fixed eleven-tensor graph ABI without copying storage."""
        return (
            self.source_starts,
            self.target_ends,
            self.send_rows,
            self.receive_rows,
            self.peer_rows,
            self.active,
            self.groups,
            self.weight_send,
            self.weight_recv,
            self.send_ids,
            self.max_receive_rows,
        )

    @classmethod
    def from_graph_args(cls, tensors: tuple[torch.Tensor, ...]) -> RouteGeometry:
        """Decode exactly the route ABI; business fields cannot grow it implicitly."""
        (
            source_starts,
            target_ends,
            send_rows,
            receive_rows,
            peer_rows,
            active,
            groups,
            weight_send,
            weight_recv,
            send_ids,
            max_receive_rows,
        ) = tensors
        return cls(
            source_starts=source_starts,
            target_ends=target_ends,
            send_rows=send_rows,
            receive_rows=receive_rows,
            peer_rows=peer_rows,
            active=active,
            groups=groups,
            weight_send=weight_send,
            weight_recv=weight_recv,
            send_ids=send_ids,
            max_receive_rows=max_receive_rows,
        )


@dataclass(frozen=True)
class RoundGeometry:
    """Per-round selection intervals created before the plan's single host export.

    Q is the round bucket, R the EP size, E the expert count and S the slot
    capacity. Starts use wire or canonical row coordinates as documented below.
    Unused bucket rounds have zero counts. ChunkMetadata owns these tables
    until its last chunk/replay consumer; control alone is copied to host.
    """

    # [Q, E, R]: source peer-wire offsets.
    send_starts: torch.Tensor
    # [Q, E, R]: outgoing selection counts.
    send_rows: torch.Tensor
    # [Q, R, S]: round receive-wire offsets.
    receive_starts: torch.Tensor
    # [Q, R, S]: incoming selection counts per slot.
    receive_rows: torch.Tensor
    # [Q, R, S]: full expert-major activation offsets.
    canonical_starts: torch.Tensor
    # [Q, S]: compute rows for each active expert slot.
    groups: torch.Tensor
    # [Q, 2*R+5]: peer counts, slot bounds, identity flags and arena offset.
    control: torch.Tensor

    def to_graph_args(self) -> tuple[torch.Tensor, ...]:
        """Export the fixed seven-tensor round ABI in its original order."""
        return (
            self.send_starts,
            self.send_rows,
            self.receive_starts,
            self.receive_rows,
            self.canonical_starts,
            self.groups,
            self.control,
        )

    @classmethod
    def from_graph_args(cls, tensors: tuple[torch.Tensor, ...]) -> RoundGeometry:
        """Decode graph-owned tensors without cloning, casting or changing views."""
        send_starts, send_rows, receive_starts, receive_rows, canonical_starts, groups, control = tensors
        return cls(
            send_starts=send_starts,
            send_rows=send_rows,
            receive_starts=receive_starts,
            receive_rows=receive_rows,
            canonical_starts=canonical_starts,
            groups=groups,
            control=control,
        )


@dataclass(frozen=True)
class ChunkMetadata:
    """Device intervals and exact Host splits exported with the original plan."""

    chunk_rows: int
    tables: RoundGeometry
    control: tuple[tuple[int, ...], ...]


def compile_round_geometry(
    route: RouteGeometry, rank: int, chunk_rows: int, local_rows: int, graphs: dict | None = None
) -> RoundGeometry:
    """Compile round controls before the plan's one Host export.

    Args:
        route: Device placement intervals from the original counts collective.
        rank: EP-local rank.
        chunk_rows: Positive maximum received entries per round.
        local_rows: Host-known source extent used only to size a graph bucket.
        graphs: Shared topology-program cache, if the caller uses compiled NPU tables.

    Returns:
        Fixed-capacity device intervals. The exported plan must check that the
        actual round count fits before using any splits; unequal source sizes
        may require growing the bucket on that cold path.
    """
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError('chunk_rows must be a positive integer')
    extent = route.max_receive_rows
    if extent.device.type == 'cpu':
        rounds = (int(extent) + chunk_rows - 1) // chunk_rows
        return build_chunk_round_geometry(route, rank, rounds)
    if graphs is None:
        raise ValueError('device chunk planning requires a topology-program cache')
    ranks, experts = route.receive_rows.shape
    key = ('rounds', str(extent.device), ranks, experts, route.active.numel(), rank, chunk_rows)
    estimate = (local_rows + chunk_rows - 1) // chunk_rows
    required = max(1, 1 << (max(1, estimate) - 1).bit_length())
    previous = graphs.get(key)
    if previous is None or previous.capacity < required:

        def program(actual: torch.Tensor, *parts: torch.Tensor) -> tuple[torch.Tensor, ...]:
            """Keep the round graph's original route inputs and fixed output ABI."""
            return build_chunk_round_geometry(
                RouteGeometry.from_graph_args(parts), rank, required, valid_rounds=actual
            ).to_graph_args()

        graphs[key] = TableGraph(program, extent, capacity=required)
    if chunk_rows > torch.iinfo(extent.dtype).max - 2**20:
        extent = extent.long()
    actual = (extent + chunk_rows - 1) // chunk_rows
    return RoundGeometry.from_graph_args(graphs[key](actual, *route.to_graph_args()))


def build_token_route_geometry(
    counts: torch.Tensor, allocation: torch.Tensor, rank: int, capacity: int
) -> RouteGeometry:
    """Intersect source/expert and expert/destination intervals entirely on device."""
    ranks, experts = counts.shape
    home_count = experts // ranks
    # The executor admits at most 2**20 entries per source. Keep counter
    # prefixes on the native vector path; INT64 Cumsum otherwise uses AiCPU.
    if counts.device.type == 'npu' and ranks * 2**20 < 2**31:
        counts, allocation = counts.int(), allocation.int()
    source_ends = counts.cumsum(0, dtype=counts.dtype)
    target_ends = allocation.cumsum(1, dtype=allocation.dtype)
    source_starts, target_starts = source_ends - counts, target_ends - allocation
    overlap = (
        torch.minimum(source_ends[:, :, None], target_ends[None])
        - torch.maximum(source_starts[:, :, None], target_starts[None])
    ).clamp_min(0)
    send_rows, receive_rows = overlap[rank].clone(), overlap[:, :, rank].clone()
    peer_rows = overlap.sum(1, dtype=overlap.dtype)
    expert_ids = torch.arange(experts, device=counts.device)
    rank_ids = torch.arange(ranks, device=counts.device)
    remote = (allocation > 0) & (expert_ids[:, None] // home_count != rank_ids[None])
    remote_here = remote[:, rank]
    order = torch.argsort((expert_ids + (~remote_here).long() * experts).float())[:capacity]
    active = torch.cat((expert_ids[rank * home_count : (rank + 1) * home_count], order))
    enabled = torch.cat((torch.ones(home_count, device=counts.device, dtype=torch.bool), remote_here[order]))
    groups = allocation[:, rank].index_select(0, active) * enabled
    weight_send = remote[rank * home_count : (rank + 1) * home_count].sum(0)
    weight_recv = remote[:, rank].reshape(ranks, home_count).sum(1)
    positions = torch.arange(experts, device=counts.device)
    send_enabled = remote[rank * home_count : (rank + 1) * home_count].T.reshape(-1)
    send_order = torch.argsort((positions + (~send_enabled).long() * experts).float())
    return RouteGeometry(
        source_starts,
        target_ends,
        send_rows,
        receive_rows,
        peer_rows,
        active,
        groups,
        weight_send,
        weight_recv,
        send_order % home_count,
        allocation.sum(0, dtype=allocation.dtype).max(),
    )


def build_chunk_round_geometry(
    route: RouteGeometry, rank: int, rounds: int, *, valid_rounds: torch.Tensor | None = None
) -> RoundGeometry:
    """Compile peer splits, GMM groups and canonical/arena intervals once per plan."""
    ranks, experts = route.receive_rows.shape
    active = route.active
    slots = active.numel()
    quotas = peer_round_quotas(route.peer_rows, rounds, valid_rounds)
    send = quotas[:, rank]
    receive = quotas[:, :, rank]
    sent_before = send.cumsum(0, dtype=send.dtype) - send
    received_before = receive.cumsum(0, dtype=receive.dtype) - receive
    send_positions = route.send_rows.cumsum(0, dtype=route.send_rows.dtype) - route.send_rows
    outgoing_first = torch.maximum(send_positions[None], sent_before[:, None])
    outgoing = (
        torch.minimum((send_positions + route.send_rows)[None], (sent_before + send)[:, None]) - outgoing_first
    ).clamp_min(0)
    peer_bases = route.peer_rows[rank].cumsum(0, dtype=route.peer_rows.dtype) - route.peer_rows[rank]
    send_starts = peer_bases[None, None] + outgoing_first
    receive_positions = route.receive_rows.cumsum(1, dtype=route.receive_rows.dtype) - route.receive_rows
    incoming_first = torch.maximum(receive_positions[None], received_before[:, :, None])
    raw_incoming = (
        torch.minimum((receive_positions + route.receive_rows)[None], (received_before + receive)[:, :, None])
        - incoming_first
    ).clamp_min(0)
    wire_starts = (
        raw_incoming.reshape(rounds, ranks * experts).cumsum(1, dtype=raw_incoming.dtype).reshape_as(raw_incoming)
        - raw_incoming
    )
    incoming = raw_incoming.index_select(2, active) * (route.groups > 0)[None, None]
    receive_starts = wire_starts.index_select(2, active)
    groups = incoming.sum(1, dtype=incoming.dtype)
    group_bases = route.groups.cumsum(0, dtype=route.groups.dtype) - route.groups
    canonical = (
        group_bases[None, None]
        + (route.receive_rows.cumsum(0, dtype=route.receive_rows.dtype) - route.receive_rows).index_select(1, active)[
            None
        ]
        + (incoming_first - receive_positions[None]).index_select(2, active)
    )
    group_ends = groups.cumsum(1, dtype=groups.dtype)
    source_first = group_ends - groups
    round_sizes = groups.sum(1, dtype=groups.dtype)
    round_bases = round_sizes.cumsum(0, dtype=round_sizes.dtype) - round_sizes
    target_first = round_bases[:, None] + source_first
    arena = target_first[:, None] + incoming.cumsum(1, dtype=incoming.dtype) - incoming
    slot_ids = torch.arange(slots, device=groups.device)[None].expand(rounds, slots)
    # Slot labels are exact in FP32 at the admitted expert limit. Native
    # MaxDim avoids unavailable amin/all graph converters and INT64 reducers.
    low = torch.where(groups > 0, slot_ids, slots).float().neg().max(1).values.neg().long()
    high = torch.where(groups > 0, slot_ids + 1, 0).float().max(1).values.long()
    low = torch.where(high > 0, low, 0)
    lengths = incoming.transpose(1, 2).reshape(rounds, slots * ranks)
    desired_starts = lengths.cumsum(1, dtype=lengths.dtype) - lengths
    wire = receive_starts.transpose(1, 2).reshape_as(lengths)
    receive_identity = ((wire != desired_starts).int() * (lengths != 0).int()).sum(1) == 0
    canonical_identity = ((canonical != arena).int() * (incoming != 0).int()).sum((1, 2)) == 0
    # Host row: peer send/receive token counts, expert-slot begin/end,
    # receive/canonical identity flags, then the arena begin in token rows.
    control = torch.cat(
        (send, receive, torch.stack((low, high, receive_identity, canonical_identity, round_bases), 1)), 1
    )
    control = control.to(groups.dtype)
    return RoundGeometry(send_starts, outgoing, receive_starts, incoming, canonical, groups, control)
