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
"""Device chunk maps; the host retains only exact HCCL splits and feature views."""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cached_property
from typing import Iterator

import torch

from ..routing.device_routing_tables import (
    HostControl,
    TableGraph,
    _invert_small_axis_permutation,
    expand_segments,
    inverse_permutation,
    stable_descending,
)
from ..routing.geometry import RouteGeometry
from ..routing.plan import ExecutionPlan, prepare_plan


@dataclass(frozen=True)
class ChunkSpec:
    """Host splits and physical expert-slot [begin, end) bounds for one round.

    arena_row_span is (begin, row_count) in canonical expert-token rows, not
    an exclusive end. Splits count token rows rather than tensor elements.
    """

    send_counts: tuple[int, ...]
    receive_counts: tuple[int, ...]
    expert_slot_begin: int
    expert_slot_end: int
    arena_row_span: tuple[int, int]
    receive_identity: bool
    canonical_identity: bool


@dataclass(frozen=True)
class DeviceChunk:
    """Views of once-built device maps, reused by forward, replay and backward."""

    spec: ChunkSpec
    source_choices: torch.Tensor
    source_tokens: torch.Tensor
    receive_order: torch.Tensor | None
    restore_order: torch.Tensor | None
    boundaries: torch.Tensor
    source_begin: int
    source_end: int


@dataclass(frozen=True)
class ChunkLayout:
    """Shared transport maps and a canonical dW permutation with no tail upload."""

    chunks: tuple[DeviceChunk, ...]
    plan: ExecutionPlan
    top_k: int
    wire_inverse: torch.Tensor
    canonical_order: torch.Tensor | None
    source_choices: torch.Tensor
    source_tokens: torch.Tensor

    @cached_property
    def source_order(self) -> torch.Tensor:
        """Compose original choice positions with their packed source-cache rows."""
        return self.wire_inverse.index_select(0, self.plan.unpermute_indices).to(torch.int32)

    @cached_property
    def source_gradient_order(self) -> torch.Tensor:
        """Preserve the nonchunk TopK accumulation order without reading device values."""
        positions = self.plan.unpermute_indices.reshape(-1, self.top_k)
        # The original planner admits at most 2**20 choices, exactly representable in FP32.
        choice_order = torch.argsort(positions.float(), dim=-1)
        return self.source_order.reshape_as(positions).gather(1, choice_order).reshape(-1)

    def __iter__(self) -> Iterator[DeviceChunk]:
        """Visit chunks in their shared collective order."""
        return iter(self.chunks)

    def __len__(self) -> int:
        """Return the globally shared round count."""
        return len(self.chunks)

    def __getitem__(self, index: int) -> DeviceChunk:
        """Return one round's views."""
        return self.chunks[index]


def _specs(ranks: int, control: tuple) -> tuple[ChunkSpec, ...]:
    """Decode final small controls; perform no token-length indexing or planning on host."""
    result = []
    for row in control:
        send, receive = row[:ranks], row[ranks : 2 * ranks]
        # Tail fields match compile_round_geometry: physical expert-slot range,
        # receive/canonical identities, then arena begin in expert-token rows.
        expert_slot_begin, expert_slot_end, receive_identity, canonical_identity, arena_row_begin = row[2 * ranks :]
        arena_row_span = arena_row_begin, sum(receive)
        result.append(
            ChunkSpec(
                tuple(send),
                tuple(receive),
                expert_slot_begin,
                expert_slot_end,
                arena_row_span,
                bool(receive_identity),
                bool(canonical_identity),
            )
        )
    return tuple(result)


def compile_chunks(plan: ExecutionPlan, chunk_rows: int, top_k: int, *, backward_maps: bool = True) -> ChunkLayout:
    """Build all O(N) permutations on device; only retained small controls are decoded.

    Canonical expert rows use an inverse scatter, avoiding both the CPU tail
    reconstruction and the sort/argsort pair formerly used for dW restoration.
    """
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError('chunk_rows must be a positive integer')
    metadata = plan.chunk_metadata
    if metadata is None or metadata.chunk_rows != chunk_rows:
        raise ValueError('chunk_rows must be included in the original planning call')
    tables = metadata.tables
    specs = _specs(len(plan.token_send), metadata.control)
    sent, received = plan.dispatch_order.numel(), sum(plan.token_recv)
    all_send = expand_segments(tables.send_starts.transpose(1, 2), tables.send_rows.transpose(1, 2), sent)
    inverse_send = inverse_permutation(all_send)
    all_choices = plan.dispatch_order.index_select(0, all_send)
    all_tokens = all_choices // top_k
    receive_rows = tables.receive_rows.transpose(1, 2)
    sizes = tables.groups.sum(1, dtype=tables.groups.dtype)
    wire_bases = sizes.cumsum(0, dtype=sizes.dtype) - sizes
    global_receive = expand_segments(
        tables.receive_starts.transpose(1, 2) + wire_bases[:, None, None], receive_rows, received
    )
    row_bases = torch.repeat_interleave(wire_bases, sizes, output_size=received)
    receive_order = global_receive - row_bases
    restore_order = inverse_permutation(global_receive) - row_bases
    group_boundaries = tables.groups.cumsum(1, dtype=tables.groups.dtype).long()
    canonical = None
    if backward_maps and not all(spec.canonical_identity for spec in specs):
        canonical_rows = expand_segments(tables.canonical_starts.transpose(1, 2), receive_rows, received)
        canonical = inverse_permutation(canonical_rows)
    chunks, source_begin, receive_begin = [], 0, 0
    for ordinal, spec in enumerate(specs):
        source_end = source_begin + sum(spec.send_counts)
        receive_end = receive_begin + sum(spec.receive_counts)
        incoming = None if spec.receive_identity else receive_order[receive_begin:receive_end]
        outgoing = None if spec.receive_identity else restore_order[receive_begin:receive_end]
        chunks.append(
            DeviceChunk(
                spec,
                all_choices[source_begin:source_end],
                all_tokens[source_begin:source_end],
                incoming,
                outgoing,
                group_boundaries[ordinal, spec.expert_slot_begin : spec.expert_slot_end],
                source_begin,
                source_end,
            )
        )
        source_begin, receive_begin = source_end, receive_end
    return ChunkLayout(tuple(chunks), plan, top_k, inverse_send, canonical, all_choices, all_tokens)


def peer_round_quotas(traffic: torch.Tensor, rounds: int, valid_rounds: torch.Tensor | None = None) -> torch.Tensor:
    """Partition peer traffic with vectorized sender costs and deterministic receiver phases.

    The receiver loop is stateful. Each iteration replaces both old sender
    loops with prefix-window gathers and one broadcast remainder update.
    """
    ranks = traffic.shape[0]
    if rounds == 0:
        return traffic.new_empty((0, ranks, ranks))
    effective = rounds if valid_rounds is None else valid_rounds.clamp(1, rounds)
    quotient, remainder = traffic // effective, traffic % effective
    # These costs count only remainder rows. At this proven bound FP32 sums
    # are exact integers and use the native vector reduction/argmin path.
    cost_dtype = torch.float32 if ranks * ranks * rounds < 2**24 else torch.int64
    prefix_dtype = torch.int32 if ranks * rounds < 2**31 else torch.int64
    loads = torch.zeros((ranks, rounds), device=traffic.device, dtype=cost_dtype)
    extras = []
    receiver_order = stable_descending(remainder.sum(0))
    phases = torch.arange(rounds, device=traffic.device)
    keep = None if valid_rounds is None else (phases < valid_rounds).to(cost_dtype)
    extended = None if valid_rounds is None else torch.arange(2 * rounds, device=traffic.device) % effective
    for ordinal in range(ranks):
        receiver = receiver_order[ordinal : ordinal + 1]
        # Each remainder is below rounds. An explicit accumulation dtype
        # prevents integer promotion to the INT64 AiCPU Cumsum implementation.
        counts = remainder.index_select(1, receiver).squeeze(1).to(prefix_dtype)
        starts = counts.cumsum(0, dtype=prefix_dtype) - counts
        circular = loads.repeat(1, 2) if extended is None else loads.index_select(1, extended)
        prefix = torch.cat((loads.new_zeros((ranks, 1)), circular.cumsum(1)), 1)
        first = (starts[:, None] + phases[None]) % effective
        costs = (prefix.gather(1, first + counts[:, None]) - prefix.gather(1, first)).sum(0)
        if keep is not None:
            costs = costs + (1 - keep) * (ranks * ranks * rounds)
        phase = costs.argmin()
        extra = ((phases[None] - starts[:, None] - phase) % effective < counts[:, None]).to(cost_dtype)
        if keep is not None:
            extra = extra * keep[None]
        loads = loads + extra
        extras.append(extra)
    extra_rows = torch.stack(extras).index_select(0, _invert_small_axis_permutation(receiver_order))
    result = quotient[None] + extra_rows.permute(2, 1, 0).to(traffic.dtype)
    return result if keep is None else result * keep.to(traffic.dtype)[:, None, None]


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


@dataclass(frozen=True, kw_only=True)
class ChunkExecutionPlan(ExecutionPlan):
    """Retain chunk controls and the same W/G plan fields."""

    chunk_metadata: ChunkMetadata


def prepare_chunk_plan(executor, ids, graphs, prepare_home_layout):
    """Append chunk splits to the common host packet before its only normal readback."""
    chunk_rows = executor.chunk_rows
    rounds = None

    def extra_controls(geometry):
        nonlocal rounds
        rounds = compile_round_geometry(geometry, executor.rank, chunk_rows, ids.numel(), graphs)
        return rounds.control.reshape(-1)

    def finish_plan(base, tail, max_receive_rows, geometry):
        count = (max_receive_rows + chunk_rows - 1) // chunk_rows
        if count > rounds.control.shape[0]:
            expanded = compile_round_geometry(geometry, executor.rank, chunk_rows, max_receive_rows, graphs)
            rows = tuple(tuple(row) for row in HostControl(expanded.control).tolist()[:count])
        else:
            expanded = rounds
            width = rounds.control.shape[1]
            rows = tuple(tuple(tail[index * width:(index + 1) * width]) for index in range(count))
        return ChunkExecutionPlan(
            **{field.name: getattr(base, field.name) for field in fields(base)},
            chunk_metadata=ChunkMetadata(chunk_rows, expanded, rows),
        )

    return prepare_plan(executor, ids, graphs=graphs, prepare_home_layout=prepare_home_layout,
                        build_receive_order=False, extra_controls=extra_controls, finish_plan=finish_plan)
