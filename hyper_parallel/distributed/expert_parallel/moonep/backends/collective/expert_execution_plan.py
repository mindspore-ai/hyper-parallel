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
"""Collective physical plan compilation and original-route preparation."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.distributed.expert_parallel.moonep.device_token_dispatch import (
    DeviceDispatchPlan,
    compile_device_forward,
)
from hyper_parallel.distributed.expert_parallel.moonep.execution_lifecycle import ExecutionKey
from hyper_parallel.distributed.expert_parallel.moonep.routing.device_planning_tables import (
    HostControl,
    TableGraph,
    candidate_metrics,
    expand_segments,
)
from hyper_parallel.distributed.expert_parallel.moonep.routing.expert_placement import select_expert_allocation
from hyper_parallel.distributed.expert_parallel.moonep.routing.token_deduplication import (
    ForwardTokenDedup,
    TokenDedup,
)
from hyper_parallel.distributed.expert_parallel.moonep.routing.token_route_geometry import (
    ChunkMetadata,
    RouteGeometry,
    build_token_route_geometry,
    compile_round_geometry,
)


@dataclass(frozen=True)
class ExecutionPlan:
    """Immutable routes with fixed home slots followed by contiguous replica slots."""

    dispatch_order: torch.Tensor
    unpermute_indices: torch.Tensor
    sort_order: torch.Tensor | None
    boundaries: torch.Tensor
    group_counts: tuple[int, ...]
    token_send: list[int]
    token_recv: list[int]
    weight_send: list[int]
    weight_recv: list[int]
    send_ids: torch.Tensor
    home_count: int
    any_migration: bool
    metrics: tuple[int, ...]
    token_transport: TokenDedup | ForwardTokenDedup | DeviceDispatchPlan | None = None
    send_slots: tuple[int, ...] = ()
    planner_fallback: bool = False
    chunk_metadata: ChunkMetadata | None = None


def _stable_order(ids: torch.Tensor, labels: int) -> torch.Tensor:
    """Sort exact labels stably without encoding entry positions into FP32 keys."""
    if ids.numel() == 0:
        return torch.empty(0, device=ids.device, dtype=torch.long)
    # Label range is host topology metadata. Entry count no longer restricts
    # the FP32 fast path; stable sorting preserves every equal-label row.
    keys = ids.float() if labels <= 2**24 else ids
    return torch.argsort(keys, stable=True)


def prepare_entry_order(ids: torch.Tensor, experts: int) -> torch.Tensor:
    """按专家和原选择位置排序，供后续目标卡排序复用。

    Args:
        ids: 本卡展开后的专家号，例如 [2,0,2]。
        experts: 全局专家数；该例至少为三。

    Returns:
        设备上的专家主序索引；该例为 [1,0,2]。

    Example:
        [2,0,2] 返回 [1,0,2]，目标卡排序再复用这个顺序。
    """
    return _stable_order(ids, experts)


def _entry_order(
    counts: torch.Tensor,
    allocation: torch.Tensor,
    rank: int,
    ids: torch.Tensor,
    metadata: torch.Tensor | None = None,
    entry_order: torch.Tensor | None = None,
) -> torch.Tensor:
    """按计算卡、专家、原选择编号排列发送项；例如四项得到[0,2,1,3]。

    Args:
        counts: Source/expert device counts used for routing prefixes.
        allocation: Expert/destination device allocation.
        rank: EP组内源编号。
        ids: 设备上的本地展开专家号，绝不搬到CPU排序。
        metadata: 可复用的源／目标区间前缀；未提供时在设备生成。
        entry_order: counts通信期间提前生成的稳定条目排列；未提供时在此生成。

    Returns:
        设备上的发送排列；每个索引指向一个token的一个top-k选择。
    """
    size = ids.numel()
    experts, ranks = allocation.shape
    positions = torch.arange(size, device=ids.device)
    if entry_order is None:
        entry_order = prepare_entry_order(ids, experts)
    # Validation is read back asynchronously. Keep its speculative lookups
    # in bounds so malformed routes still fail at the common control check.
    sorted_ids = ids.index_select(0, entry_order).clamp(0, experts - 1)
    if metadata is None:
        offset = counts[:rank].sum(0) - (counts[rank].cumsum(0) - counts[rank])
        metadata = torch.cat((offset, allocation.cumsum(1).reshape(-1))).to(ids.device)
    offset, ends = metadata[:experts], metadata[experts:].reshape(experts, ranks)
    ordinal = positions + offset.index_select(0, sorted_ids)
    destinations = (ordinal[:, None] >= ends.index_select(0, sorted_ids)).sum(1)
    return entry_order.index_select(0, _stable_order(destinations, ranks))


def compile_collective_execution_plan(
    counts: torch.Tensor,
    allocation: torch.Tensor,
    ids: torch.Tensor,
    rank: int,
    *,
    build_receive_order: bool = True,
    replica_capacity: int | None = None,
    metrics: torch.Tensor | None = None,
    valid_routes: torch.Tensor | None = None,
    entry_order: torch.Tensor | None = None,
    geometry: RouteGeometry | None = None,
    chunk_rows: int | None = None,
    graphs: dict | None = None,
) -> ExecutionPlan:
    """Compile device geometry, then export only host collective/slicing controls.

    Args:
        counts: Source-rank/expert histogram, retained on the routing device.
        allocation: Expert/destination placement, retained on that same device.
        ids: This rank's original flattened expert choices.
        rank: EP-local source and receiver rank.
        build_receive_order: Build the complete receive permutation for nonchunk consumers.
        replica_capacity: Maximum remote slots; None permits every remote expert.
        metrics: Device selection status and fallback flag from the bounded allocator.
        valid_routes: Device validity flag from the original counts collective.
        entry_order: Stable local entry permutation prepared during counts communication.
        geometry: Device intervals compiled together with the allocation, if available.
        chunk_rows: Include exact round controls in the same Host export when provided.
        graphs: Shared cache for compiled round programs on NPU.

    Returns:
        Device maps and one small Host packet containing both complete and
        per-round controls. Bucket growth for unequal source extents is checked
        before a consumer can submit any collective.
    """
    ranks, experts = counts.shape
    home_count = experts // ranks
    device = ids.device
    counts, allocation = counts.to(device), allocation.to(device)
    capacity = min(experts - home_count, experts if replica_capacity is None else replica_capacity)
    if geometry is None:
        geometry = build_token_route_geometry(counts, allocation, rank, capacity)
    score = (
        torch.cat((candidate_metrics(allocation[None], counts.sum(0), experts)[0], counts.new_zeros(1)))
        if metrics is None
        else metrics
    )
    valid = (counts >= 0).all() & (allocation >= 0).all() & (counts.sum(0) == allocation.sum(1)).all()
    if valid_routes is not None:
        valid = valid & valid_routes
    if metrics is not None:
        valid = valid & metrics[0].bool()
    # Wire order: six candidate metrics, fallback, route-valid, maximum receive
    # rows, four peer split tables, expert row counts, then optional chunk rows.
    controls = [
        score,
        valid.long().reshape(1),
        geometry.max_receive_rows.reshape(1),
        geometry.peer_rows[rank],
        geometry.peer_rows[:, rank],
        geometry.weight_send,
        geometry.weight_recv,
        geometry.groups,
        geometry.send_ids,
    ]
    rounds = None
    if chunk_rows is not None:
        rounds = compile_round_geometry(geometry, rank, chunk_rows, ids.numel(), graphs)
        controls.append(rounds.control.reshape(-1))
    # Include per-round controls in this packet. Large token maps remain on
    # device; no second steady-state Host wait is needed by chunk execution.
    pending = HostControl(torch.cat(controls))
    route_metadata = torch.cat(
        (
            geometry.source_starts[rank] - (counts[rank].cumsum(0, dtype=geometry.source_starts.dtype) - counts[rank]),
            geometry.target_ends.reshape(-1),
        )
    )
    dispatch_order = _entry_order(counts, allocation, rank, ids, route_metadata, entry_order)
    unpermute_indices = torch.empty(ids.numel(), dtype=torch.int32, device=device)
    unpermute_indices.scatter_(0, dispatch_order, torch.arange(ids.numel(), dtype=torch.int32, device=device))
    receive_counts, starts = None, None
    if build_receive_order:
        receive_counts = geometry.receive_rows.index_select(1, geometry.active)
        wire_starts = (
            geometry.receive_rows.reshape(-1).cumsum(0, dtype=geometry.receive_rows.dtype)
            - geometry.receive_rows.reshape(-1)
        ).reshape_as(geometry.receive_rows)
        starts = wire_starts.index_select(1, geometry.active).T
    boundaries = geometry.groups.cumsum(0, dtype=geometry.groups.dtype).long()
    # Submit all work independent of host splits before consuming the copy.
    # Its event precedes those maps, so this wait does not drain their stream.
    header = pending.tolist()
    (
        allocation_valid,
        moved_rows,
        peak_replica_count,
        replica_count,
        migration_lower_bound_rows,
        minimum_migration_certificate,
        planner_fallback,
        routes_valid,
        max_receive_rows,
    ) = header[:9]
    allocation_metrics = (
        allocation_valid,
        moved_rows,
        peak_replica_count,
        replica_count,
        migration_lower_bound_rows,
        minimum_migration_certificate,
    )
    if not routes_valid:
        raise RuntimeError(f'MoonEP invalid routing/allocation; metrics={[*allocation_metrics, planner_fallback]}')
    offset = 9
    token_send, token_recv, weight_send, weight_recv = (
        header[offset + index * ranks : offset + (index + 1) * ranks] for index in range(4)
    )
    offset += 4 * ranks
    slots_capacity = geometry.active.numel()
    active_count = home_count + sum(weight_recv)
    group_counts = tuple(header[offset : offset + active_count])
    offset += slots_capacity
    send_slots = tuple(header[offset : offset + sum(weight_send)])
    offset += geometry.send_ids.numel()
    chunk_metadata = None
    if rounds is not None:
        count = (max_receive_rows + chunk_rows - 1) // chunk_rows
        if count > rounds.control.shape[0]:
            # Unequal source shapes can exceed the local sizing hint. Grow
            # before consuming any splits; subsequent calls reuse the bucket.
            rounds = compile_round_geometry(geometry, rank, chunk_rows, max_receive_rows, graphs)
            flat = HostControl(rounds.control).tolist()
            rows = tuple(tuple(row) for row in flat[:count])
        else:
            width = rounds.control.shape[1]
            rows = tuple(tuple(header[offset + index * width : offset + (index + 1) * width]) for index in range(count))
        chunk_metadata = ChunkMetadata(chunk_rows, rounds, rows)
    sort_order = None
    if build_receive_order:
        sort_order = expand_segments(starts[:active_count], receive_counts[:, :active_count].T, sum(token_recv))
    return ExecutionPlan(
        dispatch_order,
        unpermute_indices,
        sort_order,
        boundaries[:active_count],
        group_counts,
        token_send,
        token_recv,
        weight_send,
        weight_recv,
        geometry.send_ids[: sum(weight_send)],
        home_count,
        bool(replica_count),
        allocation_metrics,
        send_slots=send_slots,
        planner_fallback=bool(planner_fallback),
        chunk_metadata=chunk_metadata,
    )


def compile_collective_execution_plan_from_host_tables(
    counts: torch.Tensor,
    allocation: torch.Tensor,
    ids: torch.Tensor,
    rank: int,
    *,
    replica_capacity: int,
    entry_order: torch.Tensor | None = None,
    planner_fallback: bool = False,
) -> ExecutionPlan:
    """Compile admitted CPU topology with one upload; keep all token maps on device.

    Args:
        counts: Validated CPU INT64 source/expert histogram from count admission.
        allocation: Feasible CPU expert/destination placement preserving those counts.
        ids: Original local expert choices on the compute device.
        rank: EP-local source and receiver rank.
        replica_capacity: Maximum number of remote expert slots.
        entry_order: Stable local choice order submitted while the count copy ran.
        planner_fallback: Whether the shared CPU allocator selected its fallback.

    Returns:
        The same NF execution contract as ``compile_collective_execution_plan``, including zero-row
        home slots. Only O(R*E) topology is decoded on the host. A single pinned
        transfer carries narrow interval metadata; O(M) row expansion, sorting
        and inverse maps remain on the device. No compiled program is created.
    """
    if counts.device.type != "cpu" or allocation.device.type != "cpu":
        raise ValueError("host geometry requires admitted CPU count and allocation tables")
    ranks, experts = counts.shape
    home_count = experts // ranks
    capacity = min(experts - home_count, replica_capacity)
    geometry = build_token_route_geometry(counts, allocation, rank, capacity)
    score = candidate_metrics(allocation[None], counts.sum(0), replica_capacity)[0]
    if not bool(score[0]):
        raise ValueError("invalid admitted expert placement")
    token_send = geometry.peer_rows[rank].tolist()
    token_recv = geometry.peer_rows[:, rank].tolist()
    weight_send, weight_recv = geometry.weight_send.tolist(), geometry.weight_recv.tolist()
    active_count = home_count + sum(weight_recv)
    group_counts = tuple(geometry.groups[:active_count].tolist())
    metadata = torch.cat(
        (geometry.source_starts[rank] - (counts[rank].cumsum(0) - counts[rank]), geometry.target_ends.reshape(-1))
    )
    receive = geometry.receive_rows.index_select(1, geometry.active)[:, :active_count].T
    flat = geometry.receive_rows.reshape(-1)
    wire_starts = (flat.cumsum(0) - flat).reshape_as(geometry.receive_rows)
    starts = wire_starts.index_select(1, geometry.active).T[:active_count]
    send_slots = tuple(geometry.send_ids[: sum(weight_send)].tolist())
    tensors = (
        metadata,
        geometry.groups[:active_count].cumsum(0),
        geometry.send_ids[: sum(weight_send)],
        starts.reshape(-1),
        receive.reshape(-1),
    )
    lengths = [value.numel() for value in tensors]
    packet = torch.cat(tensors)
    if ids.device.type != "cpu":
        # Admission bounds each source to 2**20 rows, matching build_token_route_geometry's
        # INT32 NPU prefix path and avoiding AiCPU INT64 cumsum in row expansion.
        if ids.device.type == "npu" and ranks * 2**20 < 2**31:
            packet = packet.int()
        packet = packet.pin_memory().to(ids.device, non_blocking=True)
    metadata, boundaries, send_ids, starts, receive = packet.split(lengths)
    boundaries, send_ids = boundaries.long(), send_ids.long()
    dispatch_order = _entry_order(counts, allocation, rank, ids, metadata, entry_order)
    unpermute_indices = torch.empty(ids.numel(), dtype=torch.int32, device=ids.device)
    unpermute_indices.scatter_(0, dispatch_order, torch.arange(ids.numel(), dtype=torch.int32, device=ids.device))
    sort_order = expand_segments(starts, receive, sum(token_recv))
    return ExecutionPlan(
        dispatch_order,
        unpermute_indices,
        sort_order,
        boundaries,
        group_counts,
        token_send,
        token_recv,
        weight_send,
        weight_recv,
        send_ids,
        home_count,
        bool(score[3]),
        tuple(score.tolist()),
        send_slots=send_slots,
        planner_fallback=planner_fallback,
    )


def prepare_collective_execution_plan(
    executor: Any, service: Any, ids: torch.Tensor, key: ExecutionKey | None = None
) -> ExecutionPlan:
    """只为原始前向规划；例如重算命中原计划，免除再次同步小表。"""
    if (
        ids.device.type == "npu"
        and executor.chunked is None
        and (executor.token_dedup or executor.dedup_protocol == "selection_v1")
    ):
        return record_collective_plan_statistics(
            executor, service, prepare_eager_collective_execution_plan(executor, service, ids, key)
        )
    with torch.profiler.record_function("moonep::plan::counts"):
        valid_extent = ids.numel() <= 2**20 and executor.experts <= 2**20
        if valid_extent:
            # Fixed bins avoid scatter-add's contended atomics. At this
            # bound both bin labels and counts are exactly representable.
            local = torch.histc(ids.float(), bins=executor.experts, min=-0.5, max=executor.experts - 0.5).long()
        else:
            local = torch.zeros(executor.experts, device=ids.device, dtype=torch.int64)
        payload = torch.cat((local, local.new_full((1,), ids.numel() if valid_extent else -1)))
        if executor.ranks > 1:
            gathered = payload.new_empty(executor.ranks * payload.numel())
            work = dist.all_gather_into_tensor(gathered, payload, group=executor.group, async_op=True)
            # This sort needs only local IDs. Submit it before waiting for
            # the remote histogram, then retain its exact stable order.
            entry_order = prepare_entry_order(ids, executor.experts)
            if key is not None and ids.device.type == 'npu':
                service.prepare_home_layout(executor, key)
            work.wait()
            gathered = gathered.reshape(executor.ranks, executor.experts + 1)
        else:
            gathered = payload.unsqueeze(0)
            entry_order = prepare_entry_order(ids, executor.experts)
            if key is not None and ids.device.type == 'npu':
                service.prepare_home_layout(executor, key)
        counts = gathered[:, :-1].contiguous()
        valid = (gathered[:, -1] >= 0).all() & (counts.sum(1) == gathered[:, -1]).all()
    with torch.profiler.record_function("moonep::plan::allocation"):
        geometry = None
        if ids.device.type == 'npu':
            key = ('plan', str(ids.device), executor.ranks, executor.experts, executor.replica_capacity, executor.rank)
            capacity, rank = executor.replica_capacity, executor.rank
            slots = min(executor.experts - executor.experts // executor.ranks, capacity)

            def plan_tables(table: torch.Tensor) -> tuple[torch.Tensor, ...]:
                """Build placement and route tensors from the same gathered count matrix."""
                placement, status = select_expert_allocation(table, capacity, implementation="tensor")
                route = build_token_route_geometry(table, placement, rank, slots)
                return placement, status, *route.to_graph_args()

            if executor.token_dedup:
                outputs = plan_tables(counts)
            else:
                if key not in service.resources.planning_graphs:
                    service.resources.planning_graphs[key] = TableGraph(plan_tables, counts)
                outputs = service.resources.planning_graphs[key](counts)
            allocation, metrics = outputs[:2]
            geometry = RouteGeometry.from_graph_args(outputs[2:])
        else:
            allocation, metrics = select_expert_allocation(counts, executor.replica_capacity, implementation="tensor")
    service.statistics["plans"] += 1
    with torch.profiler.record_function("moonep::plan::compile"):
        plan = compile_collective_execution_plan(
            counts,
            allocation,
            ids,
            executor.rank,
            build_receive_order=executor.chunked is None,
            replica_capacity=executor.replica_capacity,
            metrics=metrics,
            valid_routes=valid,
            entry_order=entry_order,
            geometry=geometry,
            chunk_rows=None if executor.chunked is None else executor.chunked.chunk_rows,
            graphs=None if executor.token_dedup else service.resources.planning_graphs,
        )
    return record_collective_plan_statistics(executor, service, plan)


def record_collective_plan_statistics(executor: Any, service: Any, plan: ExecutionPlan) -> ExecutionPlan:
    """Record bounds shared by eager and compiled NF planning."""
    service.statistics["max_selection_rows"] = max(service.statistics["max_selection_rows"], sum(plan.token_send))
    service.statistics["max_received_rows"] = max(service.statistics["max_received_rows"], sum(plan.token_recv))
    service.statistics["planner_fallbacks"] += int(plan.planner_fallback)
    service.statistics["moved_entries"] += plan.metrics[1]
    service.statistics["peak_copies"] = max(service.statistics["peak_copies"], plan.metrics[2])
    service.statistics["remote_experts_max"] = max(service.statistics["remote_experts_max"], sum(plan.weight_recv))
    return plan


def prepare_eager_collective_execution_plan(
    executor: Any, service: Any, ids: torch.Tensor, key: ExecutionKey | None
) -> ExecutionPlan:
    """Plan a small CPU count table while local row sorting runs on the NPU."""
    with torch.profiler.record_function("moonep::plan::counts"):
        valid_extent = ids.numel() <= 2**20 and executor.experts <= 2**20
        local = (
            torch.histc(ids.float(), bins=executor.experts, min=-0.5, max=executor.experts - 0.5).long()
            if valid_extent
            else torch.zeros(executor.experts, device=ids.device, dtype=torch.int64)
        )
        payload = torch.cat((local, local.new_full((1,), ids.numel() if valid_extent else -1)))
        gathered = payload.new_empty((executor.ranks, payload.numel()))
        if executor.ranks > 1:
            work = dist.all_gather_into_tensor(gathered.reshape(-1), payload, group=executor.group, async_op=True)
            work.wait()
        else:
            gathered.copy_(payload.unsqueeze(0))
        pending = HostControl(gathered)
        # This fence precedes the independent sort and home-layout work.
        entry_order = prepare_entry_order(ids, executor.experts)
        if key is not None:
            service.prepare_home_layout(executor, key)
        host = pending.wait()
        counts = host[:, :-1]
        if not bool(((host[:, -1] >= 0) & (counts.sum(1) == host[:, -1])).all()):
            raise RuntimeError("MoonEP count admission rejected invalid expert choices or source extents")
    with torch.profiler.record_function("moonep::plan::allocation"):
        allocation, status = select_expert_allocation(counts, executor.replica_capacity, implementation="host")
        fallback = bool(status[-1])
    service.statistics["plans"] += 1
    with torch.profiler.record_function("moonep::plan::compile"):
        plan = compile_collective_execution_plan_from_host_tables(
            counts,
            allocation,
            ids,
            executor.rank,
            replica_capacity=executor.replica_capacity,
            entry_order=entry_order,
            planner_fallback=fallback,
        )
        if executor.dedup_protocol == "selection_v1":
            device_forward = compile_device_forward(counts, allocation, executor.rank, entry_order, executor.top_k)
            plan = replace(plan, token_transport=device_forward)
        return plan
