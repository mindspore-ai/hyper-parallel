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

from dataclasses import dataclass
from typing import Any

import torch

from hyper_parallel.distributed.expert_parallel.moonep.routing.device_routing_tables import (
    HostControl,
    TableGraph,
    candidate_metrics,
    expand_segments,
    gather_route_counts,
    route_histogram,
)
from hyper_parallel.distributed.expert_parallel.moonep.routing.placement import (
    RoutingPlacement,
    select_expert_allocation,
)
from .geometry import RouteGeometry, build_geometry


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
    send_slots: tuple[int, ...] = ()
    planner_fallback: bool = False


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


def compile_plan(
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
    extra_controls=None,
    finish_plan=None,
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
        extra_controls: Optional callback appending device controls before the Host export.
        finish_plan: Optional callback interpreting the appended host controls.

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
        geometry = build_geometry(counts, allocation, rank, capacity)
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
    if extra_controls is not None:
        controls.append(extra_controls(geometry))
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
    sort_order = None
    if build_receive_order:
        sort_order = expand_segments(starts[:active_count], receive_counts[:, :active_count].T, sum(token_recv))
    plan = ExecutionPlan(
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
    )
    return plan if finish_plan is None else finish_plan(plan, header[offset:], max_receive_rows, geometry)


def compile_plan_from_host_tables(
    counts: torch.Tensor,
    allocation: torch.Tensor,
    device: torch.device,
    rank: int,
    *,
    replica_capacity: int,
    planner_fallback: bool = False,
) -> ExecutionPlan:
    """Compile shared expert and replica geometry from an admitted placement."""
    if counts.device.type != "cpu" or allocation.device.type != "cpu":
        raise ValueError("host geometry requires admitted CPU count and allocation tables")
    ranks, experts = counts.shape
    home_count = experts // ranks
    capacity = min(experts - home_count, replica_capacity)
    geometry = build_geometry(counts, allocation, rank, capacity)
    score = candidate_metrics(allocation[None], counts.sum(0), replica_capacity)[0]
    if not bool(score[0]):
        raise ValueError("invalid admitted expert placement")
    token_send = geometry.peer_rows[rank].tolist()
    token_recv = geometry.peer_rows[:, rank].tolist()
    weight_send, weight_recv = geometry.weight_send.tolist(), geometry.weight_recv.tolist()
    active_count = home_count + sum(weight_recv)
    group_counts = tuple(geometry.groups[:active_count].tolist())
    boundaries = geometry.groups[:active_count].cumsum(0)
    send_ids = geometry.send_ids[:sum(weight_send)]
    send_slots = tuple(send_ids.tolist())
    controls = torch.cat((boundaries, send_ids))
    if device.type != "cpu":
        controls = controls.pin_memory().to(device, non_blocking=True)
    boundaries, send_ids = controls.split((active_count, len(send_slots)))
    return ExecutionPlan(
        torch.empty(0, dtype=torch.long, device=device),
        torch.empty(0, dtype=torch.int32, device=device),
        None,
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


def prepare_plan(
    executor: Any, ids: torch.Tensor, *, graphs: dict, prepare_home_layout=None,
    build_receive_order: bool = True, extra_controls=None, finish_plan=None
) -> ExecutionPlan:
    """只为原始前向规划；例如重算命中原计划，免除再次同步小表。"""
    with torch.profiler.record_function("moonep::plan::counts"):
        valid_extent = ids.numel() <= 2**20 and executor.experts <= 2**20
        if valid_extent:
            # Fixed bins avoid scatter-add's contended atomics. At this
            # bound both bin labels and counts are exactly representable.
            local = route_histogram(ids, executor.experts)
        else:
            local = torch.zeros(executor.experts, device=ids.device, dtype=torch.int64)
        payload = torch.cat((local, local.new_full((1,), ids.numel() if valid_extent else -1)))
        gathered, work = gather_route_counts(payload, executor.ranks, executor.group, async_op=True)
        # Submit the independent local sort before waiting for the remote histogram.
        entry_order = prepare_entry_order(ids, executor.experts)
        if prepare_home_layout is not None and ids.device.type == 'npu':
            prepare_home_layout()
        if work is not None:
            work.wait()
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
                route = build_geometry(table, placement, rank, slots)
                return placement, status, *route.to_graph_args()

            if key not in graphs:
                graphs[key] = TableGraph(plan_tables, counts)
            outputs = graphs[key](counts)
            allocation, metrics = outputs[:2]
            geometry = RouteGeometry.from_graph_args(outputs[2:])
        else:
            allocation, metrics = select_expert_allocation(counts, executor.replica_capacity, implementation="tensor")
    placement = RoutingPlacement(counts, allocation, metrics)
    with torch.profiler.record_function("moonep::plan::compile"):
        plan = compile_plan(
            placement.counts,
            placement.allocation,
            ids,
            executor.rank,
            build_receive_order=build_receive_order,
            replica_capacity=executor.replica_capacity,
            metrics=placement.status,
            valid_routes=valid,
            entry_order=entry_order,
            geometry=geometry,
            extra_controls=extra_controls,
            finish_plan=finish_plan,
        )
    return plan


def record_collective_plan_statistics(statistics: Any, plan: ExecutionPlan) -> ExecutionPlan:
    """Record bounds shared by eager and compiled NF planning."""
    statistics["max_selection_rows"] = max(statistics["max_selection_rows"], sum(plan.token_send))
    statistics["max_received_rows"] = max(statistics["max_received_rows"], sum(plan.token_recv))
    statistics["planner_fallbacks"] += int(plan.planner_fallback)
    statistics["moved_entries"] += plan.metrics[1]
    statistics["peak_copies"] = max(statistics["peak_copies"], plan.metrics[2])
    statistics["remote_experts_max"] = max(statistics["remote_experts_max"], sum(plan.weight_recv))
    return plan
