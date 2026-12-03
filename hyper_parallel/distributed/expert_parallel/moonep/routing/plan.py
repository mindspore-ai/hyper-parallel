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
from hyper_parallel.distributed.expert_parallel.moonep.routing.placement import select_expert_allocation
from .geometry import RouteGeometry, build_geometry


@dataclass(frozen=True, kw_only=True)
class ExecutionPlan:
    """Common W/G placement and routing statistics."""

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

    @property
    def active_experts(self) -> int:
        """Number of home and assigned guest experts in the local weight table."""
        return self.home_count + sum(self.weight_recv)


@dataclass(frozen=True, kw_only=True)
class DenseExecutionPlan(ExecutionPlan):
    """NF token permutations and grouped GEMM boundaries."""

    dispatch_order: torch.Tensor
    unpermute_indices: torch.Tensor
    sort_order: torch.Tensor
    boundaries: torch.Tensor
    group_counts: tuple[int, ...]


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
    ids: torch.Tensor,
    offset: torch.Tensor,
    ends: torch.Tensor,
    entry_order: torch.Tensor,
) -> torch.Tensor:
    """按计算卡、专家、原选择编号排列发送项；例如四项得到[0,2,1,3]。

    Args:
        ids: 设备上的本地展开专家号，绝不搬到CPU排序。
        offset: 偏移量，把本卡的排序位置映射到各专家的全局序号。
        ends: 各专家在各执行卡上的累计行数。
        entry_order: 预先生成的稳定条目排列。

    Returns:
        设备上的发送排列；每个索引指向一个token的一个top-k选择。
    """
    size = ids.numel()
    experts, ranks = ends.shape
    positions = torch.arange(size, device=ids.device)
    # Validation is read back asynchronously. Keep its speculative lookups
    # in bounds so malformed routes still fail at the common control check.
    sorted_ids = ids.index_select(0, entry_order).clamp(0, experts - 1)
    ordinal = positions + offset.index_select(0, sorted_ids)
    destinations = (ordinal[:, None] >= ends.index_select(0, sorted_ids)).sum(1)
    return entry_order.index_select(0, _stable_order(destinations, ranks))


def compile_plan(
    counts: torch.Tensor,
    allocation: torch.Tensor,
    ids: torch.Tensor,
    rank: int,
    *,
    replica_capacity: int | None = None,
    metrics: torch.Tensor | None = None,
    valid_routes: torch.Tensor | None = None,
    entry_order: torch.Tensor | None = None,
    geometry: RouteGeometry | None = None,
) -> DenseExecutionPlan:
    """Compile device geometry, then export only host collective/slicing controls.

    Args:
        counts: Source-rank/expert histogram, retained on the routing device.
        allocation: Expert/destination placement, retained on that same device.
        ids: This rank's original flattened expert choices.
        rank: EP-local source and receiver rank.
        replica_capacity: Maximum remote slots; None permits every remote expert.
        metrics: Device selection status and fallback flag from the bounded allocator.
        valid_routes: Device validity flag from the original counts collective.
        entry_order: Stable local entry permutation prepared during counts communication.
        geometry: Device intervals compiled together with the allocation, if available.

    Returns:
        Device permutations and a small host packet with collective splits
        and expert boundaries.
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
    # Six candidate metrics, fallback, route validity, four peer split
    # tables, expert row counts and home slots.
    controls = [
        score,
        valid.long().reshape(1),
        geometry.peer_rows[rank],
        geometry.peer_rows[:, rank],
        geometry.weight_send,
        geometry.weight_recv,
        geometry.groups,
        geometry.send_ids,
    ]
    pending = HostControl(torch.cat(controls))
    prefix = counts[rank].cumsum(0, dtype=geometry.source_starts.dtype) - counts[rank]
    offset = geometry.source_starts[rank] - prefix
    if entry_order is None:
        entry_order = prepare_entry_order(ids, experts)
    dispatch_order = _entry_order(ids, offset, geometry.target_ends, entry_order)
    unpermute_indices = torch.empty(ids.numel(), dtype=torch.int32, device=device)
    unpermute_indices.scatter_(0, dispatch_order, torch.arange(ids.numel(), dtype=torch.int32, device=device))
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
    ) = header[:8]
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
    offset = 8
    token_send, token_recv, weight_send, weight_recv = (
        header[offset + index * ranks : offset + (index + 1) * ranks] for index in range(4)
    )
    offset += 4 * ranks
    slots_capacity = geometry.active.numel()
    active_count = home_count + sum(weight_recv)
    group_counts = tuple(header[offset : offset + active_count])
    offset += slots_capacity
    send_slots = tuple(header[offset : offset + sum(weight_send)])
    sort_order = expand_segments(starts[:active_count], receive_counts[:, :active_count].T, sum(token_recv))
    return DenseExecutionPlan(
        dispatch_order=dispatch_order,
        unpermute_indices=unpermute_indices,
        sort_order=sort_order,
        boundaries=boundaries[:active_count],
        group_counts=group_counts,
        token_send=token_send,
        token_recv=token_recv,
        weight_send=weight_send,
        weight_recv=weight_recv,
        send_ids=geometry.send_ids[: sum(weight_send)],
        home_count=home_count,
        any_migration=bool(replica_count),
        metrics=allocation_metrics,
        send_slots=send_slots,
        planner_fallback=bool(planner_fallback),
    )


def prepare_plan(
    executor: Any, ids: torch.Tensor, *, graphs: dict
) -> DenseExecutionPlan:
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
    with torch.profiler.record_function("moonep::plan::compile"):
        return compile_plan(
            counts,
            allocation,
            ids,
            executor.rank,
            replica_capacity=executor.replica_capacity,
            metrics=metrics,
            valid_routes=valid,
            entry_order=entry_order,
            geometry=geometry,
        )


def record_collective_plan_statistics(statistics: Any, plan: ExecutionPlan) -> None:
    """Record the same routing bounds for both managed paths."""
    statistics["max_selection_rows"] = max(statistics["max_selection_rows"], sum(plan.token_send))
    statistics["max_received_rows"] = max(statistics["max_received_rows"], sum(plan.token_recv))
    statistics["planner_fallbacks"] += int(plan.planner_fallback)
    statistics["moved_entries"] += plan.metrics[1]
    statistics["peak_copies"] = max(statistics["peak_copies"], plan.metrics[2])
    statistics["remote_experts_max"] = max(statistics["remote_experts_max"], sum(plan.weight_recv))
