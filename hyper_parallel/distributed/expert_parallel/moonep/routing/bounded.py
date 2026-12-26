# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Capacity-constrained placement for managed BF16 and MXFP8, independent of transport."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import torch

from .device_routing_tables import HostControl, expand_segments, gather_route_counts, route_histogram
from .placement import plan_host_placement
from .plan import DenseExecutionPlan, ReplicaPlan, prepare_entry_order


def _pair_peaks(totals, target, limit):
    """Match the busiest owner with the lightest unused peer, at most once per peer.

    Stop when the soft target is reached. Keep the best prefix only, since a
    new replica is useful only if it lowers the global peak. Cuts are measured
    in destination order, so a guest below the owner takes the K64 prefix.
    """
    loads = totals.reshape(8, 2).sum(1).tolist()
    pool = list(range(8))
    moves = []
    peak, best = max(loads), 0
    while pool and peak > target:
        src = max(pool, key=loads.__getitem__)
        if loads[src] < peak:
            break
        pool.remove(src)
        dst = min(pool, key=loads.__getitem__)
        pool.remove(dst)
        expert = 2 * src + int(totals[2 * src + 1] > totals[2 * src])
        rows = int(totals[expert])
        desired = (loads[src] - loads[dst]) // 2
        cut = desired if dst < src else rows - desired
        aligned = ((cut + 32) // 64) * 64
        moved = aligned if dst < src else rows - aligned
        if not 0 < moved < rows or moved >= loads[src] - loads[dst]:
            break
        loads[src] -= moved
        loads[dst] += moved
        moves.append((dst, expert, moved))
        current = max(loads)
        if current < peak:
            peak, best = current, len(moves)
    if peak > limit:
        return None
    allocation = np.zeros((16, 8), dtype=np.int64)
    allocation[np.arange(16), np.arange(16) // 2] = totals
    guests = []
    for dst, expert, moved in moves[:best]:
        allocation[expert, expert // 2] -= moved
        allocation[expert, dst] = moved
        guests.append((dst, expert))
    return allocation, tuple(sorted(guests))


def allocate(counts, factor, target_factor=None):
    """Move only the excess. Prefer one destination per overloaded rank.

    For a fixed source, try to cover the entire excess with one expert and
    one available guest slot. Stable cyclic priorities reduce placement churn.
    Fall back to the exact planner if fragmentation exhausts the two slots.
    """
    totals = counts.sum(0, dtype=np.int64)
    limit = math.ceil(int(totals.sum()) * factor / 8)
    if target_factor is not None:
        target = math.ceil(int(totals.sum()) * target_factor / 8)
        paired = _pair_peaks(totals, target, limit)
        if paired is not None:
            return paired
    home = np.arange(16) // 2
    allocation = np.zeros((16, 8), dtype=np.int64)
    allocation[np.arange(16), home] = totals
    loads = totals.reshape(8, 2).sum(1).tolist()
    slots = [2] * 8
    for src in sorted(range(8), key=lambda r: -loads[r]):
        while loads[src] > limit:
            excess = loads[src] - limit
            expert = max((2 * src, 2 * src + 1), key=lambda e: allocation[e, src])
            need = min(excess, int(allocation[expert, src]))
            candidates = [(src + i) % 8 for i in range(1, 8)]
            targets = [d for d in candidates if slots[d] and loads[d] < limit]
            if not targets:
                allocation = plan_host_placement(torch.from_numpy(counts.astype(np.int64)), 2).allocation.numpy()
                break
            dst = max(targets, key=lambda d: min(need, limit - loads[d]))
            moved = min(need, limit - loads[dst])
            allocation[expert, src] -= moved
            allocation[expert, dst] += moved
            loads[src] -= moved
            loads[dst] += moved
            slots[dst] -= 1
        else:
            continue
        break
    guests = (allocation > 0) & (home[:, None] != np.arange(8))
    if (allocation.sum(0).max() > limit or guests.sum(0).max() > 2 or (allocation < 0).any()
            or not np.array_equal(allocation.sum(1), totals)):
        raise RuntimeError("No valid bounded MoonEP placement")
    return allocation, tuple(zip(*np.nonzero(guests.T)))


def upload(array, device):
    tensor = torch.from_numpy(array)
    return tensor if device.type == "cpu" else tensor.pin_memory().to(device, non_blocking=True)


def replica_plan(guests, rank, device, ranks=8, home=2, *, local_slots=None):
    send, recv, slots = [0] * ranks, [0] * ranks, []
    for dst, expert in guests:
        if expert // home == rank:
            send[dst] += 1
            slots.append(int(expert % home))
        if dst == rank:
            recv[expert // home] += 1
    # A contiguous run (including zero or one send) can borrow immutable
    # topology indices. Repeated or reordered sends must retain wire order.
    start = slots[0] if slots else 0
    if local_slots is not None and all(slot == start + i for i, slot in enumerate(slots)):
        send_ids = local_slots.narrow(0, start, len(slots))
    else:
        send_ids = upload(np.asarray(slots, dtype=np.int64), device)
    return ReplicaPlan(weight_send=send, weight_recv=recv, home_count=home, send_slots=tuple(slots),
                       send_ids=send_ids, any_migration=bool(guests), guest_sources=guests)


def _submit_packet(executor, ids, published=None, *, native=False):
    """One vote before token allocation. Invalid inputs fail uniformly on all ranks."""
    labels = ids.float()
    ordered = labels.sort(dim=1).values
    invalid = (ordered[:, 1:] == ordered[:, :-1]).any()
    extent = ids.numel() if ids.shape[0] <= executor.device_route_token_bound else -1
    if native:
        # Build the native header once locally instead of repacking every
        # source after the collective. The two reserved fields stay zero.
        experts = executor.experts
        hist = torch.histc(labels.flatten(), bins=experts, min=-0.5, max=experts - 0.5).int()
        header = hist.new_zeros(3)
        header[1:2].fill_(ids.shape[0] if extent >= 0 else -1).masked_fill_(invalid, -1)
        packet = torch.cat((header, hist))
    else:
        hist = route_histogram(labels.flatten(), getattr(executor, "experts", 16))
        packet = torch.cat((hist, hist.new_full((1,), extent).masked_fill(invalid, -1))).int()
    if published is not None:
        # All ranks have written their local bank before the vote can complete.
        torch.npu.current_stream(ids.device).wait_event(published)
    return gather_route_counts(packet, getattr(executor, "ranks", 8),
                               getattr(executor, "route_group", executor.group), async_op=True)


def gather_packet(executor, ids):
    rows, work = _submit_packet(executor, ids)
    if work is not None:
        work.wait()
    return rows


def current_counts(executor, ids):
    rows = gather_packet(executor, ids)
    pending = HostControl(rows)
    order = prepare_entry_order(ids.flatten(), 16)
    host = pending.wait().numpy()
    if (host[:, -1] < 0).any() or not np.array_equal(host[:, :16].sum(1), host[:, -1]):
        raise RuntimeError("Invalid bounded MoonEP Top-K IDs or source token bound")
    return host[:, :16], order


def bind_current(replica, rank, ids, order, counts, allocation, mega):
    """Intersect source and destination intervals in logical expert order."""
    src_end = counts.cumsum(0)
    src_start = src_end - counts
    dst_end = allocation.cumsum(1)
    physical = np.zeros((16, 8), dtype=np.int64)
    experts = np.arange(16)
    physical[experts, experts // 2] = 4 * (experts // 2) + experts % 2
    next_slot = [2] * 8
    for dst, expert in replica.guest_sources:
        physical[expert, dst] = 4 * dst + next_slot[dst]
        next_slot[dst] += 1
    if replica.any_migration:
        # A source usually sends all local rows of an expert to the same slot.
        # A 16-entry lookup then suffices, even if other ranks split that expert.
        begin, end = src_start[rank], src_end[rank]
        first = (begin[:, None] >= dst_end).sum(1).clip(max=7)
        if np.all(end <= dst_end[experts, first]):
            mapping = upload(physical[experts, first].astype(np.int32), ids.device)
            virtual = mapping.index_select(0, ids.flatten().long()).view_as(ids)
        else:
            local = counts[rank]
            offset = begin - (local.cumsum() - local)
            control = np.column_stack((offset, dst_end, physical))
            virtual, _ = render_ids(ids, order, torch.from_numpy(control.ravel()), 8, 16)
            virtual = virtual.view_as(ids)
    else:
        virtual = (ids + 2 * (ids // 2)).int()
    if mega is not None:
        return mega.bind_physical_ids(replica, virtual)

    overlap = np.minimum(src_end[:, :, None], dst_end)
    overlap -= np.maximum(src_start[:, :, None], dst_end - allocation)
    overlap.clip(0, None, out=overlap)
    table = np.zeros((8, 32), dtype=np.int64)
    used = allocation > 0
    table[:, physical[used]] = overlap[:, used]
    dispatch = prepare_entry_order(virtual.flatten(), 32) if replica.any_migration else order
    return bind_tokens(replica, rank, virtual, upload(table, ids.device), table, dispatch)


def render_ids(ids, order, packed, ranks, experts):
    """Keep the per-token mapping on device for both host and device plans."""
    control_size = experts * (1 + 2 * ranks)
    if packed.device.type == "cpu" and ids.device.type != "cpu":
        packed = packed.pin_memory().to(ids.device, non_blocking=True)
    controls_device, send_ids = packed.split((control_size, packed.numel() - control_size))
    controls_device = controls_device.view(experts, 1 + 2 * ranks).long()

    sorted_ids = ids.reshape(-1).index_select(0, order).long()
    source = controls_device.index_select(0, sorted_ids)
    ordinal = torch.arange(order.numel(), device=ids.device) + source[:, 0]
    peer = (ordinal[:, None] >= source[:, 1:ranks + 1]).sum(1)
    physical_ids = source[:, ranks + 1:].gather(1, peer[:, None]).squeeze(1)
    virtual = torch.empty_like(order, dtype=torch.int32)
    virtual.scatter_(0, order, physical_ids.int())

    return virtual, send_ids


def bind_tokens(replica: ReplicaPlan, rank, physical, counts, host, dispatch_order):
    """Wire order is (source, physical slot). Grouped GEMM consumes (slot, source)."""
    ranks = host.shape[0]
    width = host.shape[1] // ranks
    active = replica.active_experts
    by_peer = host.reshape(ranks, ranks, width).sum(2)
    send = by_peer[rank].tolist()
    recv = by_peer[:, rank].tolist()
    column = counts.reshape(ranks, ranks, width)[:, rank, :active].contiguous()
    sizes = column.flatten()
    starts = (sizes.cumsum(0) - sizes).view(ranks, active)
    sort_order = expand_segments(starts.T, column.T, sum(recv))
    unpermute = torch.empty(physical.numel(), device=physical.device, dtype=torch.int32)
    unpermute.scatter_(0, dispatch_order, torch.arange(physical.numel(), device=physical.device, dtype=torch.int32))
    return DenseExecutionPlan(
        **vars(replica), token_send=send, token_recv=recv, dispatch_order=dispatch_order,
        unpermute_indices=unpermute, sort_order=sort_order, boundaries=column.sum(0).cumsum(0),
        group_counts=tuple(host.reshape(ranks, ranks, width)[:, rank, :active].sum(0).tolist()),
    )


def compact_k64(counts, copies, quotas, factor):
    """Validate the host vote and match the device's compact guest order."""
    ranks, experts = counts.shape
    if copies[0, 0] == -2:
        raise RuntimeError("MoonEP found no K64 placement within the receive and replica slot limits")
    home = experts // ranks
    width = home + copies.shape[1]
    loads = quotas.reshape(ranks, ranks, width)
    active = loads[:, :, home:].any(axis=0)
    owners = copies // home
    invalid = (copies < 0) | (copies >= experts) | (owners == np.arange(ranks)[:, None])
    if (invalid & ((copies != -1) | active)).any():
        raise RuntimeError("Invalid K64 guest ID or occupied empty slot")

    table = np.zeros_like(loads, dtype=np.int64)
    table[:, :, :home] = loads[:, :, :home]
    recovered = np.array(loads[:, :, :home], dtype=np.int64, order="C").reshape(ranks, experts)
    guests = []
    # Iterate only over live edges. Group by destination and order by expert
    # so HCCL receives the same compact slots as the device permutation.
    dst, slot = np.nonzero(active)
    last_dst = -1
    for target, expert, source_slot in sorted(zip(dst.tolist(), copies[dst, slot].tolist(), slot.tolist())):
        if target != last_dst:
            last_dst, next_slot = target, home
        column = loads[:, target, home + source_slot]
        table[:, target, next_slot] = column
        recovered[:, expert] += column
        guests.append((target, expert))
        next_slot += 1
    limit = math.ceil(int(counts.sum()) * factor / ranks)
    if ((quotas < 0).any() or not np.array_equal(recovered, counts)
            or table.sum((0, 2)).max() > limit):
        raise RuntimeError("K64 placement violates expert conservation or receive limit")
    return tuple(guests), table.reshape(ranks, -1)


def _plan_k64(executor, ids, planner, published=None):
    """Overlap the local stable sort with the same EP vote on both backends."""
    native = getattr(planner, "plan_vote", None)
    packet, work = _submit_packet(executor, ids, published, native=native is not None)
    # Source order depends only on local choices, so sort while HCCL gathers.
    order = prepare_entry_order(ids.flatten(), executor.experts)
    if work is not None:
        work.wait()
    if native is not None:
        result, valid = native(packet, executor.rank)
        counts = packet[:, 3:]
    else:
        counts, extent = packet[:, :-1], packet[:, -1]
        valid = ((extent >= 0) & (counts.sum(1) == extent)).all()
        result = planner.plan(counts.masked_fill(~valid, 0), executor.rank)
    costs = getattr(executor, "replica_cost_rows", ())
    if any(costs) and not getattr(executor, "readiness_planner", False):
        result = result.price_replicas(counts.masked_fill(~valid, 0), home=executor.home_count,
                                       percent=planner.route.receive_percent, costs=costs)
    return packet, result, valid, order


def current_k64(executor, ids, planner, home, priority):
    """Render MegaMoE physical IDs while the host receives the HCCL weight splits."""
    packet, result, valid, order = _plan_k64(executor, ids, planner)
    copies, quotas = result.copies_by_rank, result.dispatch_counts
    links = getattr(executor, "replica_links", None)
    # A link reassignment changes the host splits. Otherwise the CPU can
    # compact the original quotas concurrently with the device permutation.
    if links is not None:
        copies, quotas = device_slots(copies, quotas, links=links)
    pending = HostControl(torch.cat((packet, copies, quotas), dim=1))
    if links is None:
        copies, quotas = device_slots(copies, quotas)
    # Never index past the last slot while a rejected vote is in flight.
    # The unmodified packet is checked below before any collective is issued.
    row = quotas[executor.rank]
    usable = valid & (row.sum() == ids.numel()) & (row >= 0).all()
    row = row.masked_fill(~usable, 0)
    row[0].add_((~usable).int() * ids.numel())
    physical = device_ids(
        ids, copies, row, home, priority, order, gather=getattr(executor, "gather_physical_ids", False),
    )
    host = pending.wait().numpy()
    n = executor.experts
    start = packet.shape[1]
    end = start + executor.replica_capacity
    if start == n + 3:
        counts = host[:, 3:start]
        extent = host[:, 1].astype(np.int64) * executor.top_k
    else:
        counts, extent = host[:, :n], host[:, n]
    if (extent < 0).any() or not np.array_equal(counts.sum(1), extent):
        raise RuntimeError("Invalid bounded MoonEP Top-K IDs or source token bound")
    guests, table = compact_k64(counts, host[:, start:end], host[:, end:], executor.device_route_receive_factor)
    # This is the same compact layout used to generate the physical IDs.
    # BF16 can compile Push offsets directly from it while HCCL uses the host copy.
    return guests, physical, table, quotas


def device_slots(copies, quotas, rank=None, links=None):
    """Select the same guest permutation for a full HCCL table or a single peer row."""
    ranks, guests = copies.shape
    width = quotas.shape[1] // ranks
    home = width - guests
    experts = ranks * home
    loads = quotas.view(ranks, ranks, width)
    active = loads[:, :, home:].sum(0, dtype=torch.int32) > 0
    keys = torch.where(active, copies, experts)
    sorted_keys, permutation = keys.sort(dim=1)
    slots = torch.where(sorted_keys == experts, -1, sorted_keys)
    if rank is None:
        row = loads
        permutation = permutation.expand(ranks, -1, -1)
    else:
        row = loads[rank]
    guest = row[..., home:].gather(-1, permutation)
    if links is not None:
        receivers = links.select(slots, quotas)
        slots = slots.index_select(0, receivers)
        guest = guest.index_select(-2, receivers)
    if rank is None:
        # Preserve the unsuccessful-search marker through guest compaction.
        slots = slots.masked_fill(copies[0, 0] == -2, -2)
    return slots, torch.cat((row[..., :home], guest), dim=-1).flatten(-2)


def device_slot_priority(device, ranks=8, home=2, guests=2):
    """Break ties once per topology, home before guests in destination order."""
    width = home + guests
    size = ranks * width
    positions = torch.arange(size, dtype=torch.int32, device=device)
    return (positions % width >= home).int() * size + positions


def device_ids(ids, slots, counts, home, priority, order=None, *, gather=False):
    """Map original token choices directly to home / compact guest slots."""
    logical = torch.cat((home, slots), dim=1).flatten()
    # Keep home before guests for the same expert. Empty slots have zero quota.
    span = 2 * priority.numel()
    if span * home.numel() <= 2**24:
        sequence = (logical * span + priority).float().argsort()
    else:
        sequence = (logical.long() * span + priority).argsort()
    # The upper bound skips all empty slots, including adjacent zero quotas.
    ends = counts.index_select(0, sequence).cumsum(0, dtype=torch.int32)
    if ids.numel() >= 16384:
        # Count every upper bound at its endpoint, including repeated ends
        # from empty slots. The sentinel absorbs all trailing empty quotas.
        jumps = ends.new_zeros(ids.numel() + 1)
        jumps.scatter_add_(0, ends.long(), torch.ones_like(ends))
        segment = jumps[:-1].cumsum(0, dtype=torch.int32)
    else:
        positions = torch.arange(ids.numel(), dtype=torch.int32, device=ids.device)
        segment = torch.searchsorted(ends, positions, right=True, out_int32=True)
    labels = sequence.int().index_select(0, segment)
    if order is None:
        order = prepare_entry_order(ids.flatten(), home.numel())
    if gather and order.numel() <= 2**24:
        # Order is a permutation of entry positions. Float32 sorting is exact in
        # this range. The inverse gathers the same labels as the unique scatter.
        inverse = order.float().argsort().int()
        return labels.index_select(0, inverse).view_as(ids)
    return torch.empty_like(labels).scatter_(0, order, labels).view_as(ids)


def device_k64(executor, ids, planner, published=None):
    """All ranks submit the same current-step histogram, without a host fence."""
    _, result, valid, order = _plan_k64(executor, ids, planner, published)
    # Full-slot placement has a provable rounding envelope. Only tighter
    # configurations need an early status read before remote weight access.
    if planner.requires_status_check(ids.numel()) and result.status.item():
        raise RuntimeError("MoonEP found no K64 placement within the receive and replica slot limits")
    slots, row = device_slots(result.copies_by_rank, result.dispatch_counts, executor.rank,
                              getattr(executor, "replica_links", None))
    row[0].add_((~valid).int() * ids.numel())
    return slots, row, valid, order


def manifest_plan(rows, rank, home, routing=None, partner=None):
    """Build weight splits and final EFS destinations from independent EP placements."""
    ranks = len(rows)

    def decode(table):
        guests = []
        if len(table) != ranks:
            raise RuntimeError("Invalid MoonEP manifest topology")
        for dst, row in enumerate(table):
            last = -1
            for index, expert in enumerate(row):
                if expert == -1:
                    continue
                if (not last < expert < ranks * home or expert // home == dst
                        or (index and row[index - 1] == -1)):
                    raise RuntimeError("Invalid MoonEP peer manifest")
                guests.append((dst, expert))
                last = expert
        return tuple(guests)

    plan = replica_plan(decode(rows), rank, torch.device("cpu"), ranks, home)
    if routing is None:
        return plan
    peer = [[] for _ in rows]
    for dst, expert in decode(partner):
        if expert // home == rank:
            peer[dst].append(expert % home)
    destinations = routing.receive_rows(plan.weight_send, plan.send_slots, tuple(map(tuple, peer)))
    return replace(plan, direct_gradient_receive_rows=destinations)
