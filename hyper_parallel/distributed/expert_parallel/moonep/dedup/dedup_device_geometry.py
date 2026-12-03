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
"""Compile both ends of a dedup route without downloading its choice records."""

import torch

from ..routing.device_routing_tables import HostControl, expand_segments, route_histogram
from ..routing.placement import RoutingPlacement, select_expert_allocation


def _range(length, device):
    return torch.arange(length, dtype=torch.int32, device=device)


def _prefix(counts, dim=-1):
    return counts.cumsum(dim, dtype=torch.int32) - counts


def _order(keys, bound):
    # A3 ArgSort uses AiCPU for integer keys. All sortable values in the
    # bounded FP32 form are exact integers and include a stable tie-break.
    return torch.argsort(keys.float() if bound <= 2**24 else keys).int()


def _take_masked(mask, length, result_size):
    """Select a known number of true positions, retaining wire order."""
    positions = _range(length, mask.device)
    keys = torch.where(mask, positions - length, positions)
    return _order(keys, length)[..., :result_size]


def _count(mask, dim, bound):
    """Count an exact bounded integer using the device's FP32 reduction."""
    if mask.device.type == "npu" and bound <= 2**24:
        return mask.float().sum(dim).int()
    return mask.sum(dim, dtype=torch.int32)


def _groups(choice, rows, peers, sizes, counts, singletons, length, top_k, group_type, *, keep_slots=False):
    device = choice.device
    total = sum(counts)
    if not total:
        empty = _range(0, device)
        return group_type(choice, rows, empty, empty, empty.reshape(0, top_k), sizes, counts, singletons,
                          empty if keep_slots else None)
    tokens = choice // top_k
    token_keys = peers * (length // top_k) + tokens
    # The wire is already in stable expert order within each peer.
    keys = token_keys.float() if len(sizes) * (length // top_k) <= 2**24 else token_keys
    order = torch.argsort(keys, stable=True).int()
    ordered = token_keys.index_select(0, order)
    first = torch.cat((torch.ones(1, dtype=torch.bool, device=device), ordered[1:] != ordered[:-1]))
    starts = _take_masked(first, choice.numel(), total)
    group = first.cumsum(0, dtype=torch.int32) - 1
    offsets = _range(choice.numel(), device) - starts.index_select(0, group)
    table = torch.full((total * top_k,), -1, dtype=torch.int32, device=device)
    slots = group * top_k + offsets
    ordered_rows = rows.index_select(0, order)
    if device.type == "npu":
        import torch_npu
        torch_npu.npu_scatter_nd_update_(table, slots[:, None], ordered_rows)
    else:
        table.scatter_(0, slots.long(), ordered_rows)
    inverse = _order(order, choice.numel())
    lookup = group.index_select(0, inverse)
    group_tokens = tokens.index_select(0, order.index_select(0, starts))
    member_slots = slots.index_select(0, inverse) if keep_slots else None
    return group_type(choice, rows, group_tokens, lookup,
                      table.reshape(-1, top_k), sizes, counts, singletons, member_slots)


def _edge_intervals(target_start, source_counts, target_counts):
    """Intersect expert quotas in coordinates relative to each source rank."""
    begin = target_start.clamp_min(0)
    end = torch.minimum(source_counts, target_start + target_counts)
    return begin, (end - begin).clamp_min(0)


def _prepare_control(frame, expected, ranks, experts, top_k, rank, replica_capacity,
                     packed_ids=False, selections=None):
    """Use fixed-shape device routing to produce the single control record."""
    header = frame[:, :expected.numel()]
    raw = frame[:, expected.numel():]
    if packed_ids:
        # INT32 is the only collective dtype. The strided byte view decodes
        # up to four expert IDs per transferred word and preserves alignment.
        raw = raw.view(torch.uint8)[:, :selections].int()
    device = frame.device
    length = raw.shape[1]
    positions = _range(length, device)
    tokens = header[:, 7]
    invalid = ((header[:, :7] != expected[:7]).any() | (header[:, 8:13] != expected[8:13]).any()
               | (header[:, 13] != 0).any() | ((tokens < 0) | (tokens > length // top_k)).any())
    valid = ((positions[None] < tokens[:, None] * top_k) & (raw >= 0) & (raw < experts))
    histogram_ids = torch.where(valid, raw + _range(ranks, device)[:, None] * experts, -1)
    counts = route_histogram(histogram_ids, ranks * experts).reshape(ranks, experts)
    allocation, status = select_expert_allocation(counts, replica_capacity, implementation="tensor")
    source_expert_start = _prefix(counts).int()
    rank_expert_start = _prefix(counts, 0).int()
    target_expert_start = _prefix(allocation).int()
    ids = raw.clamp(0, experts - 1)
    keys = torch.where(valid, (ids - experts) * length + positions, positions)
    if packed_ids and experts * length <= 2**24 and (length & (length - 1)) == 0:
        # FP32 represents every key exactly. Power-of-two scaling keeps that
        # precision and uses device vector ops for decoding the expert ID.
        sorted_keys, order = torch.sort(keys.float(), dim=1)
        decoded = torch.floor(sorted_keys * (1.0 / length)) + experts
        sorted_ids = torch.where(sorted_keys < 0, decoded, 0).long()
        order = order.int()
    else:
        order = _order(keys, experts * length)
        sorted_ids = ids.gather(1, order.long()).long()
    sorted_valid = positions < counts.sum(1, dtype=torch.int32)[:, None]
    lengths = allocation[:, rank].int()
    send_shift = target_expert_start.T - rank_expert_start[rank]
    send_begin, send_counts = _edge_intervals(send_shift, counts[rank].int(), allocation.T.int())
    send_starts = source_expert_start[rank] + send_begin
    recv_shift = target_expert_start[:, rank] - rank_expert_start
    recv_begin, recv_counts = _edge_intervals(recv_shift, counts.int(), lengths)
    recv_starts = source_expert_start + recv_begin
    recv_ordinals = recv_begin - recv_shift
    recv_begin = recv_starts.gather(1, sorted_ids)
    recv_end = (recv_starts + recv_counts).gather(1, sorted_ids)
    recv_mask = sorted_valid & (positions >= recv_begin) & (positions < recv_end)

    local_experts = sorted_ids[rank]
    local_ordinal = positions + (rank_expert_start[rank] - source_expert_start[rank]).gather(0, local_experts)
    ends = allocation.cumsum(1, dtype=torch.int32).index_select(0, local_experts)
    destination = _count(local_ordinal[:, None] >= ends, 1, ranks)
    peers = _range(ranks, device)
    inverse = _order(order, length).long()
    # In original choice order a single destination gather serves all peers.
    sent = torch.where(sorted_valid[rank], destination, -1).gather(0, inverse[rank])
    send_original = sent[None] == peers[:, None]
    recv_original = recv_mask.int().gather(1, inverse)
    send_per_token = _count(send_original.reshape(ranks, -1, top_k), 2, top_k)
    recv_per_token = _count(recv_original.reshape(ranks, -1, top_k), 2, top_k)
    matrix = torch.stack((_count(send_counts, 1, length), _count(recv_counts, 1, length),
                          _count(send_per_token > 0, 1, length), _count(recv_per_token > 0, 1, length),
                          _count(send_per_token == 1, 1, length), _count(recv_per_token == 1, 1, length)))
    control = torch.cat((invalid.reshape(1), counts.flatten(), allocation.flatten(), status, matrix.flatten())).int()
    token_group_counts = _count(send_per_token > 0, 0, ranks)
    return control, order, send_starts, send_counts, recv_starts, recv_counts, recv_ordinals, lengths, token_group_counts


def compile_device_geometry(frame, policy, executor, buffers, group_type, plan_type, *, keep_target_slots=True):
    """Build shared source/target geometry and read one small host control record."""
    ranks, experts, top_k, rank = executor.ranks, executor.experts, executor.top_k, executor.rank
    device = frame.device
    length = policy[10] * top_k
    peers = _range(ranks, device)
    expected = torch.tensor(policy, dtype=frame.dtype, device="cpu")
    if device.type != "cpu":
        expected = expected.pin_memory().to(device, non_blocking=True)
    control, order, send_starts, send_counts, recv_starts, recv_counts, recv_ordinals, lengths, token_group_counts = (
        _prepare_control(frame, expected, ranks, experts, top_k, rank, executor.replica_capacity,
                         buffers.packed_ids, length)
    )
    with torch.profiler.record_function("moonep::dedup::route_host_wait"):
        host = HostControl(control, buffers.host).wait()
    parts = host.split((1, ranks * experts, ranks * experts, 7, 6 * ranks))
    invalid_host, host_counts, host_allocation, host_status, host_matrix = parts
    if invalid_host.item() or not host_status[0].item():
        raise ValueError("MoonEP route admission rejected incompatible headers or expert placement")
    send_sizes, recv_sizes, send_groups, recv_groups, send_single, recv_single = (
        tuple(row) for row in host_matrix.view(6, ranks).tolist()
    )

    sizes = torch.tensor((send_sizes, send_groups), dtype=torch.int32, device="cpu")
    if device.type != "cpu":
        sizes = sizes.pin_memory().to(device, non_blocking=True)

    # In expert-sorted wire order each peer/expert edge is a contiguous interval.
    send_total, recv_total = sum(send_sizes), sum(recv_sizes)
    entry_order = order[rank, :send_total].long()
    send_rows = expand_segments(send_starts, send_counts, send_total)
    source_choice = order[rank].gather(0, send_rows)
    source_peer = torch.repeat_interleave(peers, sizes[0], output_size=send_total)

    # Reuse the expanded edge ID for both the source choice and destination
    # row, avoiding a second expansion of the same receive intervals.
    recv_counts = recv_counts.flatten()
    edges = torch.repeat_interleave(_range(ranks * experts, device), recv_counts, output_size=recv_total)
    edge_offsets = _range(recv_total, device) - _prefix(recv_counts).index_select(0, edges)
    target_peer = edges // experts
    target_expert = edges - target_peer * experts
    recv_rows = recv_starts.flatten().index_select(0, edges) + edge_offsets
    target_choice = order.flatten().gather(0, (target_peer * length + recv_rows).long())
    local_ordinal = recv_ordinals.flatten().index_select(0, edges) + edge_offsets
    native_rows = _prefix(lengths).index_select(0, target_expert) + local_ordinal
    home = experts // ranks
    # Home experts occupy one contiguous interval. Rotate that interval to
    # the start, keeping the numerical order of both home and replica rows.
    expert_ids = _range(experts, device)
    first, end = rank * home, (rank + 1) * home
    nf_order = torch.cat((expert_ids[first:end], expert_ids[:first], expert_ids[end:]))
    old_to_home = torch.cat((expert_ids[:first] + home, expert_ids[first:end] - first, expert_ids[end:]))
    nf_starts = _prefix(lengths.index_select(0, nf_order)).index_select(0, old_to_home)
    home_rows = nf_starts.index_select(0, target_expert) + local_ordinal
    source = _groups(source_choice, source_choice, source_peer, send_sizes, send_groups, send_single,
                     length, top_k, group_type)
    target = _groups(target_choice, native_rows, target_peer, recv_sizes, recv_groups, recv_single,
                     length, top_k, group_type, keep_slots=keep_target_slots)
    # Group numbering within each token uses peer order.
    token_count = sum(send_sizes) // top_k
    token_members = torch.full((token_count * top_k,), -1, dtype=torch.int32, device=device)
    group_ids = _range(sum(send_groups), device)
    group_peers = torch.repeat_interleave(peers, sizes[1], output_size=sum(send_groups))
    order = _order(source.tokens * ranks + group_peers, token_count * ranks)
    token_order = source.tokens.gather(0, order.long())
    token_slots = token_order * top_k + group_ids - _prefix(token_group_counts).gather(0, token_order.long())
    if token_slots.numel():
        if device.type == "npu":
            import torch_npu
            torch_npu.npu_scatter_nd_update_(token_members, token_slots[:, None], order)
        else:
            token_members.scatter_(0, token_slots.long(), order)
    placement = RoutingPlacement(host_counts.view(ranks, experts).long(),
                                 host_allocation.view(experts, ranks).long(), host_status.long())
    return plan_type(placement, source, target, home_rows, lengths, token_members.reshape(-1, top_k), top_k,
                     entry_order)
