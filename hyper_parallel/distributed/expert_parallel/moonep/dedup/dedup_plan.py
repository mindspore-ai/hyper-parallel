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
"""One route record exchange for complete peer/token grouping."""
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.distributed as dist

from .dedup_device_geometry import _order, _prefix, _take_masked, compile_device_geometry
from ..routing.device_routing_tables import expand_segments, inverse_permutation
from ..routing.placement import plan_host_placement
from .dedup_transport import GroupPlan, GroupedTokenRoute, MixedReturn, PacketRows, TokenDedup

_HEADER = 16
_MAGIC = 0x4D455031
_MAX_SELECTIONS = 2**20


def route_capacity(value, top_k, ranks):
    """Check frame and index sizes before any collective."""
    if (isinstance(value, bool) or not isinstance(value, int) or value < 1
            or value * top_k > _MAX_SELECTIONS or ranks * value * top_k * top_k >= 2**31):
        raise ValueError("token_dedup requires a valid max_route_tokens_per_rank")
    return value


@dataclass(frozen=True)
class RouteFrameBuffers:
    """Reusable planning storage. No retained execution borrows from these buffers."""

    frame: torch.Tensor
    gathered: torch.Tensor
    host: torch.Tensor | None
    packed_ids: bool = False

    @classmethod
    def allocate(cls, capacity, top_k, ranks, device, experts=None):
        packed = device.type == "npu" and experts is not None and experts <= 256
        selections = capacity * top_k
        words = (selections + 3) // 4 if packed else selections
        frame = torch.empty(_HEADER + words, dtype=torch.int32, device=device)
        gathered = frame[None] if ranks == 1 else frame.new_empty((ranks, frame.numel()))
        host = (torch.empty(8 + ranks * (2 * experts + 6), dtype=torch.int32, device="cpu", pin_memory=True)
                if device.type != "cpu" and experts is not None else None)
        return cls(frame, gathered, host, packed)


def _upload(values, device):
    lengths = [value.size for value in values]
    packet = torch.from_numpy(np.concatenate(
        [value.reshape(-1) for value in values], dtype=np.int32, casting="unsafe"
    ))
    if device.type != "cpu":
        packet = packet.pin_memory().to(device, non_blocking=True)
    return tuple(part.view(value.shape) for part, value in zip(packet.split(lengths), values))


def _offsets(counts, axis=0):
    return counts.cumsum(axis=axis) - counts


@dataclass(frozen=True)
class PeerGroups:
    """Backend-independent peer-major choice rows and unique token groups."""

    choices: np.ndarray
    rows: np.ndarray
    tokens: np.ndarray
    lookup: np.ndarray
    members: np.ndarray
    selection_counts: tuple
    group_counts: tuple
    singleton_counts: tuple = ()
    member_slots: np.ndarray | torch.Tensor | None = None

    def on(self, device):
        """Keep device geometry in place. Convert host oracle indices together."""
        if isinstance(self.choices, torch.Tensor):
            return self
        arrays = (self.choices, self.rows, self.tokens, self.lookup, self.members)
        if self.member_slots is not None:
            arrays += (self.member_slots,)
        values = _upload(arrays, device)
        return PeerGroups(*values[:5], self.selection_counts, self.group_counts,
                          self.singleton_counts, values[-1] if self.member_slots is not None else None)


def _groups(choices_by_peer, rows_by_peer, top_k, *, keep_slots=False):
    """Number groups by original token and members by stable expert wire order."""
    choices, rows, tokens, lookup, members = [], [], [], [], []
    selection_counts, group_counts, slots = [], [], []
    group_offset = 0
    for choice, row in zip(choices_by_peer, rows_by_peer):
        token = choice // top_k
        positions = np.argsort(token, kind="stable")
        ordered = token[positions]
        starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]]) if choice.size else np.empty(0, dtype=np.int32)
        unique = ordered[starts]
        counts = np.diff(np.r_[starts, choice.size])
        inverse = np.empty(choice.shape, dtype=np.int32)
        ordinal = np.empty_like(inverse)
        inverse[positions] = np.repeat(np.arange(unique.size, dtype=np.int32), counts)
        ordinal[positions] = np.arange(choice.size) - np.repeat(starts, counts)
        table = np.full((unique.size, top_k), -1, dtype=np.int32)
        table[inverse, ordinal] = row
        choices.append(choice)
        rows.append(row)
        tokens.append(unique)
        lookup.append(inverse + group_offset)
        if keep_slots:
            slots.append((inverse + group_offset) * top_k + ordinal)
        members.append(table)
        selection_counts.append(choice.size)
        group_counts.append(unique.size)
        group_offset += unique.size
    return PeerGroups(*(np.concatenate(value) for value in (choices, rows, tokens, lookup, members)),
                      tuple(selection_counts), tuple(group_counts),
                      tuple(int(((value >= 0).sum(1) == 1).sum()) for value in members),
                      np.concatenate(slots) if keep_slots else None)


@dataclass(frozen=True)
class FullDedupPlan:
    """One invocation's placement and host coordinates before backend lowering."""

    placement: object
    source: PeerGroups
    target: PeerGroups
    home_rows: np.ndarray
    expert_lengths: np.ndarray
    token_groups: np.ndarray
    top_k: int
    entry_order: np.ndarray | torch.Tensor

    def native(self, scores, width, receive_geometry, boundaries):
        """Create native descriptors from the shared choice and group coordinates."""
        source = self.source.on(scores.device)
        target = self.target.on(scores.device)
        token_groups = _tensor(self.token_groups, scores.device)
        lengths = tuple(b - a for a, b in zip((0, *boundaries[:-1]), boundaries))
        rows = torch.arange(sum(lengths), dtype=torch.int32, device=scores.device)
        lengths_cpu = torch.tensor(lengths, dtype=torch.int32, device="cpu")
        experts = torch.repeat_interleave(
            torch.arange(len(lengths), dtype=torch.int32, device=scores.device),
            lengths_cpu.to(scores.device, non_blocking=True), output_size=sum(lengths),
        )
        starts = (_prefix(lengths_cpu)).to(scores.device, non_blocking=True)
        slots = torch.stack((experts, (rows - starts.index_select(0, experts)) // 128), 1)
        choice_groups = inverse_permutation(source.choices).view(-1, self.top_k)
        singleton_choices = torch.where(_singletons(source), source.members[:, 0], -1)
        singleton_slots = torch.cat((singleton_choices, singleton_choices.new_full((1,), -1))).index_select(
            0, torch.where(token_groups >= 0, token_groups, singleton_choices.numel()).flatten(),
        ).view_as(token_groups)
        transport = GroupedTokenRoute(
            source.tokens, source.group_counts, target.group_counts,
            source.choices // self.top_k, source.selection_counts, target.selection_counts, source.choices,
            token_groups, choice_groups, width, torch.ones_like(token_groups, dtype=torch.float32), singleton_slots,
        )
        return GroupPlan(transport, source.members, source.choices[:, None].contiguous(),
                         target.members, target.rows[:, None].contiguous(), slots, scores.dtype == torch.bfloat16,
                         receive_geometry(boundaries, scores.device))

    def collective(self, hidden, scores, group):
        """Lower the shared device coordinates into peer-local NF packets."""
        device = hidden.device
        source, target = self.source.on(device), self.target.on(device)
        home_rows, token_groups = _tensor(self.home_rows, device), _tensor(self.token_groups, device)
        width = hidden.shape[-1]
        lanes = max(1, scores.element_size() // hidden.element_size())
        source_splits, _, _, source_pack = _packet(
            source, width, lanes, source.tokens, scalar_rows=source.choices,
        )
        target_splits, target_vectors, score_elements, _ = _packet(target, width, lanes, pack=False)
        source_inverse, target_inverse = inverse_permutation(source.choices), inverse_permutation(home_rows)
        # Each real choice already owns a unique flat member slot. Populate
        # home order directly and avoid reading the same sentinel for every hole.
        target_members = torch.full_like(target.members, -1)
        _write(target_members.flatten(), target.member_slots, home_rows)
        score_slots = target.member_slots.index_select(0, target_inverse)
        bc_send, _, _, target_pack = _packet(
            replace(target, group_counts=target.selection_counts), width, lanes, home_rows,
            scalar_rows=home_rows,
        )
        bc_recv, bcrows, choice_elements, _ = _packet(
            replace(source, group_counts=source.selection_counts), width, lanes, pack=False,
        )
        choice_elements = choice_elements.reshape(-1, lanes).index_select(0, source_inverse)
        forward_score_elements = score_elements.reshape(-1, lanes).index_select(0, target_inverse)
        if width % lanes == 0:
            choice_elements = choice_elements[:, 0] // lanes
            forward_score_elements = forward_score_elements[:, 0] // lanes
        lookup = target.lookup.index_select(0, target_inverse)
        scales = torch.ones((max(target.choices.numel(), token_groups.shape[0]), self.top_k),
                           dtype=torch.float32, device=device)
        mixed_return = None
        if hidden.dtype == torch.bfloat16 and scores.dtype == torch.float32 and width % 2 == 0:
            send_splits, _, _, target_one, target_other = _mixed_packet(target, receive=False)
            recv_splits, received_single, received_partial, source_one, source_other = _mixed_packet(source)
            partial_members = target_members.index_select(0, target_other).flatten()
            score_slots_multi = _take_masked(
                partial_members >= 0, partial_members.numel(), target.choices.numel() - target_one.numel(),
            )
            expert_multi_rows = partial_members.gather(0, score_slots_multi.long())
            compact_members = torch.full_like(partial_members, -1)
            _write(compact_members, score_slots_multi,
                   torch.arange(expert_multi_rows.numel(), dtype=torch.int32, device=device))
            recv_order = inverse_permutation(torch.cat((source_one, source_other)))
            member_count = recv_order.numel()
            member_indices = torch.where(token_groups >= 0, token_groups, member_count).flatten().long()
            combined_members = torch.cat((recv_order, recv_order.new_full((1,), -1))).gather(0, member_indices)
            weight_slots = recv_order.new_full((member_count + 1,), -1)
            _write(weight_slots, source_one, source.members[:, 0].index_select(0, source_one))
            combined_weights = weight_slots.gather(0, member_indices)
            mixed_return = MixedReturn(
                send_splits, recv_splits, target_members[:, 0].index_select(0, target_one),
                expert_multi_rows, compact_members.view(-1, self.top_k), score_slots_multi,
                target.singleton_counts, received_single, received_partial, combined_members, combined_weights,
            )
        return TokenDedup(
            forward_tokens=source.tokens, forward_send=source.group_counts, forward_recv=target.group_counts,
            receive_lookup=lookup, backward_tokens=source.choices // self.top_k, backward_send=source.selection_counts,
            backward_recv=target.selection_counts, backward_lookup=target_inverse, backward_choice_order=home_rows,
            source_choices=source.choices,
            width=width, score_lanes=lanes, group=group, target_hidden_rows=target_vectors.index_select(0, lookup),
            target_score_elements=forward_score_elements.flatten(),
            source_split_rows=source_splits, target_split_rows=target_splits, source_packet=source_pack,
            backward_source_vector_rows=bcrows, backward_source_score_elements=choice_elements.reshape(-1),
            backward_source_split_rows=bc_recv, backward_target_split_rows=bc_send, backward_packet=target_pack,
            forward_target_members=target_members.reshape(-1), forward_source_members=token_groups.reshape(-1),
            backward_source_members=source_inverse, reduction_scales=scales, top_k=self.top_k,
            score_slots=score_slots, mixed_return=mixed_return,
        )


def _tensor(value, device):
    """Upload the CPU oracle's indices or return an already device-resident table."""
    if isinstance(value, torch.Tensor):
        return value
    return _upload((value,), device)[0]


def _write(output, rows, values):
    if rows.numel():
        if output.device.type == "npu":
            import torch_npu
            torch_npu.npu_scatter_nd_update_(output, rows[:, None], values)
        else:
            output.index_copy_(0, rows.long(), values)


def _packet_metadata(rows, device):
    """Transfer just the peer sizes used by several segment expansions."""
    table = torch.from_numpy(np.asarray(rows, dtype=np.int32))
    return table if device.type == "cpu" else table.pin_memory().to(device, non_blocking=True)


def _singletons(groups):
    # The source and target grouping builders fill a nonempty prefix in
    # every row. The first member beyond the prefix is always -1.
    return groups.members[:, 1] < 0 if groups.members.shape[1] > 1 else groups.members[:, 0] >= 0


def _mixed_packet(groups, *, receive=True):
    """Split each peer segment into singleton and FP32 carrier regions."""
    device = groups.tokens.device
    counts, singletons = groups.group_counts, groups.singleton_counts
    splits = tuple(count * 2 - single for count, single in zip(counts, singletons))
    groups_total, singles_total = sum(counts), sum(singletons)
    one = _singletons(groups)
    single_rows = partial_rows = None
    if receive:
        partials = tuple(split - single for split, single in zip(splits, singletons))
        single_counts, partial_counts, starts = _packet_metadata(
            (singletons, partials, _offsets(np.array(splits))), device,
        )
        single_rows = expand_segments(starts, single_counts, singles_total).int()
        partial_rows = expand_segments(starts + single_counts, partial_counts, sum(partials)).int()
    indices = torch.arange(groups_total, dtype=torch.int32, device=device)
    order = _order(torch.where(one, indices - groups_total, indices), groups_total)
    return splits, single_rows, partial_rows, order[:singles_total], order[singles_total:]


def _packet(groups, width, lanes, tokens=None, *, scalar_rows=None, pack=True):
    """Use exact physical packet rows and one sentinel scalar for each peer's padding."""
    device = groups.tokens.device
    size_total = groups.choices.numel()
    vector_count = sum(groups.group_counts)
    tail_counts = tuple((size * lanes + width - 1) // width for size in groups.selection_counts)
    splits = tuple(vector + tail for vector, tail in zip(groups.group_counts, tail_counts))
    vector_counts, scalar_counts, starts, tails = _packet_metadata(
        (groups.group_counts, tuple(size * lanes for size in groups.selection_counts),
         _offsets(np.array(splits)), tail_counts), device,
    )
    vector_rows = expand_segments(starts, vector_counts, vector_count).int()
    score_elements = expand_segments((starts + vector_counts) * width, scalar_counts, size_total * lanes).int()
    if not pack:
        return splits, vector_rows, score_elements, None
    tail_rows = expand_segments(starts + vector_counts, tails, sum(tail_counts)).int()
    scalar_offsets = expand_segments(_prefix(tails) * width, scalar_counts, size_total * lanes).int()
    scalar_lookup = torch.full((sum(tail_counts) * width,), size_total * lanes, dtype=torch.int32, device=device)
    scalar_ids = (torch.arange(size_total * lanes, dtype=torch.int32, device=device)
                  if scalar_rows is None else
                  (scalar_rows[:, None] * lanes + torch.arange(lanes, dtype=torch.int32, device=device)).flatten())
    _write(scalar_lookup, scalar_offsets, scalar_ids)
    vector_input = torch.zeros(sum(splits), dtype=torch.int32, device=device)
    token_ids = torch.arange(vector_count, dtype=torch.int32, device=device) if tokens is None else tokens
    _write(vector_input, vector_rows, token_ids)
    return splits, vector_rows, score_elements, PacketRows(vector_input, scalar_lookup, tail_rows)


def build_full_dedup(ids_by_rank, experts, top_k, rank, replica_capacity, *, keep_target_slots=True):
    """Compile host placement and this rank's incident edges from identical ordered IDs."""
    counts = np.stack([np.bincount(ids, minlength=experts) for ids in ids_by_rank])
    placement = plan_host_placement(torch.from_numpy(counts), replica_capacity)
    allocation = placement.allocation.numpy()
    ranks = len(ids_by_rank)
    source_start = _offsets(counts)
    target_start = _offsets(allocation, 1)
    source_rows = _offsets(counts, 1)
    target_rows = _offsets(allocation)
    local_order = np.argsort(ids_by_rank[rank], kind="stable")
    outgoing, outgoing_rows, incoming, incoming_rows, nf_rows = [], [], [], [], []
    home = experts // ranks
    home_ids = np.arange(rank * home, (rank + 1) * home)
    remote_ids = np.flatnonzero(allocation[:, rank])
    active = np.concatenate((home_ids, remote_ids[remote_ids // home != rank]))
    nf_start = np.zeros(experts, dtype=np.int64)
    nf_start[active] = _offsets(allocation[active, rank])

    def edge(source, peer):
        begin = np.maximum(source_start[source], target_start[:, peer])
        end = np.minimum(source_start[source] + counts[source], target_start[:, peer] + allocation[:, peer])
        extent = np.maximum(end - begin, 0)
        expert = np.repeat(np.arange(experts), extent)
        ordinal = np.arange(expert.size) - np.repeat(_offsets(extent), extent) + begin[expert]
        source_row = source_rows[source, expert] + ordinal - source_start[source, expert]
        target_row = ordinal - target_start[expert, peer]
        return source_row, target_rows[expert, peer] + target_row, nf_start[expert] + target_row

    for peer in range(ranks):
        send, _, _ = edge(rank, peer)
        outgoing.append(local_order[send])
        outgoing_rows.append(outgoing[-1])
        recv, wire_rows, home_rows = edge(peer, rank)
        peer_order = local_order if peer == rank else np.argsort(ids_by_rank[peer], kind="stable")
        incoming.append(peer_order[recv])
        incoming_rows.append(wire_rows)
        nf_rows.append(home_rows)
    source = _groups(outgoing, outgoing_rows, top_k)
    target = _groups(incoming, incoming_rows, top_k, keep_slots=keep_target_slots)
    token_groups = np.full((local_order.size // top_k, top_k), -1, dtype=np.int32)
    starts = _offsets(np.bincount(source.tokens, minlength=token_groups.shape[0]))
    token_order = np.argsort(source.tokens, kind="stable")
    token_groups[source.tokens[token_order], np.arange(token_order.size) - starts[source.tokens[token_order]]] = token_order
    if sum(source.selection_counts) != local_order.size or any(
        not 0 <= unique <= size <= top_k * unique
        for peers in (source, target) for size, unique in zip(peers.selection_counts, peers.group_counts)
    ):
        raise ValueError("complete dedup does not preserve the admitted choices")
    return FullDedupPlan(placement, source, target, np.concatenate(nf_rows),
                         allocation[:, rank], token_groups, top_k, local_order)


def admit_full_dedup(executor, key, hidden, ids, scores, *, invalid=False, buffers=None,
                     prefetch_home_layout=None, keep_target_slots=True):
    """Exchange a fixed INT32 frame and consume exactly one host snapshot."""
    top_k = executor.top_k
    capacity = route_capacity(executor.max_route_tokens_per_rank, top_k, executor.ranks)
    if buffers is None:
        buffers = RouteFrameBuffers.allocate(capacity, top_k, executor.ranks, hidden.device, executor.experts)
    frame = buffers.frame.zero_()
    tokens = ids.numel() // top_k
    width = hidden.shape[-1] if hidden.ndim >= 2 else 0
    max_packet_elements = capacity * top_k * (width + 2) + executor.ranks * width
    valid_shape = (
        0 < width and max_packet_elements < 2**31 and ids.shape == scores.shape
        and ids.ndim >= 2 and ids.shape[-1] == top_k and hidden.numel() == tokens * width
        and ids.device == scores.device == hidden.device and ids.dtype in (torch.int32, torch.int64)
        and scores.dtype in (torch.float32, torch.bfloat16)
    )

    def words(value):
        return tuple(((value >> offset) + 2**31) % 2**32 - 2**31 for offset in (0, 32))
    policy = (_MAGIC, 3 if buffers.packed_ids else 2, key.layer, *words(key.invocation), *words(key.version), 0, top_k, executor.experts,
              capacity, width, int(scores.dtype == torch.bfloat16), 0, 0, 0)
    header = list(policy)
    header[7], header[13] = tokens, int(invalid or not valid_shape or tokens > capacity)
    (frame[:_HEADER]).copy_(_upload((np.asarray(header),), hidden.device)[0])
    if not header[13]:
        flat = ids.reshape(-1)
        frame[13].bitwise_or_(((flat < 0) | (flat >= executor.experts)).any().int())
        payload = frame[_HEADER:]
        if buffers.packed_ids:
            payload = payload.view(torch.uint8)
        payload[:flat.numel()].copy_(flat)
    if hidden.device.type == "npu" and prefetch_home_layout is not None:
        prefetch_home_layout()
    with torch.profiler.record_function("moonep::dedup::route_allgather"):
        if executor.ranks > 1:
            work = dist.all_gather_into_tensor(buffers.gathered.view(-1), frame, group=executor.group, async_op=True)
            work.wait()
    if hidden.device.type != "cpu":
        with torch.profiler.record_function("moonep::dedup::route_device_geometry"):
            return compile_device_geometry(
                buffers.gathered, policy, executor, buffers, PeerGroups, FullDedupPlan,
                keep_target_slots=keep_target_slots,
            )
    host = buffers.gathered.numpy()
    with torch.profiler.record_function("moonep::dedup::route_geometry"):
        records = []
        for row in host:
            if (tuple(row[:7]) != policy[:7] or tuple(row[8:13]) != policy[8:13]
                    or row[13] or not 0 <= row[7] <= capacity):
                raise ValueError(f"MoonEP full dedup route admission rejected headers {host[:, :_HEADER].tolist()}")
            records.append(row[_HEADER:_HEADER + row[7] * top_k])
        return build_full_dedup(records, executor.experts, top_k, executor.rank, executor.replica_capacity,
                                keep_target_slots=keep_target_slots)
