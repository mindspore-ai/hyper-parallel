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
"""Direct expert-gradient exchange over one EP × EFS plane."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist

from hyper_parallel.core.fully_shard.hsdp_utils import apply_gradient_scaling_factor

from .expert_parameters import local_tensor
from .routing.plan import ExecutionPlan


# Process groups live with the distributed job. Recreating a locally synchronized
# group after destroying it can reuse the old rendezvous key on the next model.
_PLANE_GROUPS = WeakKeyDictionary()


def _plane_group(members: tuple[int, ...], backend: str) -> dist.ProcessGroup:
    groups = _PLANE_GROUPS.setdefault(dist.group.WORLD, {})
    key = (members, backend)
    if key not in groups:
        groups[key] = dist.new_group(ranks=list(members), backend=backend, use_local_synchronization=True)
    return groups[key]


@dataclass(frozen=True)
class _Shard:
    """The physical layout of one expert parameter in the output."""

    home: torch.Tensor
    replicas: torch.Tensor
    shape: torch.Size
    dim: int
    scale: Any

    @property
    def size(self) -> int:
        """Number of elements in the padded local gradient."""
        return self.shape.numel()


@dataclass(frozen=True)
class _ExchangeCompletion:
    """Make the reduced shard readable on the consumer stream."""

    device: torch.device
    event: Any

    def wait(self) -> None:
        """Insert the dependency without synchronizing the host."""
        if self.event is not None:
            torch.get_device_module(self.device).current_stream(self.device).wait_event(self.event)


class ExpertGradientExchange:
    """Expose one exchange that delivers final expert gradient shards to FSDP.

    Args:
        backend: Full-plane backend returning a contiguous FP32 shard, parameter
            sizes, and a device completion dependency.
    """

    def __init__(self, backend: Any) -> None:
        """Bind the complete expert-gradient exchange backend."""
        self.backend = backend

    @property
    def forward_routing(self) -> AllToAllExpertGradientExchange | None:
        """Expose the exchange's host-split planning requirements."""
        return self.backend if isinstance(self.backend, AllToAllExpertGradientExchange) else None

    @classmethod
    def from_groups(
        cls, ep_group: dist.ProcessGroup, shard_group: dist.ProcessGroup, device: torch.device,
    ) -> ExpertGradientExchange | None:
        """Discover one rectangular plane once, respecting both process groups' actual rank order."""
        ep = dist.get_process_group_ranks(ep_group)
        pair = dist.get_process_group_ranks(shard_group)
        if len(ep) < 2 or len(pair) != 2:
            return None
        # Cross-check both axes before creating a subgroup. Global ranks need not be contiguous.
        pairs = torch.empty(len(ep) * 2, device=device, dtype=torch.int64)
        rows = torch.empty_like(pairs)
        dist.all_gather_into_tensor(pairs, torch.tensor(pair, device=device), group=ep_group)
        dist.all_gather_into_tensor(rows, torch.tensor(ep, device=device), group=shard_group)
        ranks = tuple(tuple(row) for row in pairs.view(-1, 2).tolist())
        members = sorted(rank for row in ranks for rank in row)
        if len(set(members)) != len(members) or rows.view(2, -1).tolist() != [list(row) for row in zip(*ranks)]:
            return None
        group = _plane_group(tuple(members), dist.get_backend(ep_group))
        return cls(AllToAllExpertGradientExchange(group, ranks))

    def validate_groups(self, ep_group: dist.ProcessGroup, shard_group: dist.ProcessGroup) -> None:
        """Validate the backend's rank coordinates against the model's groups."""
        self.backend.validate_groups(ep_group, shard_group)

    def reduce(
        self, parameters: tuple, layouts: tuple, replicas: tuple[torch.Tensor, ...], plan: ExecutionPlan,
        ready: Any = None,
    ) -> tuple[torch.Tensor, tuple[int, ...], Any]:
        """Return the final FP32 EFS shard and its asynchronous completion."""
        output, sizes, work = self.backend.reduce(parameters, layouts, replicas, plan, ready)
        if output.shape != (sum(sizes),) or output.dtype != torch.float32 or not output.is_contiguous():
            raise ValueError("Expert gradient exchange requires one contiguous FP32 final shard")
        return output, sizes, work


class AllToAllExpertGradientExchange:
    """Exchange expert contributions directly with their final EFS=2 destinations.

    Args:
        group: Existing process group for one HSDP replica's EP × EFS plane.
        ranks: Global ranks indexed by EP coordinate, then EFS shard ordinal.
    """

    def __init__(self, group: dist.ProcessGroup, ranks: tuple[tuple[int, ...], ...]) -> None:
        """Bind the exchange to one explicit EP × EFS=2 rank plane."""
        self.group = group
        self.ranks = tuple(tuple(row) for row in ranks)
        coordinates = {rank: (ep, efs) for ep, row in enumerate(self.ranks) for efs, rank in enumerate(row)}
        group_ranks = dist.get_process_group_ranks(group)
        if (not self.ranks or any(len(row) != 2 for row in self.ranks)
                or len(coordinates) != len(self.ranks) * 2 or set(coordinates) != set(group_ranks)):
            raise ValueError("Direct expert gradient exchange requires one complete EP × EFS=2 plane")
        self.peers = tuple(coordinates[rank] for rank in group_ranks)
        self.ep, self.shard = coordinates[dist.get_rank()]
        self._vote_rows = tuple(tuple(self.peers.index((ep, shard)) for ep in range(len(self.ranks)))
                                for shard in range(2))
        self._vote_indices: dict[tuple, torch.Tensor] = {}
        self.reduction_order = tuple(sorted(range(len(self.peers)), key=self.peers.__getitem__))
        self.stream = None

    def validate_groups(self, ep_group: dist.ProcessGroup, shard_group: dist.ProcessGroup) -> None:
        """Check that the exchange uses the same rank order as EP and FSDP."""
        ep_ranks = [row[self.shard] for row in self.ranks]
        if dist.get_process_group_ranks(ep_group) != ep_ranks:
            raise ValueError("EP group order differs from the direct expert gradient exchange plane")
        if dist.get_process_group_ranks(shard_group) != list(self.ranks[self.ep]):
            raise ValueError("EFS group order differs from the direct expert gradient exchange plane")

    def split_forward_votes(self, gathered: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Read local and partner EP votes from the original forward exchange."""
        groups = []
        for shard in (self.shard, 1 - self.shard):
            rows = self._vote_rows[shard]
            step = rows[1] - rows[0] if len(rows) > 1 else 1
            if step > 0 and rows == tuple(range(rows[0], rows[-1] + 1, step)):
                groups.append(gathered[rows[0]:rows[-1] + 1:step])
            else:
                key = (gathered.device, shard)
                if key not in self._vote_indices:
                    self._vote_indices[key] = torch.tensor(rows, dtype=torch.int32, device=gathered.device)
                groups.append(gathered.index_select(0, self._vote_indices[key]))
        return groups[0], groups[1]

    def receive_rows(
        self, weight_send: list[int], send_slots: tuple[int, ...], peer_slots: tuple[tuple[int, ...], ...],
    ) -> tuple[tuple[int, ...], ...]:
        """Reverse each EP weight exchange, in the full plane's peer order."""
        local_slots = []
        offset = 0
        for count in weight_send:
            local_slots.append(send_slots[offset:offset + count])
            offset += count
        if offset != len(send_slots):
            raise ValueError("Forward weight splits and expert slots disagree")
        return tuple((local_slots if shard == self.shard else peer_slots)[ep] for ep, shard in self.peers)

    @staticmethod
    def _pack_home(output: torch.Tensor, shards: tuple[_Shard, ...], shard: int, *, scale=False) -> None:
        offset = 0
        for part in shards:
            target = output.narrow(0, offset, part.size).view(part.shape)
            source = part.home.narrow(part.dim, shard * part.shape[part.dim], part.shape[part.dim])
            if scale and part.scale is not None:
                factor = part.scale
                if isinstance(factor, torch.Tensor):
                    factor = factor.to(target.dtype).reshape(())
                torch.mul(source, factor, out=target)
            else:
                target.copy_(source)
            offset += part.size

    @staticmethod
    def _pack_replicas(output: torch.Tensor, shards: tuple[_Shard, ...], start: int, count: int, shard: int) -> None:
        offset = 0
        for part in shards:
            width = part.size // part.shape[0]
            source = part.replicas.narrow(0, start, count)
            if part.dim != 0:
                source = source.narrow(part.dim, shard * part.shape[part.dim], part.shape[part.dim])
            output[:, offset:offset + width].view(count, *part.shape[1:]).copy_(source)
            offset += width

    @staticmethod
    def _add_replicas(
        output: torch.Tensor, source: torch.Tensor, rows: tuple[int, ...], shards: tuple[_Shard, ...],
    ) -> None:
        base, row_offset = 0, 0
        for part in shards:
            width = part.size // part.shape[0]
            target = output.narrow(0, base, part.size).view(part.shape[0], width)
            for slot, row in enumerate(rows):
                target[row].add_(source[slot, row_offset:row_offset + width])
            base += part.size
            row_offset += width

    def _run(
        self, output: torch.Tensor, shards: tuple[_Shard, ...], plan: ExecutionPlan,
        receive_rows: tuple[tuple[int, ...], ...],
    ) -> None:
        size = output.numel()
        rows_per_shard = shards[0].shape[0]
        row_width = size // rows_per_shard
        if shards[0].dim == 0:
            if plan.home_count != 2 * rows_per_shard or any(part.dim != 0 for part in shards):
                raise ValueError("Direct expert-axis exchange requires two equal contiguous expert shards")
            # The receive table is sorted by logical expert. Each EP owner's
            # two EFS intervals are contiguous so no payload permutation is needed.
            counts = [[0, 0] for _ in self.ranks]
            for dst, expert in plan.guest_sources:
                if dst == self.ep:
                    owner, slot = divmod(expert, plan.home_count)
                    counts[owner][slot // rows_per_shard] += 1
            if [sum(pair) for pair in counts] != list(plan.weight_recv):
                raise ValueError("Missing logical expert IDs for direct gradient routing")
            receive_rows = tuple(tuple(row % rows_per_shard for row in rows
                                       if row // rows_per_shard == self.shard) for rows in receive_rows)
        else:
            counts = None
        peer_shard = 1 - self.shard
        partner = self.peers.index((self.ep, peer_shard))
        wire_dtype = torch.bfloat16 if all(part.replicas.dtype == torch.bfloat16 for part in shards) else torch.float32
        lanes = 2 if wire_dtype == torch.bfloat16 else 1

        def replica_elements(rows: int) -> int:
            elements = rows * row_width
            return (elements + lanes - 1) // lanes * lanes

        out_sizes = [replica_elements(plan.weight_recv[ep] if counts is None else counts[ep][shard])
                     for ep, shard in self.peers]
        in_sizes = [replica_elements(len(rows)) for rows in receive_rows]
        # Source-owned scaling can be set after forward. The EFS partner
        # receives the FP32 shard and scales bitwise even on a BF16 wire.
        # Padded replica splits keep that FP32 view aligned in the flat buffer.
        out_sizes[partner] = in_sizes[partner] = (size + len(shards)) * lanes
        outgoing = output.new_empty(sum(out_sizes), dtype=wire_dtype)
        incoming = output.new_empty(sum(in_sizes), dtype=wire_dtype)
        starts = [sum(plan.weight_recv[:ep]) for ep in range(len(self.ranks))]
        for (ep, shard), buffer in zip(self.peers, outgoing.split(out_sizes)):
            if ep == self.ep:
                if shard == peer_shard:
                    dense = buffer.view(torch.float32)
                    self._pack_home(dense[:size], shards, shard)
                    for scalar, part in zip(dense[size:].unbind(), shards):
                        if isinstance(part.scale, torch.Tensor):
                            scalar.copy_(part.scale.reshape(()))
                        else:
                            scalar.fill_(1.0 if part.scale is None else part.scale)
            elif buffer.numel():
                count = plan.weight_recv[ep] if counts is None else counts[ep][shard]
                start = starts[ep] + (counts[ep][0] if counts is not None and shard else 0)
                elements = count * row_width
                self._pack_replicas(buffer[:elements].view(count, row_width), shards, start, count, shard)
                if buffer.numel() > elements:
                    buffer[elements:].zero_()
        work = dist.all_to_all_single(incoming, outgoing, in_sizes, out_sizes, group=self.group, async_op=True)
        # Only contributions to our local shard must precede local scaling.
        # The partner's rows use its own scale after the ordered replica sum.
        scale_on_pack = not any(rows and shard == self.shard
                                for rows, (_, shard) in zip(receive_rows, self.peers))
        self._pack_home(output, shards, self.shard, scale=scale_on_pack)
        work.wait()
        segments = incoming.split(in_sizes)
        dense = segments[partner].view(torch.float32)
        peer_output, peer_scales = dense[:size], dense[size:]
        for index in self.reduction_order:
            rows = receive_rows[index]
            if rows:
                _, shard = self.peers[index]
                target = output if shard == self.shard else peer_output
                source = segments[index][:len(rows) * row_width].view(len(rows), row_width)
                self._add_replicas(target, source, rows, shards)
        offset = 0
        for index, part in enumerate(shards):
            target = output.narrow(0, offset, part.size)
            if not scale_on_pack:
                apply_gradient_scaling_factor(target, part.scale)
            remote = peer_output.narrow(0, offset, part.size)
            target.addcmul_(remote, peer_scales.narrow(0, index, 1))
            offset += part.size

    def reduce(
        self, parameters: tuple, layouts: tuple, replicas: tuple[torch.Tensor, ...], plan: ExecutionPlan,
        ready: Any = None,
    ) -> tuple[torch.Tensor, tuple[int, ...], _ExchangeCompletion]:
        """Submit one data AllToAllV and return final EFS views and a completion."""
        if len(parameters) != len(layouts) or len(layouts) != len(replicas):
            raise ValueError("Direct expert gradient exchange requires both expert parameters")
        if any(value.dtype not in (torch.bfloat16, torch.float16, torch.float32) for value in replicas):
            raise ValueError("Direct expert gradient exchange requires floating point replica gradients")
        ordered_replicas = {
            parameter: value.mT if transposed else value
            for (parameter, transposed), value in zip(layouts, replicas)
        }
        shards = tuple(
            _Shard(local_tensor(parameter.unsharded_accumulated_grad_data), ordered_replicas[parameter],
                   parameter.padded_sharded_param_size, parameter.hsdp_placement.dim, parameter.gradient_scaling_factor)
            for parameter in parameters
        )
        device = shards[0].home.device
        receive_rows = plan.direct_gradient_receive_rows
        if receive_rows is None:
            raise ValueError("The forward plan did not prepare direct expert gradient receive splits")
        sizes = tuple(part.size for part in shards)
        output = shards[0].home.new_empty(sum(sizes))
        if device.type != "cpu":
            backend = torch.get_device_module(device)
            if self.stream is None:
                self.stream = backend.Stream(device=device)
            self.stream.wait_stream(backend.current_stream(device))
            if ready is not None:
                self.stream.wait_event(ready)
            for part in shards:
                part.home.record_stream(self.stream)
                part.replicas.record_stream(self.stream)
                if isinstance(part.scale, torch.Tensor) and part.scale.device == device:
                    part.scale.record_stream(self.stream)
            output.record_stream(self.stream)
        with torch.get_device_module(device).stream(self.stream) if self.stream is not None else nullcontext():
            self._run(output, shards, plan, receive_rows)
            event = self.stream.record_event() if self.stream is not None else None
        return output, sizes, _ExchangeCompletion(device, event)
