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
#
# ============================================================================
"""Opt-in two-stage HCCL AllGather for FSDP parameter unsharding."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.distributed as dist


_ENV_FLAG = "HYPER_PARALLEL_PARIS_ALLGATHER"


@dataclass
class ParisAllGatherWork:
    """Stream dependency covering both collectives and the rank-order copy."""

    event: torch.Event
    device: torch.device

    def wait(self) -> bool:
        """Make the current stream wait for the full AllGather result."""
        self.event.wait(torch.get_device_module(self.device).current_stream(self.device))
        return True


@dataclass
class _ParisOptions:
    requested: bool
    reported: bool = False

    def report(self, world: dist.ProcessGroup, enabled: bool) -> None:
        if not self.reported:
            self.reported = True
            if world.rank() == 0:
                # This experiment status must also be visible with logging disabled.
                status = "ON" if enabled else "OFF"
                print(f"Paris all gather feature: {status}", flush=True)


@dataclass(frozen=True)
class _ParisGroups:
    local: dist.ProcessGroup
    cross_node: dist.ProcessGroup
    local_width: int
    node_count: int


@lru_cache(maxsize=1)
def _communication_stream(_world: dist.ProcessGroup, device: torch.device) -> torch.Stream:
    return torch.get_device_module(device).Stream(device=device)


@lru_cache(maxsize=1)
def _options(_world: dist.ProcessGroup) -> _ParisOptions:
    """Read the switch once for this distributed job."""
    return _ParisOptions(requested=os.environ.get(_ENV_FLAG) == "1")


@lru_cache(maxsize=32)
def _is_ordered_world_group(world: dist.ProcessGroup, group: dist.ProcessGroup) -> bool:
    if group is world:
        return True
    if group.size() != world.size():
        return False
    return dist.get_process_group_ranks(group) == list(range(world.size()))


def _local_topology() -> list[int]:
    keys = ("LOCAL_WORLD_SIZE", "LOCAL_RANK", "GROUP_RANK")
    try:
        return [int(os.environ[key]) for key in keys]
    except (KeyError, ValueError):
        return [0, -1, -1]


@lru_cache(maxsize=1)
def _build_groups(world: dist.ProcessGroup, device: torch.device) -> _ParisGroups | None:
    # Agree on the layout before anybody creates a subgroup. This happens only
    # on the first opted-in, world-spanning HCCL AllGather.
    topology = torch.tensor(_local_topology(), dtype=torch.int32, device=device)
    all_topologies = topology.new_empty(world.size() * topology.numel())
    dist.all_gather_into_tensor(all_topologies, topology, group=world)
    layouts = all_topologies.view(world.size(), -1).tolist()
    local_width = layouts[0][0]
    if local_width < 2 or local_width >= world.size() or world.size() % local_width != 0:
        return None
    if any(layout != [local_width, rank % local_width, rank // local_width]
           for rank, layout in enumerate(layouts)):
        return None

    node_count = world.size() // local_width
    local_node, local_rank = divmod(world.rank(), local_width)
    # new_group requires all world ranks to create groups in the same order.
    local_groups = [dist.new_group(list(range(start, start + local_width)), backend="hccl")
                    for start in range(0, world.size(), local_width)]
    cross_node_groups = [dist.new_group(list(range(slot, world.size(), local_width)), backend="hccl")
                         for slot in range(local_width)]
    return _ParisGroups(local_groups[local_node], cross_node_groups[local_rank], local_width, node_count)


def _gather_hierarchically(
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    groups: _ParisGroups,
) -> None:
    shard = input_tensor.view(-1)
    cross_node_output = shard.new_empty(groups.node_count * shard.numel())
    local_output = shard.new_empty(output_tensor.numel())
    # HCCL's synchronous calls order the current stream after each collective,
    # so the next process group and the rank-order copy see completed inputs.
    dist.all_gather_into_tensor(cross_node_output, shard, group=groups.cross_node)
    dist.all_gather_into_tensor(local_output, cross_node_output, group=groups.local)
    local_rank_order = local_output.view(groups.local_width, groups.node_count, shard.numel())
    output_tensor.view(groups.node_count, groups.local_width, shard.numel()).copy_(local_rank_order.transpose(0, 1))


def all_gather_into_tensor(
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
) -> dist.Work | ParisAllGatherWork | None:
    """Gather FSDP shards with native HCCL or the opted-in two-stage schedule.

    Args:
        output_tensor: Contiguous output in process-group rank order.
        input_tensor: Contiguous rank-local parameter shard.
        group: Shard process group. Defaults to the world group.
        async_op: Whether to return a handle with a ``wait()`` method.

    Returns:
        The asynchronous handle, or ``None`` for a synchronous call.
    """
    world = dist.group.WORLD if dist.is_initialized() else None
    if world is not None:
        options = _options(world)
        gather_group = world if group is None else group
        groups = None
        if (options.requested and input_tensor.device.type == "npu"
                and _is_ordered_world_group(world, gather_group)
                and dist.get_backend(gather_group) == "hccl" and dist.get_backend(world) == "hccl"):
            groups = _build_groups(world, input_tensor.device)
        options.report(world, groups is not None)
        if groups is not None:
            if not async_op:
                _gather_hierarchically(output_tensor, input_tensor, groups)
                return None
            device = output_tensor.device
            device_module = torch.get_device_module(device)
            stream = _communication_stream(world, device)
            # Keep HCCL waits off the caller's compute stream so FSDP can prefetch.
            stream.wait_stream(device_module.current_stream(device))
            with device_module.stream(stream):
                input_tensor.record_stream(stream)
                output_tensor.record_stream(stream)
                _gather_hierarchically(output_tensor, input_tensor, groups)
                event = stream.record_event()
            return ParisAllGatherWork(event, device)
    return dist.all_gather_into_tensor(output_tensor, input_tensor, group=group, async_op=async_op)
