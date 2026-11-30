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
"""Shared physical all-gather packing for single parameters and fused units."""
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class FSDPGatherInfo:
    """Immutable request facts supplied to HP's module-owned parameter hooks."""

    phase: str
    reshard_after_forward: bool
    param_fqn: str
    param_dtype: torch.dtype | None = None


@dataclass
class ExtensionsData:
    """Torch-compatible opaque metadata and original ND payload sizes."""

    all_gather_metadata: Any = None
    all_gather_input_sizes: list[torch.Size] = field(default_factory=list)

    def clear(self) -> None:
        """Clear only after post succeeds or an unused request is safely discarded."""
        self.all_gather_metadata = None
        self.all_gather_input_sizes.clear()


@dataclass
class AllGatherPacket:
    """Own one physical collective until successful copy-out or discard."""

    inputs: tuple[torch.Tensor, ...]
    output: torch.Tensor
    split_sizes: tuple[int, ...]
    world_size: int
    handle: Any = None


def all_gather_copy_in(
    all_gather_inputs: list[torch.Tensor],
    all_gather_output: torch.Tensor,
    inp_split_sizes: list[int],
    all_gather_input_numel: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy local payloads into the rank's wire slice, preserving dtype bits.

    Args:
        all_gather_inputs: Flattened physical input tensors in wire order.
        all_gather_output: Rank-major wire output allocated for this request.
        inp_split_sizes: Wire element count for each input payload.
        all_gather_input_numel: Total wire element count for one rank.
        rank: Local rank within the gather group.
    """
    local = all_gather_output.narrow(0, all_gather_input_numel * rank, all_gather_input_numel)
    destinations = torch.split(local, inp_split_sizes)
    with torch.no_grad():
        torch._foreach_copy_(destinations, all_gather_inputs)
    return local, all_gather_output


def launch_all_gather(
    inputs: tuple[torch.Tensor, ...], world_size: int, rank: int, group: Any, *, async_op: bool
) -> AllGatherPacket:
    """Pack homogeneous values as typed data and mixed values as byte views.

    Args:
        inputs: Physical payload tensors on one device.
        world_size: Number of ranks participating in this gather.
        rank: Local rank within the gather group.
        group: The existing sharding process group.
        async_op: Whether the physical collective returns an asynchronous Work.
    """
    if not inputs:
        raise ValueError("an all-gather requires at least one physical payload")
    device = inputs[0].device
    if any(value.device != device for value in inputs):
        raise ValueError("all-gather payloads must use the same device")
    dtype = inputs[0].dtype if all(value.dtype == inputs[0].dtype for value in inputs) else torch.uint8
    wire = [value.contiguous().reshape(-1) for value in inputs]
    if dtype == torch.uint8:
        wire = [value.view(torch.uint8) for value in wire]
    sizes = [value.numel() for value in wire]
    local_numel = sum(sizes)
    output = torch.empty(world_size * local_numel, device=device, dtype=dtype)
    local, output = all_gather_copy_in(wire, output, sizes, local_numel, rank)
    packet = AllGatherPacket(inputs, output, tuple(sizes), world_size)
    if world_size > 1:
        packet.handle = dist.all_gather_into_tensor(output, local, group=group, async_op=async_op)
    return packet


def wait_all_gather(packet: AllGatherPacket) -> None:
    """Retain every buffer when wait fails; release the handle only on success.

    Args:
        packet: Physical request retaining its inputs, wire output and pending Work.
    """
    if packet.handle is not None:
        packet.handle.wait()
        packet.handle = None
    if packet.output.device.type != "cpu":
        stream = torch.get_device_module(packet.output.device).current_stream(packet.output.device)
        packet.output.record_stream(stream)
        for tensor in packet.inputs:
            tensor.record_stream(stream)


@torch.no_grad()
def copy_out_all_gather(packet: AllGatherPacket, outputs: list[torch.Tensor]) -> None:
    """Copy into typed destinations, including unaligned mixed-byte wire offsets.

    Args:
        packet: Physical request retaining its inputs, wire output and pending Work.
        outputs: Typed flat destination buffers, one per original payload.
    """
    if len(outputs) != len(packet.inputs):
        raise ValueError("each all-gather payload requires one typed destination")
    rows = packet.output.view(packet.world_size, -1)
    offset = 0
    for original, output, width in zip(packet.inputs, outputs, packet.split_sizes):
        if output.dtype != original.dtype or output.numel() != original.numel() * packet.world_size:
            raise ValueError("all-gather destination does not match its original payload")
        destination = output.view(packet.world_size, -1)
        if packet.output.dtype == torch.uint8:
            destination = destination.view(torch.uint8)
        # The source can start at an odd byte offset; never reinterpret it as a wider dtype.
        with torch.autograd._unsafe_preserve_version_counter(output) if not output.is_inference() else torch.no_grad():
            destination.copy_(rows[:, offset : offset + width])
        offset += width
