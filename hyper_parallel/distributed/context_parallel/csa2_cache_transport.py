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
"""Exchange packed CSA2 cache rows across context-parallel ranks.

SWA halo rows use all-to-all. Main KV uses all-to-all or all-gather, and
Indexer K uses all-gather. Forward moves packed bytes. Backward sums
floating-point gradients on the ranks that own the original rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

from hyper_parallel.components.quantization.tensor.csa2_cache_tensor import CSA2CacheTensor
from hyper_parallel.core.utils.communication import _is_tracing_or_compiling
from hyper_parallel.distributed.context_parallel.compressed_document import _bank_slots
from hyper_parallel.distributed.context_parallel.sequence_dispatch import _dispatch_gradient


def packed_rewrap(packed: Tensor, template: CSA2CacheTensor) -> CSA2CacheTensor:
    """Wrap received rows with the producer's logical width, dtype, and cache format."""
    return CSA2CacheTensor(
        packed, (*packed.shape[:-1], template.shape[-1]), template.dtype,
        template.cache_format, template.scale_format, template.requires_grad,
    )


class _PackedSequenceDispatch(torch.autograd.Function):
    """Connect a packed row exchange to the producer's autograd graph."""

    @staticmethod
    def forward(ctx: Any, cache: CSA2CacheTensor, local: Tensor, received: Tensor | None,
                handle: Any, route: Any, group: Any, sequence_dim: int) -> CSA2CacheTensor:
        """Wait for remote rows and insert the local shard in owner order."""
        ctx.route = route
        ctx.group = group
        ctx.sequence_dim = sequence_dim
        ctx.exchanged = received is not None
        if handle is not None:
            handle.wait()
        elif received is not None:
            received = torch.ops._c10d_functional.wait_tensor(received)
        if received is not None and (handle is None or received.shape[0]):
            before = route.local_output_start
            assembled = torch.cat((received[:before], local, received[before:]), dim=0)
        else:
            assembled = local
        assembled = assembled.movedim(0, sequence_dim).contiguous()
        return packed_rewrap(assembled, cache)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:
        """Reverse the exchange and sum consumer gradients on each owner."""
        route, group, sequence_dim = ctx.route, ctx.group, ctx.sequence_dim
        grad_seq = grad.movedim(sequence_dim, 0)
        if ctx.exchanged:
            local_seq = _dispatch_gradient(grad_seq, route, group)
        else:
            local_seq = grad_seq
        return local_seq.movedim(0, sequence_dim), None, None, None, None, None, None


@dataclass
class _AsyncPackedSequenceDispatch:
    """Keep send and receive buffers alive until the exchange completes."""

    cache: CSA2CacheTensor
    local: Tensor
    send: Tensor | None
    received: Tensor | None
    handle: Any
    route: Any
    group: Any
    sequence_dim: int
    waited: bool = False

    def wait(self) -> CSA2CacheTensor:
        """Wait once and return the assembled cache in its original axis order."""
        if self.waited:
            raise RuntimeError("a packed sequence dispatch handle cannot be waited twice")
        self.waited = True
        output = _PackedSequenceDispatch.apply(
            self.cache, self.local, self.received, self.handle, self.route, self.group, self.sequence_dim,
        )
        self.send = None
        self.received = None
        return output


def launch_packed_sequence_dispatch(cache: CSA2CacheTensor, sequence_dim: int,
                                    route: Any, group: Any) -> _AsyncPackedSequenceDispatch:
    """Exchange variable numbers of packed rows across a context-parallel group.

    Args:
        cache: Producer's packed cache.
        sequence_dim: Axis containing the rows to exchange.
        route: Per-peer row ranges and splits for this batch.
        group: Process group in sequence-shard order.
    """
    if not -cache.ndim <= sequence_dim < cache.ndim:
        raise ValueError("sequence dispatch dimension is outside the input tensor dimensions")
    sequence_dim %= cache.ndim
    if cache.packed.shape[sequence_dim] != route.local_length:
        raise ValueError("sequence dispatch owner length does not match the bank's physical layout")
    # Materialize only the rows sent to peers; local rows can remain a view.
    local = cache.packed.movedim(sequence_dim, 0)
    if not route.needs_exchange:
        return _AsyncPackedSequenceDispatch(cache, local, None, None, None, route, group, sequence_dim)
    parts = [local.detach().narrow(0, offset, count)
             for offset, count in route.owner_ranges() if count]
    send = torch.cat(parts, dim=0) if parts else local.detach()[:0]
    if _is_tracing_or_compiling():
        # A Python Work.wait() is invisible to FX. Keep the async result and
        # its wait in the dataflow, including ranks that only send rows.
        received = torch.ops._c10d_functional.all_to_all_single(
            send, list(route.output_splits), list(route.input_splits), group.group_name,
        )
        return _AsyncPackedSequenceDispatch(cache, local, send, received, None, route, group, sequence_dim)
    received = local.new_empty((sum(route.output_splits), *local.shape[1:]))
    handle = dist.all_to_all_single(
        received, send, output_split_sizes=list(route.output_splits),
        input_split_sizes=list(route.input_splits), group=group, async_op=True,
    )
    return _AsyncPackedSequenceDispatch(cache, local, send, received, handle, route, group, sequence_dim)


class _PackedBankGather(torch.autograd.Function):
    """Connect a packed all-gather to the producer's autograd graph."""

    @staticmethod
    def forward(ctx: Any, cache: CSA2CacheTensor, work: Any, output: Tensor,
                slots: Tensor | None, group: Any, world_size: int,
                gather_dim: int, original_rows: int) -> CSA2CacheTensor:
        """Wait for all ranks and discard padding when row counts differ."""
        ctx.group = group
        ctx.world_size = world_size
        ctx.gather_dim = gather_dim
        ctx.slots = slots
        ctx.original_rows = original_rows
        ctx.padded_total = output.shape[0]
        if work is None:
            output = torch.ops._c10d_functional.wait_tensor(output)
        else:
            work.wait()
        gathered = output.movedim(0, gather_dim)
        if slots is not None:
            gathered = gathered.index_select(gather_dim, slots)
        return packed_rewrap(gathered.contiguous(), cache)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:
        """Restore rank padding and reduce-scatter gradients to the row owners."""
        gather_dim = ctx.gather_dim
        if ctx.slots is not None:
            padded_shape = (*grad.shape[:gather_dim], ctx.padded_total, *grad.shape[gather_dim + 1:])
            padded = grad.new_zeros(padded_shape)
            padded.index_add_(gather_dim, ctx.slots.long(), grad)
        else:
            padded = grad
        send = padded.movedim(gather_dim, 0).contiguous()
        if _is_tracing_or_compiling():
            received = torch.ops._c10d_functional.reduce_scatter_tensor(
                send, "sum", ctx.world_size, ctx.group.group_name,
            )
            received = torch.ops._c10d_functional.wait_tensor(received)
        else:
            received = grad.new_empty((ctx.padded_total // ctx.world_size, *send.shape[1:]))
            work = dist.reduce_scatter_tensor(
                received, send, op=dist.ReduceOp.SUM, group=ctx.group, async_op=True,
            )
            work.wait()
        local = received.movedim(0, gather_dim).contiguous()
        local = local.narrow(gather_dim, 0, ctx.original_rows)
        return local, None, None, None, None, None, None, None, None


@dataclass
class _AsyncPackedBankGather:
    """Keep the receive buffer alive until the all-gather completes."""

    cache: CSA2CacheTensor
    work: Any
    output: Tensor
    group: Any
    world_size: int
    slots: Tensor | None
    gather_dim: int
    original_rows: int
    waited: bool = False

    def wait(self) -> CSA2CacheTensor:
        """Wait once and return the compacted cache in rank order."""
        if self.waited:
            raise RuntimeError("a packed bank gather handle cannot be waited twice")
        self.waited = True
        return _PackedBankGather.apply(
            self.cache, self.work, self.output, self.slots, self.group,
            self.world_size, self.gather_dim, self.original_rows,
        )


def launch_packed_bank_gather(cache: CSA2CacheTensor, counts: tuple[int, ...] | None,
                              group: Any, world_size: int, gather_dim: int = 1) -> _AsyncPackedBankGather:
    """Gather packed cache rows in rank order, padding uneven shards for transport.

    Args:
        cache: Producer's packed cache.
        counts: Row count per rank, or None for equally sized shards.
        group: Process group in sequence-shard order.
        world_size: Number of ranks in the group.
        gather_dim: Axis containing the rows to gather.
    """
    if counts is not None and len(counts) != world_size:
        raise ValueError("packed bank gather owner counts must cover the CP group")
    original_rows = cache.packed.shape[gather_dim]
    send = cache.packed.movedim(gather_dim, 0).contiguous()
    if counts is not None:
        capacity = max(counts)
        if send.shape[0] != capacity:
            send = torch.cat((send, send.new_zeros((capacity - send.shape[0], *send.shape[1:]))), dim=0)
    else:
        capacity = original_rows
    if _is_tracing_or_compiling():
        output = torch.ops._c10d_functional.all_gather_into_tensor(send, world_size, group.group_name)
        work = None
    else:
        output = send.new_empty((capacity * world_size, *send.shape[1:]))
        work = dist.all_gather_into_tensor(output, send, group=group, async_op=True)
    slots = _bank_slots(counts, cache.device) if counts is not None else None
    return _AsyncPackedBankGather(cache, work, output, group, world_size, slots, gather_dim, original_rows)


__all__ = ["launch_packed_sequence_dispatch", "launch_packed_bank_gather"]
