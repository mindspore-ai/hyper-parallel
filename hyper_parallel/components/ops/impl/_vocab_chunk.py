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
"""First-order linear CE over a local vocabulary shard with replicated labels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from hyper_parallel.core.utils.communication import (
    differentiable_all_gather_concat,
    differentiable_all_reduce,
    differentiable_reduce_scatter,
)


@dataclass(frozen=True)
class VocabParallel:
    """A contiguous vocabulary slice and the TP owner of the hidden gradient.

    Labels are identical on every TP rank. Sequence parallelism partitions
    the hidden states along dimension 1 only. CP has already sliced both.
    """

    group: dist.ProcessGroup
    vocab_size: int
    size: int
    start: int
    stop: int
    sequence_parallel: bool
    partial_hidden_grad: bool = False

    @classmethod
    def from_mesh(
        cls, mesh: Any, vocab_size: int, sequence_parallel: bool, *, partial_hidden_grad: bool = False,
    ) -> VocabParallel:
        """Derive the same ceil-chunk interval as the vocabulary projection.

        Use partial_hidden_grad only when a replicated input already has an upstream
        TP reduction. For SP the head returns the summed dX to each sequence owner.

        Args:
            mesh: One-dimensional vocabulary parallel mesh.
            vocab_size: Number of global vocabulary entries.
            sequence_parallel: Whether each rank supplies a slice of the sequence.
            partial_hidden_grad: Whether an upstream reduction already merges replicated input gradients.
        """
        if sequence_parallel and partial_hidden_grad:
            raise ValueError("An SP input requires the head to reduce its hidden gradient")
        size = mesh.size()
        rank = mesh.get_local_rank()
        if size < 2 or rank < 0 or rank >= size:
            raise ValueError("Vocabulary parallelism requires a valid multi-rank mesh")
        width = (vocab_size + size - 1) // size
        if (size - 1) * width >= vocab_size:
            raise ValueError("Vocabulary parallelism requires a nonempty shard on every TP rank")
        group = mesh.get_group()
        if group is None:
            raise ValueError("Vocabulary parallelism requires an explicit TP process group")
        return cls(group, vocab_size, size, rank * width, min((rank + 1) * width, vocab_size),
                   sequence_parallel, partial_hidden_grad)

    def gather(self, hidden: torch.Tensor, chunk: int) -> torch.Tensor:
        """Gather rank-major SP windows without concatenating the entire sequence twice.

        Args:
            hidden: Local hidden states of shape [batch, sequence, hidden].
            chunk: Maximum local window for each sequence gather.
        """
        if not self.sequence_parallel:
            return hidden
        batch, length, width = hidden.shape
        result = hidden.new_empty(batch, self.size, length, width)
        for start in range(0, length, chunk):
            part = hidden[:, start:start + chunk]
            gathered = differentiable_all_gather_concat(part, self.group, self.size, 0)
            result[:, :, start:start + chunk].copy_(gathered.view(self.size, batch, -1, width).transpose(0, 1))
        return result.flatten(1, 2)

    def reduce(self, grad: torch.Tensor, chunk: int) -> torch.Tensor:
        """Sum the local dX contributions exactly once, returning only the original SP slice.

        Args:
            grad: This rank's contribution to the hidden gradient.
            chunk: Maximum local sequence window for each reduce-scatter.
        """
        if not self.sequence_parallel:
            return differentiable_all_reduce(grad, "sum", self.group)
        batch, total, width = grad.shape
        length = total // self.size
        parts = grad.view(batch, self.size, length, width).transpose(0, 1)
        result = grad.new_empty(batch, length, width)
        for start in range(0, length, chunk):
            block = parts[:, :, start:start + chunk].contiguous().flatten(0, 1)
            if dist.get_backend(self.group) == "gloo":
                # Gloo does not implement list reduce-scatter.
                merged = differentiable_all_reduce(block, "sum", self.group)
                local = merged.chunk(self.size)[dist.get_rank(self.group)]
            else:
                local = differentiable_reduce_scatter(block, self.size, 0, "sum", self.group)
            result[:, start:start + chunk].copy_(local)
        return result


def _pack_sequence(hidden, targets, valid, layout, fused):
    """Build one rank-major row map from replicated labels for both SP collectives."""
    batch, length, width = hidden.shape
    mask = valid.view(batch, layout.size, length).transpose(0, 1).reshape(layout.size, -1)
    counts = mask.sum(1)
    sizes = counts.tolist()
    longest = max(sizes)
    rank = dist.get_rank(layout.group)
    owner, position = mask.nonzero(as_tuple=True)
    local = position.narrow(0, sum(sizes[:rank]), sizes[rank]).contiguous()
    packed = hidden.new_zeros(1, longest, width)
    packed[0, :sizes[rank]].copy_(hidden.flatten(0, 1).index_select(0, local))
    labels = targets.reshape(batch, layout.size, length).transpose(0, 1).reshape(layout.size, -1)
    selected = labels[owner, position].unsqueeze(0)
    if fused and sizes.count(0) == layout.size - 1:
        # Replicated masks identify the sequence owner, independently of vocabulary ownership.
        source = dist.get_global_rank(layout.group, sizes.index(longest))
        return packed, selected, None, local, source
    # Multiple sources exchange equal-sized windows, including on ranks with no valid rows.
    starts = counts.cumsum(0) - counts
    slots = torch.arange(position.numel(), device=position.device) + (owner * longest - starts[owner])
    return packed, selected, slots, local, None


def _prepare(hidden, weight, targets, ignore, layout, chunk, fused):
    if weight.size(0) != layout.stop - layout.start:
        raise ValueError("Local LM head weight must be the TP vocabulary shard after FSDP unshard")
    valid = targets.ne(ignore)
    invalid = valid & ((targets < 0) | (targets >= layout.vocab_size))
    # Select rows from global labels before translating to rank-relative IDs.
    # Ranks with no local targets must still participate in every softmax.
    bad, count = torch.stack((invalid.any().long(), valid.sum())).tolist()
    if bad:
        raise ValueError("Non-ignored target outside the global vocabulary")
    if not count:
        return None
    rows = local_rows = source = None
    if count != targets.numel():
        if layout.sequence_parallel:
            hidden, targets, rows, local_rows, source = _pack_sequence(hidden, targets, valid, layout, fused)
        else:
            rows = valid.flatten().nonzero().flatten()
            targets = targets.flatten().index_select(0, rows).unsqueeze(0)
    if source is None:
        states = layout.gather(hidden, chunk)
    else:
        states = hidden
        for block in states.split(chunk, dim=1):
            dist.broadcast(block, src=source, group=layout.group)
    shape = states.shape
    if rows is not None:
        states = states.flatten(0, 1).index_select(0, rows).unsqueeze(0)
    owned = (targets >= layout.start) & (targets < layout.stop)
    local = torch.where(owned, targets - layout.start, weight.size(0))
    return states.contiguous(), local.contiguous(), rows, local_rows, shape, source


def _merge(q, maximum, mass, group):
    global_max = differentiable_all_reduce(maximum, "max", group)
    shifted = mass * (maximum - global_max).exp()
    denominator, target = differentiable_all_reduce(torch.stack((shifted, q)), "sum", group).unbind(0)
    return ((global_max - target) + denominator.log()).sum(), global_max, denominator


def _native_block(states, weight, labels, group):
    """Differentiate one eager block explicitly, retaining no logits for the outer backward."""
    x = states.flatten(0, 1)
    local = labels.flatten()
    owned = local < weight.size(0)
    column = local.masked_fill(~owned, 0).unsqueeze(1)
    logits = torch.mm(x, weight.t()).float()
    target = logits.gather(1, column).squeeze(1).masked_fill_(~owned, 0)
    maximum = logits.amax(1)
    mass = logits.sub_(maximum[:, None]).exp_()
    loss, global_max, denominator = _merge(target, maximum, mass.sum(1), group)
    mass.mul_(((maximum - global_max).exp() / denominator)[:, None])
    mass.scatter_(1, column, mass.gather(1, column) - owned[:, None].float())
    dz = mass.to(x.dtype)
    return loss, torch.mm(dz, weight).view_as(states), torch.mm(dz.t(), x)


def _native(states, weight, labels, chunk, group):
    loss = states.new_zeros((), dtype=torch.float32)
    dx = torch.empty_like(states)
    dw = torch.zeros_like(weight)
    for x, y, out in zip(states.split(chunk, 1), labels.split(chunk, 1), dx.split(chunk, 1), strict=True):
        value, gx, gw = _native_block(x, weight, y, group)
        loss.add_(value)
        out.copy_(gx)
        dw.add_(gw)
        del gx, gw
    return loss, dx, dw


class _ParallelChunk(torch.autograd.Function):  # pylint: disable=abstract-method,arguments-differ
    """Keep TP collective ownership inside the first-order loss."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, chunk: int,
                ignore: int, layout: VocabParallel, fused: tuple | None) -> torch.Tensor:
        """Compute a summed loss and retain local statistics or precomputed eager gradients.

        Args:
            ctx: Autograd context for the backward pass.
            x: Local input activations.
            w: Vocabulary shard after FSDP unsharding.
            y: Replicated global targets.
            chunk: Eager projection and sequence exchange window.
            ignore: Label excluded from loss and gradient computation.
            layout: Vocabulary ownership and gradient communication policy.
            fused: Ascend C projection settings or None for eager execution.
        """
        ctx.layout = layout
        ctx.chunk = chunk
        ctx.input_shape = x.shape
        ctx.fused = fused is not None
        prepared = _prepare(x, w, y, ignore, layout, chunk, ctx.fused)
        ctx.empty = prepared is None
        if ctx.empty:
            ctx.save_for_backward(x, w)
            return x.new_zeros((), dtype=torch.float32)
        states, labels, rows, local_rows, ctx.shape, ctx.sequence_source = prepared
        if not ctx.fused:
            loss, dx, dw = _native(states, w, labels, chunk, layout.group)
            ctx.save_for_backward(dx, dw, rows, local_rows)
            return loss

        ctx.stripe, budget, store = fused
        q, maximum, mass, saved = torch.ops.ascendc_cce._vocab_forward(
            states, w, labels, ctx.stripe, budget, store
        )
        loss, maximum, mass = _merge(q, maximum, mass, layout.group)
        ctx.save_for_backward(states, w, labels, maximum, mass, saved if saved.numel() else None, rows, local_rows)
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, upstream: torch.Tensor) -> tuple:
        """Reduce dX in FP32 and keep dW on the owning vocabulary rank.

        Args:
            ctx: Saved local statistics or eager gradients.
            upstream: Scalar multiplier for the summed objective.
        """
        if ctx.empty:
            x, w = ctx.saved_tensors
            return torch.zeros_like(x), torch.zeros_like(w), None, None, None, None, None
        if ctx.fused:
            states, w, labels, maximum, mass, cache, rows, local_rows = ctx.saved_tensors
            dx, dw = torch.ops.ascendc_cce.cce_grad(
                states, w, labels, maximum, mass, upstream, -1, ctx.stripe,
                check_targets=False, projection_cache=cache, recompute_grid=True, optimize_gemm=True,
                keep_accumulator=not ctx.layout.partial_hidden_grad,
            )
        else:
            dx, dw, rows, local_rows = ctx.saved_tensors
            dw = dw * upstream
        if not ctx.layout.sequence_parallel and not ctx.layout.partial_hidden_grad:
            dx = ctx.layout.reduce(dx.float(), ctx.chunk)
        if rows is not None:
            expanded = dx.new_zeros(ctx.shape)
            expanded.flatten(0, 1).index_copy_(0, rows, dx.flatten(0, 1))
            dx = expanded
        if ctx.sequence_source is not None:
            # Only the source may consume the result. cce_grad returns a private FP32 accumulator.
            for block in dx.split(ctx.chunk, dim=1):
                dist.reduce(block, dst=ctx.sequence_source, group=ctx.layout.group)
            if not local_rows.numel():
                return dx.new_zeros(ctx.input_shape, dtype=dw.dtype), dw, None, None, None, None, None
        elif ctx.layout.sequence_parallel:
            dx = ctx.layout.reduce(dx.float(), ctx.chunk)
        if not (ctx.fused and ctx.layout.partial_hidden_grad):
            dx = (dx.to(dw.dtype).float() * upstream).to(dw.dtype)
        if local_rows is not None:
            restored = dx.new_zeros(ctx.input_shape)
            restored.flatten(0, 1).index_copy_(0, local_rows, dx[0, :local_rows.numel()])
            dx = restored
        return dx, dw, None, None, None, None, None


def parallel_chunk_loss(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk_size: int,
    ignore_index: int, layout: VocabParallel, fused: tuple | None = None,
) -> torch.Tensor:
    """Evaluate the local native or fused projection over a validated TP layout.

    Args:
        hidden: Local hidden states.
        weight: Local vocabulary rows of the output weight.
        targets: Replicated aligned target IDs in global vocabulary space.
        chunk_size: Eager projection and sequence exchange window.
        ignore_index: Global label to exclude from supervision.
        layout: Vocabulary shard and gradient communication policy.
        fused: Ascend C projection settings or None for eager execution.
    """
    return _ParallelChunk.apply(hidden, weight, targets, chunk_size, ignore_index, layout, fused)
