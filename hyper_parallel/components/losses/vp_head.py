# Copyright 2027 Huawei Technologies Co., Ltd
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
"""Token-disjoint vocabulary parallelism at the output of a TP1 backbone."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import gcd
from typing import Any

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from hyper_parallel.core.utils.communication import differentiable_all_gather_concat, differentiable_all_reduce
from hyper_parallel.distributed.vocab_parallel import VocabPartition
from hyper_parallel.distributed.vocab_parallel.validation import stage_reduce_scalar


def _window_size(counts, hidden, columns, chunk_size, fused):
    """Balance the last two launches and bound FP32 projection or dX scratch."""
    peers = len(counts)
    longest = max(counts)
    if not longest:
        return 1
    # Native materializes FP32 scores. Fused CCE tiles V internally, so its
    # limiting buffer is the per-window FP32 dX, not the number of columns.
    budget = (256 << 20) // (4 * hidden) if fused else min(chunk_size, (512 << 20) // (4 * columns))
    limit = max(1, budget // peers)
    waves = (longest + limit - 1) // limit
    rows = (longest + waves - 1) // waves
    # Ascend C projects 256-row tiles over the concatenated VP inputs.
    unit = 256 // gcd(256, peers) if fused else 1
    return min(limit, (rows + unit - 1) // unit * unit)


@dataclass(frozen=True)
class _Window:
    """Row order is always source rank, then local position within this window."""

    start: int
    sizes: list[int]
    part: VocabPartition

    @property
    def local(self) -> int:
        """Number of local source rows in this window."""
        return self.sizes[self.part.vp_rank]

    @property
    def offset(self) -> int:
        """Offset into the concatenated statistics for this source."""
        return sum(self.sizes[:self.part.vp_rank])

    def exchange(self, tensor: torch.Tensor, *, backward: bool = False) -> Callable[[], torch.Tensor]:
        """Launch a gather or its adjoint and retain buffer ownership until wait.

        Args:
            tensor: Local compact input or partial gradients for all sources.
            backward: Return gradients to their source and add contributions.
        """
        group = self.part.vp_group
        size = self.part.vp_size
        shape = tensor.shape[1:]
        if not backward:
            tensor = tensor.narrow(0, min(self.start, len(tensor)), self.local)
        if max(self.sizes) == min(self.sizes):
            output = tensor.new_empty((self.local if backward else sum(self.sizes), *shape))
            collective = dist.reduce_scatter_tensor if backward else dist.all_gather_into_tensor
            work = collective(output, tensor, group=group, async_op=True)
            reduce_rows = False
        else:
            # Only live SFT rows travel. The transpose returns contributions from
            # all vocabulary shards, including shards with no local supervision.
            repeated = [self.local] * size
            send, recv = (self.sizes, repeated) if backward else (repeated, self.sizes)
            output = tensor.new_empty((sum(recv), *shape))
            if not backward:
                tensor = tensor.repeat(size, *([1] * len(shape)))
            work = dist.all_to_all_single(output, tensor, recv, send, group=group, async_op=True)
            reduce_rows = backward

        def _finish(_send=tensor):
            work.wait()
            if reduce_rows:
                return output.view(size, self.local, *shape).sum(0)
            return output

        return _finish


def _windows(x, y, plan):
    """Prefetch one window ahead of projection, without materializing padded sources."""
    def _launch(window):
        return window.exchange(x), window.exchange(y)

    if plan:
        pending = _launch(plan[0])
        for index, window in enumerate(plan):
            states, labels = (wait() for wait in pending)
            if index + 1 < len(plan):
                pending = _launch(plan[index + 1])
            yield window, states, labels


def _statistics(x, w, y, backend, stripe):
    if backend != "native":
        return torch.ops.ascendc_cce._vocab_forward(
            x[None], w, y[None], stripe, 0, backend == "ascendc_full"
        )
    scores = torch.mm(x, w.t()).float()
    owned = y < len(w)
    target = scores.gather(1, y.masked_fill(~owned, 0)[:, None]).flatten().masked_fill_(~owned, 0)
    maximum = scores.amax(1)
    mass = scores.sub_(maximum[:, None]).exp_().sum(1)
    return target, maximum, mass, None


def _merge(target, maximum, mass, group):
    maximum = maximum.flatten()
    high = differentiable_all_reduce(maximum, "max", group)
    shifted = mass.flatten() * (maximum - high).exp()
    pair = torch.stack((shifted, target.flatten()))
    total, score = differentiable_all_reduce(pair, "sum", group).unbind()
    return (high - score) + total.log(), high, total


def _native_grad(x, w, y, high, total, scales, sizes):
    scores = torch.mm(x, w.t()).float()
    dz = scores.sub_(high[:, None]).exp_().div_(total[:, None])
    owned = y < len(w)
    column = y.masked_fill(~owned, 0)[:, None]
    dz.scatter_(1, column, dz.gather(1, column) - owned[:, None].float())
    for block, scale in zip(dz.split(sizes), scales.unbind(), strict=True):
        block.mul_(scale)
    dz = dz.to(x.dtype)
    return torch.mm(dz, w).float(), torch.mm(dz.t(), x)


def _grad(data, w, stripe, sizes, scales, common):
    x, y, high, total, cache = data
    if not stripe:
        return _native_grad(x, w, y, high, total, scales, sizes)

    def _evaluate(section, scale, saved):
        return torch.ops.ascendc_cce.cce_grad(
            x[section][None], w, y[section][None], high[section][None], total[section][None],
            scale, -1, stripe, check_targets=False, projection_cache=saved,
            recompute_grid=True, optimize_gemm=True, keep_accumulator=True,
        )

    # The CCE kernel applies the scalar to dW but returns unscaled FP32 dX.
    if common is not None:
        dx, dw = _evaluate(slice(None), common, cache)
        return dx[0].mul_(common), dw
    # Rank-specific loss weights require one scalar per source. Cached tiles
    # can span a source boundary, so recompute these slices without the cache.
    start = 0
    dx = torch.empty_like(x, dtype=torch.float32)
    dw = torch.zeros_like(w, dtype=torch.float32)
    for length, scale in zip(sizes, scales.unbind(), strict=True):
        if length:
            section = slice(start, start + length)
            gx, gw = _evaluate(section, scale, None)
            dx[section].copy_(gx[0].mul_(scale))
            dw.add_(gw)
            start += length
    return dx, dw


def _prepare(x, labels, part, ignore):
    labels = labels.reshape(-1)
    valid = labels != ignore
    bad = (valid & ((labels < 0) | (labels >= part.logical_rows))).any().int()
    if part.mesh_context is not None:
        # Other VP groups can share a VDP/FSDP unit. Fail the whole stage
        # before any rank enters a mismatched parameter collective.
        stage_reduce_scalar(bad, part.mesh_context, dist.ReduceOp.MAX)
    counts = differentiable_all_gather_concat(
        torch.where(bad.bool(), -1, valid.sum()).view(1), part.vp_group, part.vp_size, 0,
    ).tolist()
    if min(counts) < 0:
        raise ValueError("VP target outside the logical vocabulary")
    x = x.reshape(-1, x.size(-1))
    if counts[part.vp_rank] == len(labels):
        return x.contiguous(), labels.contiguous(), None, counts
    rows = valid.nonzero().flatten()
    return x.index_select(0, rows), labels.index_select(0, rows), rows, counts


class _VPHead(torch.autograd.Function):  # pylint: disable=abstract-method,arguments-differ
    """Pair asynchronous row exchanges explicitly inside one first-order autograd boundary."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor,
                part: VocabPartition, chunk: int, ignore: int, backend: str, stripe: int) -> torch.Tensor:
        """Compute a local numerator while every shard sees all live sources.

        Args:
            ctx: First-order differentiation state.
            x: Local hidden states.
            weight: Unsharded local vocabulary block.
            targets: Aligned global labels.
            part: Vocabulary partition for this stage.
            chunk: Native projection row limit.
            ignore: Label excluded from exchange.
            backend: Local projection implementation.
            stripe: Ascend C slab width or zero for native.
        """
        ctx.shape = x.shape
        ctx.part = part
        ctx.stripe = stripe
        x, targets, rows, counts = _prepare(x, targets, part, ignore)
        ctx.counts = counts
        step = _window_size(counts, x.size(1), len(weight), chunk, bool(stripe))
        ctx.plan = [_Window(i, [min(step, max(0, n - i)) for n in counts], part)
                    for i in range(0, max(counts), step)]
        start = part.global_row_start
        w = weight[:part.logical_rows - start]
        saved = [weight, rows]
        loss = x.new_zeros((), dtype=torch.float32)
        for window, states, labels in _windows(x, targets, ctx.plan):
            owned = (labels >= start) & (labels < start + len(w))
            local = torch.where(owned, labels - start, len(w))
            target, maximum, mass, cache = _statistics(states, w, local, backend, stripe)
            values, high, total = _merge(target, maximum, mass, part.vp_group)
            loss.add_(values.narrow(0, window.offset, window.local).sum())
            saved.extend((states, local, high, total, cache if cache is not None and cache.numel() else None))
        ctx.save_for_backward(*saved)
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, upstream: torch.Tensor) -> tuple:
        """Overlap returning dX with the next local GEMMs. Only VDP reduces dW.

        Args:
            ctx: Saved source windows and globally merged statistics.
            upstream: Scalar multiplier for the local loss numerator.
        """
        weight, rows, *saved = ctx.saved_tensors
        part = ctx.part
        w = weight[:part.logical_rows - part.global_row_start]
        dx = weight.new_zeros(ctx.shape)
        if not ctx.plan:
            return dx, torch.zeros_like(weight), None, None, None, None, None, None
        scales = differentiable_all_gather_concat(upstream.float().reshape(1), part.vp_group, part.vp_size, 0)
        common = None
        if ctx.stripe:
            active = [i for i, count in enumerate(ctx.counts) if count]
            live = scales[active]
            if torch.equal(live, live[0].expand_as(live)):
                common = live[0]
        flat = dx.reshape(-1, dx.size(-1))
        output = flat if rows is None else flat.new_empty(len(rows), flat.size(-1))
        pending = None
        dw = None
        for index, window in enumerate(ctx.plan):
            gx, gw = _grad(saved[5 * index:5 * index + 5], w, ctx.stripe, window.sizes, scales, common)
            if pending is not None:
                pending[0].copy_(pending[1]())
            destination = output[window.start:window.start + window.local]
            pending = destination, window.exchange(gx.contiguous(), backward=True)
            if dw is None:
                dw = gw.float() if len(ctx.plan) > 1 else gw
            else:
                dw.add_(gw)
            del gx, gw
        pending[0].copy_(pending[1]())
        if rows is not None:
            flat.index_copy_(0, rows, output)
        if len(w) < len(weight):
            dw = torch.nn.functional.pad(dw, (0, 0, 0, len(weight) - len(w)))
        return dx, dw.to(weight.dtype), None, None, None, None, None, None


def _validate_inputs(hidden, weight, targets, partition):
    if partition.vp_size < 2 or partition.logical_rows <= partition.physical_rows - partition.rows_per_owner:
        raise ValueError("VP head requires at least two shards, each containing live vocabulary rows")
    if hidden.ndim < 2 or weight.shape != (partition.rows_per_owner, hidden.size(-1)) or not hidden.size(-1):
        raise ValueError("Expected a local VP weight [rows_per_owner, hidden_size] after VDP unshard")
    if targets.shape != hidden.shape[:-1] or targets.dtype != torch.long:
        raise ValueError("Expected aligned int64 targets for the local VP source")
    same_device = hidden.device == weight.device == targets.device
    if not hidden.is_floating_point() or hidden.dtype != weight.dtype or not same_device:
        raise ValueError("VP hidden states and weight must share floating dtype and all inputs must share a device")


def vp_head_loss(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, partition: VocabPartition, *,
    chunk_size: int = 1024, ignore_index: int = -100, backend: str = "native",
) -> torch.Tensor:
    """Compute the local FP32 loss sum for disjoint source tokens on a VP group.

    Args:
        hidden: Local hidden states with the hidden dimension last.
        weight: VP-local weight after any VDP unshard.
        targets: Aligned int64 global labels matching the leading hidden dimensions.
        partition: Borrowed stage vocabulary partition.
        chunk_size: Maximum aggregate native projection rows, rounded up to at least one per source.
        ignore_index: Label excluded before exchanging hidden states.
        backend: Native recomputation, or Ascend C with recomputation or full projection storage.

    Returns:
        Scalar summed cross entropy for this source rank only.
    """
    _validate_inputs(hidden, weight, targets, partition)
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("VP chunk_size must be a positive integer")
    if backend not in ("native", "ascendc", "ascendc_full"):
        raise ValueError(f"Unsupported VP head backend {backend!r}")
    stripe = 0
    if backend != "native":
        if hidden.device.type != "npu" or hidden.dtype != torch.bfloat16:
            raise ValueError("Ascend C VP requires BF16 NPU inputs")
        # Native runs and configuration inspection must work without the optional dispatcher.
        try:
            import ascendc_cce  # pylint: disable=import-outside-toplevel
        except ImportError as exc:
            raise ImportError("Install the Ascend C CCE extension or set vp_lm_head to native") from exc
        ops = torch.ops.ascendc_cce
        if not all(hasattr(ops, op) for op in ("_vocab_forward", "cce_grad")):
            raise RuntimeError("The installed ascendc_cce build lacks local vocabulary kernels")
        stripe = ascendc_cce._stripe_width(hidden.size(-1))
    return _VPHead.apply(hidden, weight, targets, partition, chunk_size, ignore_index, backend, stripe)
