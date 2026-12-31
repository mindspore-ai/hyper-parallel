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
"""Call-local chunk transport and bounded forward and backward windows."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any, Iterator

import torch
import torch.distributed as dist

from hyper_parallel.components.ops import moe_token_permute, moe_token_unpermute
from hyper_parallel.distributed.expert_parallel.collectives import (
    ep_all_to_all_async, ep_exchange_counts, ep_split_sizes,
)
from hyper_parallel.distributed.expert_parallel.receive_permutation import (
    generate_permute_indices, invert_permutation, try_generate_receive_pair,
)


@dataclass
class ChunkPlan:
    """Per-block metadata, with a transient handoff for the optional last input."""

    start: int
    end: int
    counts: torch.Tensor
    send: list[int] | None = None
    receive: list[int] | None = None
    reorder: torch.Tensor | None = None
    restore: torch.Tensor | None = None
    order: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    keep_input: bool = False
    cached_input: torch.Tensor | None = None


@dataclass
class _Pending:
    send: torch.Tensor | None
    result: torch.Tensor | None

    def take(self) -> torch.Tensor:
        """Wait before the first read and retain the send storage until then."""
        if self.result is None:
            raise RuntimeError("A chunk exchange can only be consumed once")
        # The Gloo fallback is already materialized.
        result = self.result.wait() if hasattr(self.result, "wait") else self.result
        self.send = self.result = None
        return result

    def drain(self) -> None:
        """Release an unconsumed exchange on exceptional exit."""
        if self.result is not None:
            self.take()


def _exchange(values, plan, mesh, reverse=False):
    if mesh is None:
        return _Pending(values, values)
    send, receive = (plan.receive, plan.send) if reverse else (plan.send, plan.receive)
    values = values.contiguous()
    result = ep_all_to_all_async(values, send, receive, mesh.get_group())
    return _Pending(values, result)


def _receive(pending, plan):
    raw = pending.take()
    return raw if plan.reorder is None else raw.index_select(0, plan.reorder)


def _return(values, plan, mesh):
    if plan.restore is not None:
        values = values.index_select(0, plan.restore)
    return _exchange(values, plan, mesh, reverse=True)


def _slot_counts(ids, num_experts):
    flat = ids.reshape(-1).long()
    return flat.new_zeros(num_experts).scatter_add_(0, flat, torch.ones_like(flat))


def _received_plan(start, end, received, send, receive):
    total = sum(receive)
    pair = try_generate_receive_pair(received, total)
    if pair is not None:
        return ChunkPlan(start, end, received.sum(0), send, receive, *pair)
    degree, local_experts = received.shape
    reorder, local = generate_permute_indices(received.reshape(-1), local_experts, degree, total)
    return ChunkPlan(start, end, local, send, receive, reorder, invert_permutation(reorder))


def _budgeted_window(counts, spans, mesh, row_limit):
    # A single count collective replaces both the peer exchange and a separate
    # MAX vote. Only metadata is replicated, never the token features.
    degree, width = mesh.size(), len(spans)
    group = mesh.get_group()
    outgoing = torch.stack(counts)
    gathered = outgoing.new_empty(degree * width, outgoing.shape[1])
    dist.all_gather_into_tensor(gathered, outgoing, group=group, async_op=True).wait()
    # [source, block, destination, local expert]. All peers derive the same
    # decision, including owners receiving no rows in the final block.
    gathered = gathered.view(degree, width, degree, -1)
    incoming = gathered[:, :, dist.get_rank(group)]
    maximum = gathered[:, -1].sum((0, 2)).max().view(1)
    send = outgoing.view(width, degree, -1).sum(2)
    receive = incoming.sum(2).t()
    sizes = ep_split_sizes(torch.cat((send.reshape(-1), receive.reshape(-1), maximum)))
    plans = []
    for index, (start, end) in enumerate(spans):
        left, right = index * degree, (width + index) * degree
        plans.append(_received_plan(start, end, incoming[:, index], sizes[left:left + degree],
                                    sizes[right:right + degree]))
    plans[-1].keep_input = sizes[-1] <= row_limit
    return plans


def _prepare_window(ids, spans, num_experts, mesh, row_limit=0):
    counts = [_slot_counts(ids[start:end], num_experts) for start, end in spans]
    if mesh is None:
        return [ChunkPlan(start, end, rows) for (start, end), rows in zip(spans, counts)]

    if row_limit:
        return _budgeted_window(counts, spans, mesh, row_limit)

    # Each peer gets the counts for both blocks in one fixed-size message.
    degree = mesh.size()
    width = len(spans)
    by_peer = [rows.view(degree, -1) for rows in counts]
    packed = by_peer[0] if width == 1 else torch.cat(by_peer, dim=1)
    incoming = ep_exchange_counts(packed, mesh.get_group())
    sent = packed.view(degree, width, -1)
    received = incoming.view(degree, width, -1)
    # Read both directions and all blocks together. Keep the feature exchanges per block.
    totals = torch.cat((sent.sum(2), received.sum(2)), dim=1)
    splits = ep_split_sizes(totals.reshape(-1))
    plans = []
    for index, (start, end) in enumerate(spans):
        send = splits[index::2 * width]
        receive = splits[width + index::2 * width]
        plans.append(_received_plan(start, end, received[:, index], send, receive))
    return plans


def _shared_result(value):
    if isinstance(value, tuple):
        result, bias = value
        return result if bias is None else result + bias
    return value


@dataclass
class _Block:
    plan: ChunkPlan
    hidden: torch.Tensor
    ids: torch.Tensor
    scores: torch.Tensor
    x: _Pending | None = None
    p: _Pending | None = None
    y: _Pending | None = None
    shared: torch.Tensor | None = None

    def launch(self, mesh: Any, weighted: bool, shared: Any) -> None:
        """Start dispatch, then submit the first shared projection.

        Args:
            mesh: Ordinary expert group or None for local execution.
            weighted: Dispatch route weights alongside the input.
            shared: Optional shared expert to run in two stages.
        """
        rows, self.plan.order, self.plan.positions = moe_token_permute(self.hidden.contiguous(), self.ids.contiguous())
        self.x = _exchange(rows, self.plan, mesh)
        if weighted:
            self.p = _exchange(self.scores.reshape(-1).index_select(0, self.plan.order), self.plan, mesh)
        if shared is not None:
            self.shared = shared(self.hidden, stage="fc1")

    def consume(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Transfer ready expert inputs to the compute stage."""
        return _receive(self.x, self.plan), None if self.p is None else _receive(self.p, self.plan)

    def compute(self, inputs: tuple, runtime: Any, weights: tuple) -> None:
        """Start combine before submitting the second shared projection.

        Args:
            inputs: Expert rows and optional dispatch probabilities.
            runtime: Per-call expert and communication settings.
            weights: Local packed gate/up and down projection tensors.
        """
        values, probabilities = inputs
        if self.plan.keep_input:
            self.plan.cached_input = values
        rows = runtime.experts.compute_experts(values, self.plan.counts, *weights, probabilities)
        self.y = _return(rows, self.plan, runtime.mesh)
        if self.shared is not None:
            self.shared = _shared_result(runtime.shared(self.shared, stage="fc2"))

    def finish(self, output: torch.Tensor, runtime: Any) -> None:
        """Restore the original token layout and apply each probability exactly once.

        Args:
            output: Destination in unexpanded source order.
            runtime: Expert configuration including the weighting policy.
        """
        values = self.y.take()
        probs = torch.ones_like(self.scores) if runtime.weighted else self.scores
        result = moe_token_unpermute(values.contiguous(), self.plan.positions.long(), probs.contiguous())
        if runtime.shared is not None:
            shared = self.shared if self.shared is not None else _shared_result(runtime.shared(self.hidden))
            result = result + shared
        output[self.plan.start:self.plan.end].copy_(result)
        self.shared = None

    def close(self) -> None:
        """Drain all launches, including failures between the X and p exchanges."""
        for pending in (self.x, self.p, self.y):
            if pending is not None:
                pending.drain()


def _window(blocks, runtime, output, weights):
    shared = runtime.shared if runtime.split_shared else None
    first = blocks[0]
    try:
        first.launch(runtime.mesh, runtime.weighted, shared)
        inputs = first.consume()
        if len(blocks) == 2:
            blocks[1].launch(runtime.mesh, runtime.weighted, shared)
        first.compute(inputs, runtime, weights)
        del inputs
        if len(blocks) == 2:
            blocks[1].compute(blocks[1].consume(), runtime, weights)
        for block in blocks:
            block.finish(output, runtime)
    finally:
        for block in blocks:
            block.close()


def chunk_forward(runtime: Any, flat: torch.Tensor, ids: torch.Tensor,
                  scores: torch.Tensor, weights: tuple) -> tuple[torch.Tensor, list[ChunkPlan]]:
    """Run a fixed one- or two-block window with metadata ready before dispatch.

    Args:
        runtime: Validated execution resources for this invocation.
        flat: Local source tokens [N,H].
        ids: Final model-selected expert IDs [N,K].
        scores: Differentiable probabilities [N,K] from the original router.
        weights: Forward-only local packed projections.

    Returns:
        Local output and per-block plans, in original source order.
    """
    plans = []
    output = torch.empty_like(flat)
    step = runtime.chunk_size
    width = 2 * step if runtime.forward_overlap else step
    for offset in range(0, flat.shape[0], width):
        spans = [(start, min(start + step, flat.shape[0]))
                 for start in range(offset, min(offset + width, flat.shape[0]), step)]
        row_limit = 0
        if spans[-1][1] == flat.shape[0] and runtime.mesh is not None:
            limit = runtime.cache_bytes // (flat.shape[1] * flat.element_size())
            # The busiest owner receives at least the average over EP.
            if limit >= (spans[-1][1] - spans[-1][0]) * scores.shape[-1]:
                row_limit = limit
        current = _prepare_window(ids, spans, runtime.experts.config.num_experts, runtime.mesh, row_limit)
        plans.extend(current)
        blocks = [_Block(plan, flat[start:end], ids[start:end], scores[start:end])
                  for plan, (start, end) in zip(current, spans)]
        _window(blocks, runtime, output, weights)
    return output, plans


class BackwardWindow:
    """Own at most one future X exchange in the current layer's reverse pass."""

    def __init__(self, flat: torch.Tensor, plans: list[ChunkPlan], mesh: Any, top_k: int) -> None:
        """Borrow the unpacked input and this invocation's remaining plans."""
        self.flat, self.plans, self.mesh, self.top_k = flat, plans, mesh, top_k
        self.pending = None
        self.plan = None
        self.gradient = None
        self.return_dx = self.return_dp = None

    def _launch(self, plan):
        if self.pending is not None:
            raise RuntimeError("Chunk MoE supports only one future X exchange")
        rows = self.flat[plan.start:plan.end].index_select(0, plan.order // self.top_k)
        self.pending = _exchange(rows, plan, self.mesh)
        self.plan = plan

    def _rows(self, plan):
        if plan.cached_input is not None:
            if self.pending is not None:
                raise RuntimeError("Cached expert inputs cannot have a pending reload")
            rows, plan.cached_input = plan.cached_input, None
            return rows
        if self.pending is None:
            self._launch(plan)
        if self.plan is not plan:
            raise RuntimeError("Chunk MoE prefetch does not match the next routing plan")
        rows = _receive(self.pending, plan)
        self.pending, self.plan = None, None
        return rows

    def inputs(self, plan: ChunkPlan, scores: torch.Tensor, grad: torch.Tensor,
               prefetch: bool, defer_gradient: bool = False,
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | Callable[[], torch.Tensor]]:
        """Delay G until the down projection when no future X needs the overlap window.

        Args:
            plan: Routing and group lengths for this reverse block.
            scores: Original route weights for this block.
            grad: Unexpanded output gradient in source order.
            prefetch: Permit a single future input dispatch.
            defer_gradient: Return a single-use receiver when replay can cover the wait.
        """
        if self.gradient is not None and self.gradient.result is not None:
            raise RuntimeError("The previous output gradient has not been consumed")
        rows = self._rows(plan)
        probs = scores.reshape(-1).index_select(0, plan.order)
        probs = _receive(_exchange(probs, plan, self.mesh), plan)
        gradient = grad.index_select(0, plan.order // self.top_k)
        pending = _exchange(gradient, plan, self.mesh)
        if defer_gradient and not (prefetch and self.plans):
            self.gradient = pending
            return rows, probs, partial(_receive, pending, plan)
        gradient = _receive(pending, plan)
        if prefetch and self.plans:
            self._launch(self.plans[-1])
        return rows, probs, gradient

    def restore(self, plan: ChunkPlan, dx: torch.Tensor, dp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return expert gradients and reduce repeated token contributions.

        Args:
            plan: Original block routing.
            dx: Expert input gradients.
            dp: Expert probability gradients.
        """
        rows = _return(dx, plan, self.mesh).take()
        result = rows.new_zeros((plan.end - plan.start, rows.shape[1]))
        result.index_add_(0, plan.order // self.top_k, rows)
        probs = _return(dp, plan, self.mesh).take().index_select(0, plan.positions)
        return result, probs.view(-1, self.top_k)

    def launch_return(self, plan: ChunkPlan, dx: torch.Tensor, dp: torch.Tensor) -> None:
        """Submit both gradient returns in collective order with independent send buffers.

        Args:
            plan: Original block routing.
            dx: Expert input gradients.
            dp: Expert probability gradients.
        """
        if self.return_dx is not None or self.return_dp is not None:
            raise RuntimeError("Previous expert return has not been consumed")
        self.return_dx = _return(dx, plan, self.mesh)
        self.return_dp = _return(dp, plan, self.mesh)

    def finish_return(self, plan: ChunkPlan) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce top-k input contributions and restore probability slots at first use.

        Args:
            plan: Routing of the pending gradient returns.
        """
        rows = self.return_dx.take()
        result = rows.new_zeros((plan.end - plan.start, rows.shape[1]))
        result.index_add_(0, plan.order // self.top_k, rows)
        probs = self.return_dp.take().index_select(0, plan.positions)
        self.return_dx = self.return_dp = None
        return result, probs.view(-1, self.top_k)

    def close(self) -> None:
        """Drain prefetch and partial gradient returns, including failures in shared replay."""
        if self.pending is not None:
            self.pending.drain()
            self.pending, self.plan = None, None
        for pending in (self.gradient, self.return_dx, self.return_dp):
            if pending is not None:
                pending.drain()
        self.gradient = None
        self.return_dx = self.return_dp = None


@contextmanager
def backward_window(flat: torch.Tensor, plans: list[ChunkPlan], mesh: Any, top_k: int) -> Iterator[BackwardWindow]:
    """Manage the single prefetch slot of one reverse pass.

    Args:
        flat: Unexpanded layer input.
        plans: Remaining forward plans, consumed from the end.
        mesh: Ordinary expert group or None for local execution.
        top_k: Number of selected experts per token.
    """
    window = BackwardWindow(flat, plans, mesh, top_k)
    try:
        yield window
    finally:
        window.close()
