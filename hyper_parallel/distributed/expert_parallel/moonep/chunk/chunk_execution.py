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
"""Chunk schedule and expert autograd."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch

from .chunk_pipeline import (
    ChunkedTokenPipeline, combine_chunk_source_outputs, prepare_chunk_phase_resources, run_chunk_dispatch_compute_return,
)
from torch.autograd.function import once_differentiable

from .chunk_plan import DeviceChunk, prepare_chunk_plan
from ..checkpoint_replay import is_replaying
from ..collective import CollectiveExecution
from ..expert_math import (
    compute_expert_activation_gradients,
    compute_grouped_expert_outputs,
    expert_forward_values,
)
from ..expert_parameters import submit_expert_weight_gradients


@dataclass
class _ChunkForwardOperands:
    """Original chunk F locals; no runtime/key/plan/weight ownership."""

    streams: Any
    chunks: Any
    buffers: Any
    full_x: torch.Tensor | None
    full_a: torch.Tensor | None
    source: torch.Tensor
    flat_scores: torch.Tensor
    saved: list
    hidden: torch.Tensor
    scores: torch.Tensor
    needed: bool
    need_scores: bool


@dataclass
class ChunkBackwardActivations:
    """Chunk Backward Activations."""

    scores: torch.Tensor
    source_output: torch.Tensor
    full_x: torch.Tensor
    full_a: torch.Tensor
    preacts: list
    need_scores: bool


@dataclass
class _ChunkBackwardOperands:
    """Original chunk B locals; saved preacts follow their original lifetime."""

    streams: Any
    chunks: Any
    buffers: Any
    source: torch.Tensor
    full_dy: torch.Tensor
    full_du: torch.Tensor
    decoded: ChunkBackwardActivations


class ChunkCollectiveExecution(CollectiveExecution):
    """One-round math and source packing; common Flow owns lazy W and completion."""

    def __init__(self, executor: Any, resources: Any, statistics: Any) -> None:
        """init  ."""
        super().__init__(executor, resources, statistics)
        self.backend = ChunkedTokenPipeline(executor.group, executor.chunk_rows)

    def prepare_chunked_forward_operands(self, plan: Any, arguments: tuple, needs_score_gradient: bool) -> Any:
        """Allocate original chunk activations and bounded physical I/O storage."""
        hidden, scores, home_down, needed = arguments
        executor, backend = self.executor, self.backend
        need_scores = needed and needs_score_gradient
        streams, chunks, buffers = prepare_chunk_phase_resources(backend, plan, executor, hidden, scores, needed)
        rows = sum(plan.token_recv)
        full_x = hidden.new_empty((rows, hidden.shape[-1])) if needed else None
        full_a = hidden.new_empty((rows, home_down.shape[1])) if needed else None
        if needed:
            buffers.direct_receive = [
                view_rows(full_x, chunk) if chunk.receive_order is None else None for chunk in chunks
            ]
        source, flat_scores = hidden.reshape(-1, hidden.shape[-1]), scores.reshape(-1)
        return _ChunkForwardOperands(
            streams, chunks, buffers, full_x, full_a, source, flat_scores, [], hidden, scores, needed, need_scores
        )

    def pack_forward_token_chunks(self, prepared: _ChunkForwardOperands) -> Any:
        """Pack forward token chunks."""
        return prepared.source.index_select(0, prepared.chunks.source_tokens)

    def compute_chunk_forward_experts(
        self, prepared: _ChunkForwardOperands, ordinal: int, chunk: Any, received: torch.Tensor, weights: tuple
    ) -> Any:
        """Compute chunk forward experts."""
        executor = self.executor
        needed, full_x, full_a, saved = prepared.needed, prepared.full_x, prepared.full_a, prepared.saved
        gate_up, down = weights
        begin, end = chunk.spec.expert_slot_begin, chunk.spec.expert_slot_end
        if chunk.receive_order is not None and needed:
            ordered = view_rows(full_x, chunk)
            torch.index_select(received, 0, chunk.receive_order, out=ordered)
        else:
            ordered = received.index_select(0, chunk.receive_order) if chunk.receive_order is not None else received
        if needed and chunk.receive_order is None:
            ordered = store_rows(full_x, chunk, ordered)
        value, state = expert_forward_values(
            ordered,
            gate_up[begin:end],
            down[begin:end],
            chunk.boundaries,
            executor.limit,
            compute_grouped_expert_outputs,
            executor.activation,
        )
        if needed:
            store_rows(full_a, chunk, state.intermediate)
            saved.append(state.preact)
        return value

    def combine_returned_token_chunks(
        self, plan: Any, prepared: _ChunkForwardOperands, chunk: Any, returned: torch.Tensor
    ) -> Any:
        """Combine returned token chunks."""
        executor = self.executor
        streams, chunks, buffers = prepared.streams, prepared.chunks, prepared.buffers
        flat_scores, scores = prepared.flat_scores, prepared.scores
        output = buffers.output.reshape_as(prepared.source)
        streams.protect(chunks.wire_inverse, plan.unpermute_indices)
        streams.protect(flat_scores, chunks.source_order)
        if buffers.cache_return:
            if chunk.source_end == scores.numel():
                output.copy_(
                    combine_chunk_source_outputs(
                        buffers.source_output, chunks.source_order, flat_scores.reshape(-1, executor.top_k)
                    )
                )
        else:
            selected = flat_scores.index_select(0, chunk.source_choices).float()
            output.index_add_(0, chunk.source_tokens, returned.float() * selected[:, None])

    def prepare_source_gradient_order_after_return_submission(self, prepared: _ChunkForwardOperands) -> Any:
        """Prepare source gradient order after return submission."""
        if prepared.needed:
            _ = prepared.chunks.source_gradient_order

    def prepare_chunked_forward_saved_tensors(self, prepared: _ChunkForwardOperands) -> Any:
        """Prepare chunked forward saved tensors."""
        cache = (
            prepared.buffers.source_output
            if prepared.need_scores
            else prepared.hidden.new_empty((0, prepared.hidden.shape[-1]))
        )
        return prepared.scores, cache, prepared.full_x, prepared.full_a, *prepared.saved

    def get_chunked_forward_output(self, prepared: _ChunkForwardOperands) -> Any:
        """Get chunked forward output."""
        return prepared.buffers.output.to(prepared.hidden.dtype)

    def prepare_chunked_backward_operands(
        self, plan: Any, decoded: ChunkBackwardActivations, grad_output: torch.Tensor
    ) -> Any:
        """Prepare full expert derivatives while preserving chunk receive aliases."""
        executor, backend = self.executor, self.backend
        scores, source_output, full_x, full_a = decoded.scores, decoded.source_output, decoded.full_x, decoded.full_a
        streams, chunks, buffers = prepare_chunk_phase_resources(
            backend,
            plan,
            executor,
            grad_output,
            scores,
            True,
            source_cache=source_output if decoded.need_scores else None,
        )
        source = grad_output.reshape(-1, grad_output.shape[-1])
        full_dy = grad_output.new_empty((full_x.shape[0], source.shape[-1]))
        full_du = grad_output.new_empty((full_x.shape[0], full_a.shape[-1] * 2))
        buffers.direct_receive = [
            view_rows(full_dy, chunk) if chunk.receive_order is None else None for chunk in chunks
        ]
        return _ChunkBackwardOperands(streams, chunks, buffers, source, full_dy, full_du, decoded)

    def pack_output_gradient_chunks(self, prepared: _ChunkBackwardOperands) -> Any:
        """Pack output gradient chunks."""
        decoded = prepared.decoded
        source, chunks, buffers = prepared.source, prepared.chunks, prepared.buffers
        scores, source_output = decoded.scores, decoded.source_output
        selected = source.index_select(0, chunks.source_tokens)
        probabilities = scores.reshape(-1).index_select(0, chunks.source_choices).float()[:, None]
        if decoded.need_scores and selected.shape[0]:
            weighted, derivative = source_gradients(selected, source_output, probabilities, buffers.source_indices)
            buffers.score_gradient = derivative
            return weighted
        torch.mul(selected, probabilities, out=selected)
        if decoded.need_scores:
            buffers.score_gradient = scores.new_empty((0, 1))
        return selected

    def compute_chunk_input_gradients(
        self,
        prepared: _ChunkBackwardOperands,
        ordinal: int,
        chunk: Any,
        received: torch.Tensor,
        weights: tuple,
        compute_and_deliver_complete_weight_gradients: Callable,
    ) -> Any:
        """Compute chunk input gradients."""
        executor = self.executor
        full_dy, full_du, chunks, preacts = (
            prepared.full_dy,
            prepared.full_du,
            prepared.chunks,
            prepared.decoded.preacts,
        )
        gate_up, down = weights
        begin, end = chunk.spec.expert_slot_begin, chunk.spec.expert_slot_end
        if chunk.receive_order is not None:
            value = view_rows(full_dy, chunk)
            torch.index_select(received, 0, chunk.receive_order, out=value)
        else:
            value = store_rows(full_dy, chunk, received)
        mid = compute_grouped_expert_outputs(value, down[begin:end].transpose(-1, -2), chunk.boundaries)
        du = compute_expert_activation_gradients(mid, preacts[ordinal], executor.limit, executor.activation)
        du = store_rows(full_du, chunk, du)
        if ordinal + 1 == len(chunks):
            compute_and_deliver_complete_weight_gradients()
        return compute_grouped_expert_outputs(du, gate_up[begin:end].transpose(-1, -2), chunk.boundaries)

    def combine_returned_gradient_chunks(
        self, prepared: _ChunkBackwardOperands, chunk: Any, returned: torch.Tensor
    ) -> Any:
        """Combine returned gradient chunks."""
        executor = self.executor
        streams, chunks, buffers, source = prepared.streams, prepared.chunks, prepared.buffers, prepared.source
        scores = prepared.decoded.scores
        if chunk.source_end == scores.numel():
            streams.protect(chunks.source_gradient_order)
            unit_scores = torch.ones_like(scores).reshape(-1, executor.top_k)
            buffers.output.reshape_as(source).copy_(
                combine_chunk_source_outputs(buffers.source_output, chunks.source_gradient_order, unit_scores)
            )

    def compute_complete_expert_weight_gradients(self, plan: Any, prepared: _ChunkBackwardOperands) -> Any:
        """Compute complete expert weight gradients."""
        with torch.profiler.record_function('moonep_chunked::weight_gradients'):
            prepared.streams.protect(prepared.chunks.canonical_order)
            values = prepared.decoded.full_x, prepared.decoded.full_a, prepared.full_dy, prepared.full_du
            return submit_expert_weight_gradients(
                self.executor,
                self.resources,
                self.statistics,
                plan,
                values,
                prepared.chunks.canonical_order,
            )

    def combine_chunk_input_and_score_gradients(self, prepared: _ChunkBackwardOperands) -> Any:
        """Combine chunk input and score gradients."""
        decoded = prepared.decoded
        streams, chunks, buffers = prepared.streams, prepared.chunks, prepared.buffers
        scores = decoded.scores
        score_gradient = None
        if decoded.need_scores:
            streams.protect(chunks.source_order)
            score_gradient = buffers.score_gradient.reshape(-1).index_select(0, chunks.source_order).view_as(scores)
        return buffers.output, score_gradient
    def build_token_plan(self, key, hidden, ids, scores, *, graphs, prepare_home_layout, admit_dedup=None):
        """Build the standard expert layout with per-round token controls."""
        if ids.shape != scores.shape or ids.numel() != hidden.numel() // hidden.shape[-1] * self.executor.top_k:
            raise ValueError("MoonEP routing dimensions differ from the token shape")
        return prepare_chunk_plan(self.executor, ids.reshape(-1).long(), graphs, prepare_home_layout)

    def run_forward(self, runtime, key, hidden, scores, weights):
        """Submit interleaved forward rounds and preserve inference retirement."""
        needed = torch.is_grad_enabled() and any(value.requires_grad for value in (hidden, scores, *weights))
        raw = ChunkExpertFunction.apply(hidden, scores, *weights, key, runtime, needed)
        runtime.finish_raw(key, raw)
        return raw

    def retire_plan(self, plan):
        """Clear the per-invocation round layout when its key retires."""
        self.backend.forget(plan)

    def run_backward(self, ctx, grad_output):
        """Run the path-specific expert backward."""
        runtime, key = ctx.runtime, ctx.key
        operations = self
        runtime.policy.begin_backward_execution(runtime, key)
        executor, plan = runtime.executions[key]
        scores, source_output, full_x, full_a, *preacts = ctx.saved_tensors
        decoded = ChunkBackwardActivations(
            scores, source_output, full_x, full_a, preacts, ctx.need_scores
        )
        del scores, source_output, full_x, full_a, preacts
        runtime.prepare_backward_weight_access(executor, key)
        prepared = operations.prepare_chunked_backward_operands(plan, decoded, grad_output)
        weights = None
        home_gate = home_down = None

        def acquire_chunk_expert_weights() -> tuple:
            """Acquire chunk expert weights."""
            nonlocal weights
            if weights is None:
                weights = runtime.acquire_expert_weight_views(key)
            return weights

        def compute_and_deliver_complete_weight_gradients() -> None:
            """Compute and deliver complete weight gradients."""
            nonlocal home_gate, home_down
            home_gate, home_down = operations.compute_complete_expert_weight_gradients(plan, prepared)

        def compute_backward_chunk(ordinal: int, chunk: Any, received: torch.Tensor) -> torch.Tensor:
            """Compute backward chunk."""
            return operations.compute_chunk_input_gradients(
                prepared,
                ordinal,
                chunk,
                received,
                acquire_chunk_expert_weights(),
                compute_and_deliver_complete_weight_gradients,
            )

        def release_backward_weights_after_chunk_submission() -> None:
            """Release backward weights after chunk submission."""
            acquire_chunk_expert_weights()
            if not prepared.chunks:
                compute_and_deliver_complete_weight_gradients()
            runtime.release_expert_weight_lease(key)

        run_chunk_dispatch_compute_return(
            prepared.chunks,
            prepared.streams,
            prepared.buffers,
            operations.backend.group,
            lambda: operations.pack_output_gradient_chunks(prepared),
            compute_backward_chunk,
            lambda chunk, returned: operations.combine_returned_gradient_chunks(prepared, chunk, returned),
            release_backward_weights_after_chunk_submission,
            'B',
        )
        dx, ds = operations.combine_chunk_input_and_score_gradients(prepared)
        if home_gate is not None and tuple((value.shape for value in (home_gate, home_down))) != ctx.home_shapes:
            raise RuntimeError('chunked owner gradients differ from the real home parameter shapes')
        runtime.complete_expert_execution(key)
        runtime.prepare_next_weights_after_backward(key, dx.device)
        return dx.to(grad_output.dtype), ds, home_gate, home_down, None, None, None


class ChunkExpertFunction(torch.autograd.Function):
    """Seven-input chunk ABI with explicit interleaved dispatch and gradient producers."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        scores: torch.Tensor,
        home_gate_up: torch.Tensor,
        home_down: torch.Tensor,
        key: Any,
        runtime: Any,
        needed: bool,
    ) -> torch.Tensor:
        """Preserve chunk last-reader, saved-tensor and complete-dW milestones."""
        operations = runtime.stages[key.layer]
        _executor, plan = runtime.executions[key]
        prepared = operations.prepare_chunked_forward_operands(
            plan, (hidden, scores, home_down, needed), ctx.needs_input_grad[1]
        )
        weights = None

        def acquire_chunk_expert_weights() -> tuple:
            """Acquire chunk expert weights."""
            nonlocal weights
            if weights is None:
                weights = runtime.acquire_expert_weight_views(key)
            return weights

        def compute_forward_chunk(ordinal: int, chunk: Any, received: torch.Tensor) -> torch.Tensor:
            """Compute forward chunk."""
            return operations.compute_chunk_forward_experts(
                prepared, ordinal, chunk, received, acquire_chunk_expert_weights()
            )

        def release_forward_weights_after_chunk_submission() -> None:
            """Release forward weights after chunk submission."""
            acquire_chunk_expert_weights()
            if not is_replaying():
                runtime.release_expert_weight_lease(key)
                operations.prepare_source_gradient_order_after_return_submission(prepared)

        run_chunk_dispatch_compute_return(
            prepared.chunks,
            prepared.streams,
            prepared.buffers,
            operations.backend.group,
            lambda: operations.pack_forward_token_chunks(prepared),
            compute_forward_chunk,
            lambda chunk, returned: operations.combine_returned_token_chunks(plan, prepared, chunk, returned),
            release_forward_weights_after_chunk_submission,
            'F',
        )
        if prepared.needed:
            saved_inputs = operations.prepare_chunked_forward_saved_tensors(prepared)
            ctx.save_for_backward(*saved_inputs)
            ctx.key, ctx.runtime = key, runtime
            ctx.home_shapes, ctx.need_scores = ((home_gate_up.shape, home_down.shape), prepared.need_scores)
        return operations.get_chunked_forward_output(prepared)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Preserve chunk last-reader, saved-tensor and complete-dW milestones.

        Args:
            ctx: Autograd context owning this invocation's saved tensors and metadata.
            grad_output: Gradient of this Function's returned source output.

        Returns:
            Gradients in the exact order of the corresponding forward inputs.
        """
        return ctx.runtime.stages[ctx.key.layer].run_backward(ctx, grad_output)


def view_rows(value: torch.Tensor, chunk: DeviceChunk) -> torch.Tensor:
    """Return the chunk's contiguous rows in the complete expert activation cache."""
    begin, rows = chunk.spec.arena_row_span
    return value[begin : begin + rows]


def store_rows(value: torch.Tensor, chunk: DeviceChunk, source: torch.Tensor) -> torch.Tensor:
    """Write cached rows only when their storage and layout differ from the source."""
    view = view_rows(value, chunk)
    if view.data_ptr() != source.data_ptr() or view.stride() != source.stride():
        view.copy_(source)
    return view


def source_gradients(
    gradient: torch.Tensor, values: torch.Tensor, probabilities: torch.Tensor, indices: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute weighted expert gradients and FP32 route-score derivatives for one entry block.

    Args:
        gradient: Output gradients gathered once per source choice, shaped ``[entries, hidden]``.
        values: Saved expert outputs in the same entry order and dtype as ``gradient``.
        probabilities: FP32 router weights, shaped ``[entries, 1]``.
        indices: Cached INT32 identity permutation for this block on NPU; unused on CPU.

    Returns:
        Weighted gradients in the input dtype and FP32 score derivatives shaped ``[entries, 1]``.

    Note:
        Treating every entry as an independent TopK=1 token lets the CANN reverse
        combine operate on a partial route table without constructing FP32 hidden tables.
    """
    if gradient.device.type == 'npu':
        return torch.ops.npu.npu_moe_token_unpermute_grad(values, gradient, indices, probabilities)
    selected = gradient.float()
    return ((selected * probabilities).to(gradient.dtype), (selected * values.float()).sum(-1, keepdim=True))
