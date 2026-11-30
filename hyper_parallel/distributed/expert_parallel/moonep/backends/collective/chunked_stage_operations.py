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
"""Row-local chunk leaf stages, driven by the common execution Flow."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch

from ...schedules.chunked_expert_math import source_gradients, store_rows, view_rows
from ...schedules.chunked_token_pipeline import combine_chunk_source_outputs, prepare_chunk_phase_resources
from .expert_forward_backward_math import (
    compute_expert_activation_gradients,
    compute_grouped_expert_outputs,
    expert_forward_values,
)
from .expert_parameter_resources import submit_expert_weight_gradients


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
    home_shapes: tuple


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
    output_dtype: torch.dtype


class ChunkedCollectiveStages:
    """One-round math and source packing; common Flow owns lazy W and completion."""

    def __init__(self, executor: Any, resources: Any, statistics: Any) -> None:
        """init  ."""
        self.executor, self.resources, self.statistics = executor, resources, statistics
        self.backend = executor.chunked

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
        output = buffers.output.reshape_as(source)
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
        return _ChunkBackwardOperands(streams, chunks, buffers, source, full_dy, full_du, decoded, grad_output.dtype)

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

    def compute_complete_expert_weight_gradients(
        self, plan: Any, prepared: _ChunkBackwardOperands, publish: Callable
    ) -> Any:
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
                getattr(self.executor.owner, 'hsdp_scheduler', None),
                prepared.chunks.canonical_order,
                publish_home_gradient_delivery=publish,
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
