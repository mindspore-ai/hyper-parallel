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
"""Explicit expert forward/backward order and saved-tensor ownership."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
from torch.autograd.function import once_differentiable

from .backends.collective.chunked_stage_operations import ChunkBackwardActivations
from .backends.collective.stage_operations import DedupBackwardActivations, DenseBackwardActivations
from .backends.megakernel.stage_operations import MegakernelBackwardActivations
from .checkpoint_replay import is_replaying
from .schedules.chunked_token_pipeline import run_chunk_dispatch_compute_return


@contextmanager
def _megakernel_failure_scope(service: Any):
    """Poison only after the existing Megakernel admission boundary."""
    try:
        yield
    except BaseException:
        service.policy.poisoned = True
        raise


def publish_parameter_gradient_delivery(executor: Any, home: Any, remote: Any = None) -> tuple:
    """Publish at the producer; standalone returns the real home gradient pair.

    Args:
        executor: Binding borrowing the original parameter owner.
        home: Local home expert gradient contribution.
        remote: In-flight remote replica gradient packet, if any.
    """
    extension = getattr(executor, 'gradient_owner', None)
    if extension is not None:
        extension.publish_expert_gradients(home, remote)
        return None, None
    return home


class DenseExpertFunction(torch.autograd.Function):
    """Keep the six-input ABI, stage order and saved activations together."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        home_gate_up: torch.Tensor,
        home_down: torch.Tensor,
        key: Any,
        runtime: Any,
        source_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Submit this expert forward in its original last-reader order.

        Args:
            ctx: Autograd context owning this invocation's saved tensors and metadata.
            hidden: Original source token activations.
            home_gate_up: Current restored home gate/up Parameter view.
            home_down: Current restored home down Parameter view.
            key: Original invocation key reused during checkpoint replay.
            runtime: The owning execution Service.
            source_rows: Source-token row for each dispatched selection.

        Returns:
            Source output with the backend's original autograd ABI.
        """
        _binding, plan = runtime.executions[key]
        operations = runtime.stages[key.layer][0]
        prepared = operations.prepare_forward_operands(plan, (hidden, source_rows), None)
        incoming = operations.dispatch_forward_tokens(plan, prepared)
        weights = runtime.acquire_expert_weight_views(key)
        computed = operations.compute_forward_experts(plan, prepared, incoming, weights)
        _output, saved = computed
        ctx.save_for_backward(saved.x, saved.preact, saved.intermediate, saved.boundaries, source_rows)
        ctx.key, ctx.runtime = (key, runtime)
        ctx.shapes, ctx.input_shape = ((home_gate_up.shape, home_down.shape), hidden.shape)
        if not is_replaying():
            runtime.release_expert_weight_lease(key)
        returned = operations.return_forward_outputs_to_source(plan, prepared, computed)
        return operations.combine_forward_outputs(plan, prepared, computed, returned)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Submit dX and dW at their producers, then retire this invocation.

        Args:
            ctx: Autograd context owning this invocation's saved tensors and metadata.
            grad_output: Gradient of this Function's returned source output.

        Returns:
            Gradients in the exact order of the corresponding forward inputs.
        """
        runtime, key = ctx.runtime, ctx.key
        operations = runtime.stages[key.layer][0]
        runtime.policy.begin_backward_execution(runtime, key)
        x, preact, intermediate, boundaries, source_rows = ctx.saved_tensors
        decoded = DenseBackwardActivations(x, preact, intermediate, boundaries, source_rows, ctx.input_shape)
        # Stages retire individual saved fields at their final reader. Do not keep
        # unpacked checkpoint tensors alive through a second Function-local alias.
        del x, preact, intermediate, boundaries, source_rows
        executor, plan = runtime.executions[key]
        runtime.prepare_backward_weight_access(executor, key)
        weights = runtime.acquire_expert_weight_views(key)
        prepared = operations.prepare_backward_operands(plan, decoded, grad_output, weights)
        dx_return = None

        def submit_input_gradients_to_source(payload: Any) -> Any:
            """Submit dX when its producer has finished writing it."""
            nonlocal dx_return
            dx_return = operations.submit_input_gradient_return(plan, payload)
            return dx_return

        def submit_replica_gradient_payload(payload: Any) -> None:
            """Submit replica gradients at the existing producer boundary."""
            operations.submit_replica_weight_gradients(payload)

        def publish_home_gradient_delivery(home: Any, remote: Any = None) -> tuple:
            """Retain asynchronous contributions until the FSDP pre-reduce boundary.

            Args:
                home: Local home expert gradient contribution.
                remote: In-flight remote replica gradient packet, if any.
            """
            return publish_parameter_gradient_delivery(executor, home, remote)

        incoming = operations.dispatch_output_gradients(plan, prepared)
        computed = operations.compute_expert_gradients(
            plan,
            prepared,
            incoming,
            weights,
            submit_input_gradients_to_source=submit_input_gradients_to_source,
            submit_replica_gradient_payload=submit_replica_gradient_payload,
            publish_home_gradient_delivery=publish_home_gradient_delivery,
        )
        home_gate, home_down = operations.resolve_home_weight_gradient_delivery(prepared, computed)
        runtime.release_expert_weight_lease(key)
        dx, ds = operations.combine_input_and_score_gradients(plan, prepared, computed, dx_return)
        hg, hd = (home_gate, home_down)
        if hg is not None and (hg.shape, hd.shape) != ctx.shapes:
            raise RuntimeError('MoonEP完整归属梯度与真实参数输入形状不一致')
        runtime.complete_expert_execution(key)
        runtime.prepare_next_weights_after_backward(key, dx.device)
        return dx, home_gate, home_down, None, None, None


class DedupExpertFunction(torch.autograd.Function):
    """Keep the six-input ABI, stage order and saved activations together."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        scores: torch.Tensor,
        home_gate_up: torch.Tensor,
        home_down: torch.Tensor,
        key: Any,
        runtime: Any,
    ) -> torch.Tensor:
        """Submit this expert forward in its original last-reader order.

        Args:
            ctx: Autograd context owning this invocation's saved tensors and metadata.
            hidden: Original source token activations.
            scores: Differentiable source routing scores.
            home_gate_up: Current restored home gate/up Parameter view.
            home_down: Current restored home down Parameter view.
            key: Original invocation key reused during checkpoint replay.
            runtime: The owning execution Service.

        Returns:
            Source output with the backend's original autograd ABI.
        """
        _binding, plan = runtime.executions[key]
        operations = runtime.stages[key.layer][1]
        prepared = operations.prepare_forward_operands(plan, (hidden, scores), None)
        incoming = operations.dispatch_forward_tokens(plan, prepared)
        weights = runtime.acquire_expert_weight_views(key)
        computed = operations.compute_forward_experts(plan, prepared, incoming, weights)
        values, saved, probabilities, identity = computed
        ctx.save_for_backward(
            saved.x, saved.preact, saved.intermediate, saved.boundaries, values, probabilities, identity
        )
        ctx.key, ctx.runtime = (key, runtime)
        ctx.input_shape, ctx.score_shape = (hidden.shape, scores.shape)
        ctx.shapes = (home_gate_up.shape, home_down.shape)
        ctx.score_dtype = scores.dtype
        ctx.transport_dtype = hidden.dtype if scores.element_size() < hidden.element_size() else scores.dtype
        ctx.weighted = (
            values.device.type == 'npu' and values.dtype == torch.bfloat16 and (probabilities.dtype == torch.float32)
        )
        if not is_replaying():
            runtime.release_expert_weight_lease(key)
        returned = operations.return_forward_outputs_to_source(plan, prepared, computed)
        return operations.combine_forward_outputs(plan, prepared, computed, returned)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Submit dX and dW at their producers, then retire this invocation.

        Args:
            ctx: Autograd context owning this invocation's saved tensors and metadata.
            grad_output: Gradient of this Function's returned source output.

        Returns:
            Gradients in the exact order of the corresponding forward inputs.
        """
        runtime, key = ctx.runtime, ctx.key
        operations = runtime.stages[key.layer][1]
        runtime.policy.begin_backward_execution(runtime, key)
        x, preact, intermediate, boundaries, values, probabilities, identity = ctx.saved_tensors
        ctx.maybe_clear_saved_tensors()
        decoded = DedupBackwardActivations(
            x,
            preact,
            intermediate,
            boundaries,
            values,
            probabilities,
            identity,
            ctx.input_shape,
            ctx.score_shape,
            ctx.score_dtype,
            ctx.transport_dtype,
            ctx.weighted,
        )
        del x, preact, intermediate, boundaries, values, probabilities, identity
        executor, plan = runtime.executions[key]
        runtime.prepare_backward_weight_access(executor, key)
        weights = runtime.acquire_expert_weight_views(key)
        prepared = operations.prepare_backward_operands(plan, decoded, grad_output, weights)
        dx_return = None

        def submit_input_gradients_to_source(payload: Any) -> Any:
            """Submit dX when its producer has finished writing it."""
            nonlocal dx_return
            dx_return = operations.submit_input_gradient_return(plan, payload)
            return dx_return

        def submit_replica_gradient_payload(payload: Any) -> None:
            """Submit replica gradients at the existing producer boundary."""
            operations.submit_replica_weight_gradients(payload)

        def publish_home_gradient_delivery(home: Any, remote: Any = None) -> tuple:
            """Retain asynchronous contributions until the FSDP pre-reduce boundary.

            Args:
                home: Local home expert gradient contribution.
                remote: In-flight remote replica gradient packet, if any.
            """
            return publish_parameter_gradient_delivery(executor, home, remote)

        incoming = operations.dispatch_output_gradients(plan, prepared)
        computed = operations.compute_expert_gradients(
            plan,
            prepared,
            incoming,
            weights,
            submit_input_gradients_to_source=submit_input_gradients_to_source,
            submit_replica_gradient_payload=submit_replica_gradient_payload,
            publish_home_gradient_delivery=publish_home_gradient_delivery,
        )
        home_gate, home_down = operations.resolve_home_weight_gradient_delivery(prepared, computed)
        runtime.release_expert_weight_lease(key)
        dx, ds = operations.combine_input_and_score_gradients(plan, prepared, computed, dx_return)
        hg, hd = (home_gate, home_down)
        if hg is not None and (hg.shape, hd.shape) != ctx.shapes:
            raise RuntimeError('dedup home gradients differ from their real owner parameters')
        runtime.complete_expert_execution(key)
        runtime.prepare_next_weights_after_backward(key, dx.device)
        return dx, ds, home_gate, home_down, None, None


class MegakernelExpertFunction(torch.autograd.Function):
    """Keep the six-input ABI, stage order and saved activations together."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        scores: torch.Tensor,
        home_gate_up: torch.Tensor,
        home_down: torch.Tensor,
        key: Any,
        runtime: Any,
    ) -> torch.Tensor:
        """Submit this expert forward in its original last-reader order.

        Args:
            ctx: Autograd context owning this invocation's saved tensors and metadata.
            hidden: Original source token activations.
            scores: Differentiable source routing scores.
            home_gate_up: Current restored home gate/up Parameter view.
            home_down: Current restored home down Parameter view.
            key: Original invocation key reused during checkpoint replay.
            runtime: The owning execution Service.

        Returns:
            Source output with the backend's original autograd ABI.
        """
        hidden, scores = hidden.detach(), scores.detach()
        _binding, plan = runtime.executions[key]
        operations = runtime.stages[key.layer]
        with _megakernel_failure_scope(runtime):
            weights = runtime.acquire_expert_weight_views(key)
            prepared = operations.prepare_forward_operands(plan, (hidden, scores, home_down), weights)
            incoming = operations.dispatch_forward_tokens(plan, prepared)
            computed = operations.compute_forward_experts(plan, prepared, incoming, weights)
            returned = operations.return_forward_outputs_to_source(plan, prepared, computed)
            finished = operations.combine_forward_outputs(
                plan, prepared, computed, returned, arguments=(hidden, scores, home_down)
            )
            _result, state, returned = finished
            executor, plan = runtime.executions[key]
            if plan.grouped is None:
                ctx.save_for_backward(state.x, state.preact, returned, scores, plan.order)
            else:
                ctx.save_for_backward(state.x, state.preact, prepared.compute.output, prepared.incoming.scalars)
            ctx.score_shape, ctx.score_dtype = (scores.shape, scores.dtype)
            ctx.group_metadata = prepared.group_metadata if executor.backward_ratio > 0.0 else None
            ctx.key, ctx.runtime = (key, runtime)
            ctx.shapes = (home_gate_up.shape, home_down.shape)
            ctx.tokens = hidden.shape[0]
            if not is_replaying():
                runtime.release_expert_weight_lease(key)
            result = finished[0]
        return result.detach()

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Submit dX and dW at their producers, then retire this invocation.

        Args:
            ctx: Autograd context owning this invocation's saved tensors and metadata.
            grad_output: Gradient of this Function's returned source output.

        Returns:
            Gradients in the exact order of the corresponding forward inputs.
        """
        runtime, key = ctx.runtime, ctx.key
        operations = runtime.stages[key.layer]
        runtime.policy.begin_backward_execution(runtime, key)
        with _megakernel_failure_scope(runtime):
            saved = ctx.saved_tensors
            decoded = MegakernelBackwardActivations(
                saved, ctx.shapes, ctx.group_metadata, ctx.tokens, ctx.score_shape, ctx.score_dtype
            )
            del saved
            executor, plan = runtime.executions[key]
            runtime.prepare_backward_weight_access(executor, key)
            weights = runtime.acquire_expert_weight_views(key)
            prepared = operations.prepare_backward_operands(plan, decoded, grad_output, weights)
            dx_return = None

            def submit_input_gradients_to_source(payload: Any) -> Any:
                """Submit dX when its producer has finished writing it."""
                nonlocal dx_return
                dx_return = operations.submit_input_gradient_return(plan, payload)
                return dx_return

            def submit_replica_gradient_payload(payload: Any) -> None:
                """Submit replica gradients at the existing producer boundary."""
                operations.submit_replica_weight_gradients(payload)

            def publish_home_gradient_delivery(home: Any, remote: Any = None) -> tuple:
                """Retain asynchronous contributions until the FSDP pre-reduce boundary.

                Args:
                    home: Local home expert gradient contribution.
                    remote: In-flight remote replica gradient packet, if any.
                """
                return publish_parameter_gradient_delivery(executor, home, remote)

            incoming = operations.dispatch_output_gradients(plan, prepared, decoded=decoded)
            computed = operations.compute_expert_gradients(
                plan,
                prepared,
                incoming,
                weights,
                submit_input_gradients_to_source=submit_input_gradients_to_source,
                submit_replica_gradient_payload=submit_replica_gradient_payload,
                publish_home_gradient_delivery=publish_home_gradient_delivery,
            )
            deferred = getattr(executor, 'gradient_owner', None) is not None
            home_gate, home_down = (
                prepared.gradient.outputs if deferred
                else operations.resolve_home_weight_gradient_delivery(prepared, computed)
            )
            dx, ds = operations.combine_input_and_score_gradients(plan, prepared, computed, dx_return, decoded=decoded)
            accumulated = getattr(prepared.gradient, 'accumulated', False)
            if not accumulated and tuple((value.shape for value in (home_gate, home_down))) != ctx.shapes:
                raise RuntimeError('complete sparse gradients must match the actual autograd parameter inputs')
            runtime.release_expert_weight_lease(key)
            runtime.complete_expert_execution(key)
            ctx.group_metadata = None
            home = operations.select_weight_gradient_delivery(prepared, computed, (home_gate, home_down))
            home_gate, home_down = publish_home_gradient_delivery(home, prepared.gradient if deferred else None)
            runtime.prepare_next_weights_after_backward(key, dx.device)
            return dx, ds, home_gate, home_down, None, None


class ChunkExpertFunction(torch.autograd.Function):
    """Nine-input chunk ABI with explicit interleaved dispatch and gradient producers."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        scores: torch.Tensor,
        home_gate_up: torch.Tensor,
        home_down: torch.Tensor,
        key: Any,
        runtime: Any,
        backend: Any,
        plan: Any,
        needed: bool,
    ) -> torch.Tensor:
        """Preserve chunk last-reader, saved-tensor and complete-dW milestones."""
        operations = runtime.stages[key.layer][2]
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
            ctx.key, ctx.runtime, ctx.backend, ctx.plan = (key, runtime, backend, plan)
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
        runtime, key = ctx.runtime, ctx.key
        operations = runtime.stages[key.layer][2]
        runtime.policy.begin_backward_execution(runtime, key)
        executor, plan = runtime.executions[key]
        scores, source_output, full_x, full_a, *preacts = ctx.saved_tensors
        decoded = ChunkBackwardActivations(
            scores, source_output, full_x, full_a, preacts, ctx.need_scores, ctx.home_shapes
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

        def publish_home_gradient_delivery(home: Any, remote: Any = None) -> tuple:
            """Publish home gradient delivery.

            Args:
                home: Local home expert gradient contribution.
                remote: In-flight remote replica gradient packet, if any.
            """
            return publish_parameter_gradient_delivery(executor, home, remote)

        def compute_and_deliver_complete_weight_gradients() -> None:
            """Compute and deliver complete weight gradients."""
            nonlocal home_gate, home_down
            home_gate, home_down = operations.compute_complete_expert_weight_gradients(
                plan, prepared, publish_home_gradient_delivery
            )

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
        ctx.plan = None
        return (dx.to(grad_output.dtype), ds, home_gate, home_down, None, None, None, None, None)
