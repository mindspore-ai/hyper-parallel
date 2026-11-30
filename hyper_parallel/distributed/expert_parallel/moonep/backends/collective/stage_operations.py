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
"""Collective token dispatch, expert math and reverse transport leaf stages."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.distributed as dist

from hyper_parallel.distributed.expert_parallel.moonep.collective_exchange import ep_all_to_all

from ...routing.token_deduplication import ForwardTokenDedup
from ...device_token_dispatch import DeviceDispatchPlan
from .expert_forward_backward_math import (
    compute_expert_activation_gradients,
    compute_grouped_expert_outputs,
    expert_forward_values,
)
from .expert_parameter_resources import submit_expert_weight_gradients


@dataclass
class _DenseForwardOperands:
    """_ Dense Forward Operands."""

    hidden: torch.Tensor
    source_rows: torch.Tensor


@dataclass
class _DedupForwardOperands:
    """_ Dedup Forward Operands."""

    hidden: torch.Tensor
    scores: torch.Tensor


@dataclass
class DenseBackwardActivations:
    """Exactly the dense saved tensors; preact transfers to its final reader."""

    x: torch.Tensor
    preact: torch.Tensor | None
    intermediate: torch.Tensor
    boundaries: torch.Tensor
    source_rows: torch.Tensor
    input_shape: torch.Size


@dataclass
class DedupBackwardActivations:
    """Dedup saved tensors; values/probabilities retire after reverse weighting."""

    x: torch.Tensor
    preact: torch.Tensor | None
    intermediate: torch.Tensor
    boundaries: torch.Tensor
    values: torch.Tensor | None
    probabilities: torch.Tensor | None
    identity: torch.Tensor | None
    input_shape: torch.Size
    score_shape: torch.Size
    score_dtype: torch.dtype
    transport_dtype: torch.dtype
    weighted: bool


@dataclass
class _ReceivedGradient:
    """Transfer a wire buffer into compute without keeping a second reference."""

    value: torch.Tensor | None

    def take(self) -> torch.Tensor:
        """Take."""
        value, self.value = self.value, None
        return value


@dataclass
class _DedupDerivative:
    """Transfer derivative and dscore once, retaining neither after compute takes them."""

    derivative: torch.Tensor | None
    score_gradient: torch.Tensor | None

    def take(self) -> tuple:
        """Take."""
        result = self.derivative, self.score_gradient
        self.derivative = self.score_gradient = None
        return result


@dataclass
class _TokenGradientReturn:
    """Keep only the source result, token fence, and original collective work."""

    returned: torch.Tensor
    ready: Any
    work: Any


def restore_expert_row_order(
    values: torch.Tensor, order: torch.Tensor, output: torch.Tensor | None = None
) -> torch.Tensor:
    """Copy a producer-validated row permutation with one writer per destination.

    Args:
        values: Complete expert-major matrix.
        order: Bijection from expert rows to original wire rows.
        output: Optional private receive storage whose prior readers have completed.

    Returns:
        The matrix restored to wire order, with unchanged value bits.
    """
    restored = torch.empty_like(values) if output is None else output
    if (
        order.shape != (values.shape[0],)
        or restored.shape != values.shape
        or restored.dtype != values.dtype
        or restored.device != values.device
    ):
        raise ValueError('expert row permutation must cover the complete matching output matrix')
    if values.numel() == 0:
        return restored
    if values.device.type == 'npu':
        # TorchNPU remains optional for CPU and CUDA routing.
        import torch_npu  # pylint: disable=import-outside-toplevel

        return torch_npu.npu_scatter_nd_update_(restored, order.int().reshape(-1, 1), values)
    return restored.index_copy_(0, order.long(), values)


class _CollectiveStageOperations:
    """Borrow static expert configuration and its unique parameter resources."""

    def __init__(self, executor: Any, resources: Any, statistics: Any) -> None:
        """init  ."""
        self.executor, self.resources, self.statistics = executor, resources, statistics

    @staticmethod
    def resolve_home_weight_gradient_delivery(prepared: Any, computed: tuple) -> tuple:
        """Read the already-published pair; never wait for FSDP's remote G here."""
        return computed

    def _compute_and_publish_weight_gradients(self, plan: Any, values: tuple, publish: Callable) -> tuple:
        scheduler = getattr(self.executor.owner, 'hsdp_scheduler', None)
        return submit_expert_weight_gradients(
            self.executor,
            self.resources,
            self.statistics,
            plan,
            values,
            scheduler,
            publish_home_gradient_delivery=publish,
        )


class DenseCollectiveStages(_CollectiveStageOperations):
    """Selection/FD-only stages retain the original outer score weighting."""

    def prepare_forward_operands(self, plan: Any, arguments: tuple, weights: Any) -> Any:
        """Prepare original token operands without acquiring weights or launching communication."""
        hidden, source_rows = arguments
        return _DenseForwardOperands(hidden, source_rows)

    def dispatch_forward_tokens(self, plan: Any, prepared: _DenseForwardOperands) -> Any:
        """Submit the original forward token exchange and retain its required readers."""
        executor = self.executor
        hidden, source_rows = prepared.hidden, prepared.source_rows
        forward = plan.token_transport if isinstance(plan.token_transport, ForwardTokenDedup) else None
        device_forward = plan.token_transport if isinstance(plan.token_transport, DeviceDispatchPlan) else None
        with torch.profiler.record_function("moonep::all_to_all_v::token_dispatch"):
            if device_forward is not None:
                x = self.resources.device_dispatcher.forward(
                    hidden,
                    device_forward,
                    counted=executor.token_dedup and executor.forward_ratio > 0.0,
                    ratio=executor.forward_ratio,
                )
            else:
                payload = hidden.reshape(-1, hidden.shape[-1]).index_select(
                    0, source_rows if forward is None else forward.forward_tokens
                )
                sends = plan.token_send if forward is None else list(forward.forward_send)
                receives = plan.token_recv if forward is None else list(forward.forward_recv)
                received = ep_all_to_all(payload, sends, receives, executor.group) if executor.ranks > 1 else payload
                x = received.index_select(0, plan.sort_order if forward is None else forward.target_rows)
        return x

    def compute_forward_experts(self, plan: Any, prepared: Any, incoming: torch.Tensor, weights: tuple) -> Any:
        """Evaluate the original expert GEMMs and activation after weight readiness."""
        executor = self.executor
        x = incoming
        gate_up, down = weights
        with torch.profiler.record_function("moonep::expert_forward"):
            output, saved = expert_forward_values(
                x, gate_up, down, plan.boundaries, executor.limit, compute_grouped_expert_outputs, executor.activation
            )
        return output, saved

    def return_forward_outputs_to_source(self, plan: Any, prepared: Any, computed: tuple) -> Any:
        """Submit expert outputs back to their original source ranks."""
        executor = self.executor
        output, _saved = computed
        forward = plan.token_transport if isinstance(plan.token_transport, ForwardTokenDedup) else None
        device_forward = plan.token_transport if isinstance(plan.token_transport, DeviceDispatchPlan) else None
        if forward is not None or device_forward is not None:
            restored = restore_expert_row_order(output, plan.sort_order)
        else:
            restored = torch.empty_like(output)
            restored[plan.sort_order] = output
        with torch.profiler.record_function("moonep::all_to_all_v::token_return"):
            return (
                ep_all_to_all(restored, plan.token_recv, plan.token_send, executor.group)
                if executor.ranks > 1
                else restored
            )

    def combine_forward_outputs(self, plan: Any, prepared: Any, computed: Any, returned: torch.Tensor) -> Any:
        """Finish source combination at the original forward boundary."""
        return returned

    def prepare_backward_operands(
        self, plan: Any, decoded: DenseBackwardActivations, grad_output: torch.Tensor, weights: tuple
    ) -> Any:
        """Expose precisely the original backward operands after checkpoint replay."""
        return decoded, grad_output

    def dispatch_output_gradients(self, plan: Any, prepared: tuple) -> Any:
        """Submit dY transport with the original score-weighting boundary."""
        executor = self.executor
        _decoded, grad_output = prepared
        with torch.profiler.record_function("moonep::all_to_all_v::token_return_backward"):
            received = (
                ep_all_to_all(grad_output.contiguous(), plan.token_send, plan.token_recv, executor.group)
                if executor.ranks > 1
                else grad_output
            )
        return _ReceivedGradient(received)

    def compute_expert_gradients(
        self,
        plan: Any,
        prepared: tuple,
        incoming: _ReceivedGradient,
        weights: tuple,
        *,
        submit_input_gradients_to_source: Callable,
        submit_replica_gradient_payload: Callable,
        publish_home_gradient_delivery: Callable,
    ) -> Any:
        """Compute dX and full expert dW, invoking submissions at the original producer points."""
        executor = self.executor
        decoded, _grad_output = prepared
        x, preact, intermediate, boundaries = decoded.x, decoded.preact, decoded.intermediate, decoded.boundaries
        decoded.preact = None
        received = incoming.take()
        gate_up, down = weights
        derivative = received.index_select(0, plan.sort_order)
        with torch.profiler.record_function("moonep::input_gradients"):
            mid = compute_grouped_expert_outputs(derivative, down.transpose(-1, -2), boundaries)
            du = compute_expert_activation_gradients(mid, preact, executor.limit, executor.activation)
            del mid, preact
            expert_dx = compute_grouped_expert_outputs(du, gate_up.transpose(-1, -2), boundaries)
            # The private dV receive buffer has no readers after the gather.
            # Reuse it for dX packing without overwriting an autograd input.
            packed = received if executor.ranks > 1 else torch.empty_like(expert_dx)
            if isinstance(plan.token_transport, (ForwardTokenDedup, DeviceDispatchPlan)):
                packed = restore_expert_row_order(expert_dx, plan.sort_order, output=packed)
            else:
                packed.zero_()
                packed.index_add_(0, plan.sort_order, expert_dx)
        submit_input_gradients_to_source((expert_dx, packed))
        del expert_dx, received, packed
        with torch.profiler.record_function("moonep::weight_gradients"):
            return self._compute_and_publish_weight_gradients(
                plan, (x, intermediate, derivative, du), publish_home_gradient_delivery
            )

    def submit_input_gradient_return(self, plan: Any, payload: tuple) -> Any:
        """Submit the original dX return without waiting for replica gradient completion."""
        executor = self.executor
        expert_dx, packed = payload
        returned = (
            expert_dx
            if expert_dx.shape[0] == sum(plan.token_send)
            else packed.new_empty((sum(plan.token_send), packed.shape[-1]))
        )
        ready, work = None, None
        stream = self.resources.gradient_stream(executor, packed.device) if executor.ranks > 1 else None
        if executor.ranks > 1 and stream is not None:
            stream.wait_stream(torch.npu.current_stream(packed.device))
            with torch.npu.stream(stream), torch.profiler.record_function(
                "moonep::all_to_all_v::token_dispatch_backward"
            ):
                work = dist.all_to_all_single(
                    returned, packed, plan.token_send, plan.token_recv, group=executor.group, async_op=True
                )
                work.wait()
                packed.record_stream(stream)
                returned.record_stream(stream)
                ready = torch.npu.Event()
                ready.record(stream)
            returned.record_stream(torch.npu.current_stream(packed.device))
        else:
            with torch.profiler.record_function("moonep::all_to_all_v::token_dispatch_backward"):
                returned = (
                    ep_all_to_all(packed, plan.token_recv, plan.token_send, executor.group)
                    if executor.ranks > 1
                    else packed
                )
        return _TokenGradientReturn(returned, ready, work)

    def combine_input_and_score_gradients(
        self, plan: Any, prepared: tuple, computed: Any, dx_return: _TokenGradientReturn
    ) -> Any:
        """Join the original token return and restore source dX and router gradients."""
        decoded, _grad_output = prepared
        source_rows = decoded.source_rows
        returned, ready = dx_return.returned, dx_return.ready
        if ready is not None:
            # This event covers token return only, before the later replica G.
            torch.npu.current_stream(returned.device).wait_event(ready)
        dx = returned.new_zeros(decoded.input_shape).reshape(-1, returned.shape[-1])
        dx.index_add_(0, source_rows, returned)
        return dx.reshape(decoded.input_shape), None


class DedupCollectiveStages(_CollectiveStageOperations):
    """Full score-aware dedup retains BC before canonical full-K dW."""

    def prepare_forward_operands(self, plan: Any, arguments: tuple, weights: Any) -> Any:
        """Prepare original token operands without acquiring weights or launching communication."""
        hidden, scores = arguments
        return _DedupForwardOperands(hidden, scores)

    def dispatch_forward_tokens(self, plan: Any, prepared: _DedupForwardOperands) -> Any:
        """Submit the original forward token exchange and retain its required readers."""
        executor = self.executor
        dedup = plan.token_transport
        hidden, scores = prepared.hidden, prepared.scores
        x, probabilities = dedup.dispatch_with_scores(
            hidden.reshape(-1, hidden.shape[-1]), scores.reshape(-1, executor.top_k)
        )
        return x, probabilities

    def compute_forward_experts(self, plan: Any, prepared: Any, incoming: tuple, weights: tuple) -> Any:
        """Evaluate the original expert GEMMs and activation after weight readiness."""
        executor = self.executor
        dedup = plan.token_transport
        x, probabilities = incoming
        gate_up, down = weights
        values, saved = expert_forward_values(
            x, gate_up, down, plan.boundaries, executor.limit, compute_grouped_expert_outputs, executor.activation
        )
        identity = (
            torch.empty(0, dtype=torch.int32, device=values.device)
            if dedup.complete_backward_inverse is not None
            else torch.arange(values.shape[0], dtype=torch.int32, device=values.device)
        )
        return values, saved, probabilities, identity

    def return_forward_outputs_to_source(self, plan: Any, prepared: Any, computed: tuple) -> Any:
        """Submit expert outputs back to their original source ranks."""
        values, _saved, probabilities, _identity = computed
        hidden = prepared.hidden
        return plan.token_transport.return_weighted(values, probabilities, hidden.numel() // hidden.shape[-1])

    def combine_forward_outputs(self, plan: Any, prepared: Any, computed: Any, returned: torch.Tensor) -> Any:
        """Finish source combination at the original forward boundary."""
        return returned

    def prepare_backward_operands(
        self, plan: Any, decoded: DedupBackwardActivations, grad_output: torch.Tensor, weights: tuple
    ) -> Any:
        """Expose precisely the original backward operands after checkpoint replay."""
        return decoded, grad_output

    def dispatch_output_gradients(self, plan: Any, prepared: tuple) -> Any:
        """Submit dY transport with the original score-weighting boundary."""
        executor = self.executor
        dedup = plan.token_transport
        decoded, grad_output = prepared
        values, probabilities, identity = decoded.values, decoded.probabilities, decoded.identity
        decoded.values = decoded.probabilities = decoded.identity = None
        with torch.profiler.record_function('moonep::dedup::return_backward'):
            payload = grad_output.index_select(0, dedup.backward_tokens)
            received = ep_all_to_all(payload, list(dedup.backward_send), list(dedup.backward_recv), executor.group)
            if decoded.weighted:
                if dedup.complete_backward_inverse is not None:
                    members = dedup.backward_target_members
                    weights = probabilities.reshape(-1).index_select(0, members).reshape(-1, executor.top_k)
                    derivative, grouped_scores = torch.ops.npu.npu_moe_token_unpermute_grad(
                        values, received, members, weights
                    )
                    score_gradient = grouped_scores.reshape(-1).index_select(0, dedup.complete_backward_inverse)
                elif values.shape[0]:
                    expanded = received.index_select(0, dedup.backward_lookup)
                    derivative, score_gradient = torch.ops.npu.npu_moe_token_unpermute_grad(
                        values, expanded, identity, probabilities.reshape(-1, 1)
                    )
                else:
                    derivative, score_gradient = torch.empty_like(values), torch.empty_like(probabilities)
            else:
                expanded = received.index_select(0, dedup.backward_lookup)
                derivative = expanded * probabilities[:, None]
                score_gradient = (expanded * values).sum(-1)
        expanded = None
        del values, probabilities, identity, payload, received
        return _DedupDerivative(derivative, score_gradient)

    def compute_expert_gradients(
        self,
        plan: Any,
        prepared: tuple,
        incoming: tuple,
        weights: tuple,
        *,
        submit_input_gradients_to_source: Callable,
        submit_replica_gradient_payload: Callable,
        publish_home_gradient_delivery: Callable,
    ) -> Any:
        """Compute dX and full expert dW, invoking submissions at the original producer points."""
        executor = self.executor
        dedup = plan.token_transport
        decoded, _grad_output = prepared
        x, preact, intermediate, boundaries = decoded.x, decoded.preact, decoded.intermediate, decoded.boundaries
        decoded.preact = None
        derivative, score_gradient = incoming.take()
        gate_up, down = weights
        with torch.profiler.record_function('moonep::input_gradients'):
            mid = compute_grouped_expert_outputs(derivative, down.transpose(-1, -2), boundaries)
            du = compute_expert_activation_gradients(mid, preact, executor.limit, executor.activation)
            del mid, preact
            expert_dx = compute_grouped_expert_outputs(du, gate_up.transpose(-1, -2), boundaries)
            packed = dedup.pack_backward(expert_dx, score_gradient)
        submit_input_gradients_to_source(packed)
        del packed, expert_dx, score_gradient
        with torch.profiler.record_function("moonep::weight_gradients"):
            return self._compute_and_publish_weight_gradients(
                plan, (x, intermediate, derivative, du), publish_home_gradient_delivery
            )

    def submit_input_gradient_return(self, plan: Any, packed: torch.Tensor) -> Any:
        """Submit the original dX return without waiting for replica gradient completion."""
        executor = self.executor
        dedup = plan.token_transport
        returned = packed.new_empty((sum(dedup.backward_source_split_rows), packed.shape[-1]))
        ready, work = None, None
        stream = self.resources.gradient_stream(executor, packed.device) if executor.ranks > 1 else None
        if stream is not None:
            stream.wait_stream(torch.npu.current_stream(packed.device))
            with torch.npu.stream(stream), torch.profiler.record_function('moonep::dedup::dispatch_backward'):
                work = dist.all_to_all_single(
                    returned,
                    packed,
                    list(dedup.backward_source_split_rows),
                    list(dedup.backward_target_split_rows),
                    group=executor.group,
                    async_op=True,
                )
                work.wait()
                packed.record_stream(stream)
                returned.record_stream(stream)
                ready = torch.npu.Event()
                ready.record(stream)
            returned.record_stream(torch.npu.current_stream(packed.device))
        elif executor.ranks > 1:
            returned = ep_all_to_all(
                packed, list(dedup.backward_target_split_rows), list(dedup.backward_source_split_rows), executor.group
            )
        else:
            returned = packed
        return _TokenGradientReturn(returned, ready, work)

    def combine_input_and_score_gradients(
        self, plan: Any, prepared: tuple, computed: Any, dx_return: _TokenGradientReturn
    ) -> Any:
        """Join the original token return and restore source dX and router gradients."""
        dedup = plan.token_transport
        decoded, _grad_output = prepared
        returned, ready = dx_return.returned, dx_return.ready
        if ready is not None:
            torch.npu.current_stream(returned.device).wait_event(ready)
        hidden_gradient, scores_gradient = dedup.unpack_backward(
            returned,
            tokens=decoded.input_shape.numel() // decoded.input_shape[-1],
            transport_dtype=decoded.transport_dtype,
            score_dtype=decoded.score_dtype,
            score_shape=decoded.score_shape,
        )
        return hidden_gradient.reshape(decoded.input_shape), scores_gradient
