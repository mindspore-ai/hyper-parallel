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
"""Dense collective execution and expert autograd."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from hyper_parallel.components.ops import moe_token_unpermute
from hyper_parallel.components.quantization.functional.mxfp8_gmm_func import MXFP8GroupedLinear

from .checkpoint_replay import is_replaying
from .collective_exchange import ep_all_to_all
from .routing.plan import DenseExecutionPlan, prepare_plan
from .expert_math import (
    compute_expert_activation_gradients,
    compute_grouped_expert_outputs,
    expert_forward_values,
)
from .expert_parameters import submit_expert_weight_gradients


@dataclass
class _TokenGradientReturn:
    """Keep the source result, token fence and collective work through the join."""

    returned: torch.Tensor
    ready: Any
    work: Any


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
class _ReceivedGradient:
    """Transfer a wire buffer into compute without keeping a second reference."""

    value: torch.Tensor | None

    def take(self) -> torch.Tensor:
        """Take."""
        value, self.value = self.value, None
        return value


def combine_selection_outputs(
    hidden: torch.Tensor, returned: torch.Tensor, scores: torch.Tensor, plan: DenseExecutionPlan, source_rows: torch.Tensor
) -> torch.Tensor:
    """Restore original token order while preserving FP32 router-weight gradients."""
    if hidden.device.type == "npu" and returned.numel():
        return moe_token_unpermute(
            returned,
            plan.unpermute_indices,
            scores.float().contiguous(),
        ).reshape_as(hidden)
    selected_scores = scores.reshape(-1).index_select(0, plan.dispatch_order)
    weighted = returned * selected_scores[:, None]
    result = torch.zeros_like(hidden.reshape(-1, hidden.shape[-1]), dtype=weighted.dtype)
    return result.index_add(0, source_rows, weighted).to(hidden.dtype).reshape_as(hidden)


class MoonEPCollectiveExecution:
    """Dense selection stages retain the original outer score weighting."""

    def __init__(self, executor: Any, resources: Any) -> None:
        """Borrow the expert binding and shared parameter resources."""
        self.executor, self.resources = executor, resources
        self.mx = MXFP8GroupedLinear() if getattr(executor, "precision", "bf16") == "mxfp8" else None

    def _mx_gmm(self, inputs, weight, boundaries, *, backward=False):
        if not inputs.shape[0]:
            return inputs.new_empty((0, weight.shape[-1 if backward else -2]))
        quantized = self.mx.quantize_input(inputs, rowwise=True, colwise=False, group_list=boundaries, group_list_type=0)
        return self.mx.grouped_matmul(quantized, weight, layout="NN" if backward else "NT",
                                      group_list=boundaries, group_type=0, group_list_type=0,
                                      output_dtype=inputs.dtype)

    def _mx_weight_grad(self, inputs, derivative, boundaries):
        if not inputs.shape[0]:
            return inputs.new_zeros((boundaries.numel(), inputs.shape[-1], derivative.shape[-1]))
        args = dict(rowwise=False, colwise=True, group_list=boundaries, group_list_type=0)
        left = self.mx.quantize_grad_output(derivative, **args)
        right = self.mx.quantize_input(inputs, **args)
        return self.mx.grouped_matmul(left, right, layout="TN", group_list=boundaries,
                                      group_type=2, group_list_type=0, output_dtype=inputs.dtype).mT.contiguous()

    def dispatch_forward_tokens(self, plan: Any, hidden: torch.Tensor, source_rows: torch.Tensor) -> torch.Tensor:
        """Submit the original forward token exchange and retain its required readers."""
        executor = self.executor
        payload = hidden.reshape(-1, hidden.shape[-1]).index_select(0, source_rows)
        received = (
            ep_all_to_all(payload, plan.token_send, plan.token_recv, executor.group)
            if executor.ranks > 1 else payload
        )
        x = received.index_select(0, plan.sort_order)
        return x

    def compute_forward_experts(self, plan: Any, incoming: torch.Tensor, weights: tuple) -> Any:
        """Evaluate the original expert GEMMs and activation after weight readiness."""
        executor = self.executor
        x = incoming
        gate_up, down = weights
        output, saved = expert_forward_values(
            x, gate_up, down, plan.boundaries, executor.limit,
            self._mx_gmm if self.mx is not None else compute_grouped_expert_outputs, executor.activation,
        )
        return output, saved

    def return_forward_outputs_to_source(self, plan: Any, output: torch.Tensor) -> torch.Tensor:
        """Submit expert outputs back to their original source ranks."""
        executor = self.executor
        restored = torch.empty_like(output)
        restored[plan.sort_order] = output
        return (
            ep_all_to_all(restored, plan.token_recv, plan.token_send, executor.group)
            if executor.ranks > 1
            else restored
        )

    def dispatch_output_gradients(
        self, plan: Any, _decoded: DenseBackwardActivations, grad_output: torch.Tensor
    ) -> _ReceivedGradient:
        """Submit dY transport with the original score-weighting boundary."""
        executor = self.executor
        received = (
            ep_all_to_all(grad_output.contiguous(), plan.token_send, plan.token_recv, executor.group)
            if executor.ranks > 1
            else grad_output
        )
        return _ReceivedGradient(received)

    def compute_expert_gradients(
        self,
        plan: Any,
        decoded: DenseBackwardActivations,
        incoming: _ReceivedGradient,
        weights: tuple,
    ) -> tuple[_TokenGradientReturn, tuple]:
        """Submit the token dX return before computing and publishing expert dW."""
        executor = self.executor
        x, preact, intermediate, boundaries = decoded.x, decoded.preact, decoded.intermediate, decoded.boundaries
        decoded.preact = None
        received = incoming.take()
        gate_up, down = weights
        derivative = received.index_select(0, plan.sort_order)
        mid = (self._mx_gmm(derivative, down, boundaries, backward=True) if self.mx is not None else
               compute_grouped_expert_outputs(derivative, down.transpose(-1, -2), boundaries))
        du = compute_expert_activation_gradients(mid, preact, executor.limit, executor.activation)
        del mid, preact
        expert_dx = (self._mx_gmm(du, gate_up, boundaries, backward=True) if self.mx is not None else
                     compute_grouped_expert_outputs(du, gate_up.transpose(-1, -2), boundaries))
        # The private dV receive buffer has no readers after the gather.
        # Reuse it for dX packing without overwriting an autograd input.
        packed = received if executor.ranks > 1 else torch.empty_like(expert_dx)
        packed.zero_()
        packed.index_add_(0, plan.sort_order, expert_dx)
        dx_return = self.submit_input_gradient_return(plan, (expert_dx, packed))
        del expert_dx, received, packed
        values = (x, intermediate, derivative, du)
        home = (submit_expert_weight_gradients(executor, plan, values, compute=self._mx_weight_grad)
                if self.mx is not None else submit_expert_weight_gradients(executor, plan, values))
        return dx_return, home

    def submit_input_gradient_return(self, plan: Any, payload: tuple) -> Any:
        """Submit the original dX return without waiting for replica gradient completion."""
        executor = self.executor
        expert_dx, packed = payload
        ready, work = None, None
        stream = self.resources.token_return_stream(packed.device) if executor.ranks > 1 else None
        if stream is not None:
            source_count = sum(plan.token_send)
            returned = expert_dx if expert_dx.shape[0] == source_count else packed.new_empty(
                (source_count, packed.shape[-1])
            )
            stream.wait_stream(torch.npu.current_stream(packed.device))
            with torch.npu.stream(stream):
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
            returned = (
                ep_all_to_all(packed, plan.token_recv, plan.token_send, executor.group)
                if executor.ranks > 1
                else packed
            )
        return _TokenGradientReturn(returned, ready, work)

    def combine_input_gradients(
        self, decoded: DenseBackwardActivations, dx_return: _TokenGradientReturn
    ) -> torch.Tensor:
        """Join the original token return and restore source dX."""
        source_rows = decoded.source_rows
        returned, ready = dx_return.returned, dx_return.ready
        if ready is not None:
            torch.npu.current_stream(returned.device).wait_event(ready)
        dx = returned.new_zeros(decoded.input_shape).reshape(-1, returned.shape[-1])
        dx.index_add_(0, source_rows, returned)
        return dx.reshape(decoded.input_shape)

    def build_token_plan(
        self, hidden: torch.Tensor, ids: torch.Tensor, scores: torch.Tensor, *,
        graphs: dict,
    ) -> DenseExecutionPlan:
        """Build the per-choice plan from original routing inputs."""
        if ids.shape != scores.shape or ids.numel() != hidden.numel() // hidden.shape[-1] * self.executor.top_k:
            raise ValueError("MoonEP routing dimensions differ from the token shape")
        routing = getattr(self.executor.owner, "expert_gradient_forward_routing", None)
        return prepare_plan(self.executor, ids.reshape(-1).long(), graphs=graphs, gradient_routing=routing)

    def run_forward(self, runtime, key, hidden, scores, weights):
        """Preserve graph-external router score weighting."""
        _, plan = runtime.executions[key]
        source_rows = plan.dispatch_order // self.executor.top_k
        raw = DenseExpertFunction.apply(hidden, *weights, key, runtime, source_rows)
        runtime.finish_raw(key, raw)
        return combine_selection_outputs(hidden, raw, scores, plan, source_rows)

    def run_backward(self, ctx, grad_output):
        """Run the path-specific expert backward."""
        runtime, key = ctx.runtime, ctx.key
        runtime.admit_backward(key)
        x, preact, intermediate, boundaries, source_rows = ctx.saved_tensors
        decoded = DenseBackwardActivations(x, preact, intermediate, boundaries, source_rows, ctx.input_shape)
        # Stages retire individual saved fields at their final reader. Do not keep
        # unpacked checkpoint tensors alive through a second Function-local alias.
        del x, preact, intermediate, boundaries, source_rows
        executor, plan = runtime.executions[key]
        runtime.prepare_backward_weight_access(executor, key)
        weights = runtime.acquire_expert_weight_views(key, backward=True)
        incoming = self.dispatch_output_gradients(plan, decoded, grad_output)
        dx_return, (home_gate, home_down) = self.compute_expert_gradients(plan, decoded, incoming, weights)
        runtime.release_expert_weight_lease(key)
        dx = self.combine_input_gradients(decoded, dx_return)
        if home_gate is not None and (home_gate.shape, home_down.shape) != ctx.shapes:
            raise RuntimeError("MoonEP home gradients must match the actual autograd parameter inputs")
        runtime.complete_expert_execution(key)
        runtime.prepare_next_weights_after_backward(key, dx.device)
        return dx, home_gate, home_down, None, None, None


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
        operations = runtime.stages[key.layer]
        incoming = operations.dispatch_forward_tokens(plan, hidden, source_rows)
        weights = runtime.acquire_expert_weight_views(key)
        output, saved = operations.compute_forward_experts(plan, incoming, weights)
        ctx.save_for_backward(saved.x, saved.preact, saved.intermediate, saved.boundaries, source_rows)
        ctx.key, ctx.runtime = (key, runtime)
        ctx.shapes, ctx.input_shape = ((home_gate_up.shape, home_down.shape), hidden.shape)
        if not is_replaying():
            runtime.release_expert_weight_lease(key)
        return operations.return_forward_outputs_to_source(plan, output)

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
        return ctx.runtime.stages[ctx.key.layer].run_backward(ctx, grad_output)
