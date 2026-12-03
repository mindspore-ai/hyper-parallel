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
"""Dedup collective execution and expert autograd."""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable

from ..checkpoint_replay import is_replaying
from ..collective import CollectiveExecution, _TokenGradientReturn, run_collective_backward
from ..collective_exchange import ep_all_to_all
from .dedup_transport import TokenDedup, select_dedup_vector_rows
from ..routing.plan import ExecutionPlan, compile_plan_from_host_tables
from ..expert_math import (
    compute_expert_activation_gradients,
    compute_grouped_expert_outputs,
    expert_forward_values,
)
from ..expert_parameters import submit_expert_weight_gradients


@dataclass
class DedupBackwardActivations:
    """Dedup saved tensors; values/probabilities retire after reverse weighting."""

    x: torch.Tensor
    preact: torch.Tensor | None
    intermediate: torch.Tensor
    boundaries: torch.Tensor
    values: torch.Tensor | None
    probabilities: torch.Tensor | None
    input_shape: torch.Size
    score_shape: torch.Size
    score_dtype: torch.dtype
    transport_dtype: torch.dtype
    weighted: bool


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


@dataclass(frozen=True, kw_only=True)
class DedupExecutionPlan(ExecutionPlan):
    """Keep dedup metadata local to the selected transport."""

    token_transport: TokenDedup


class DedupCollectiveExecution(CollectiveExecution):
    """Full score-aware dedup retains BC before canonical full-K dW."""

    def dispatch_forward_tokens(
        self, plan: Any, hidden: torch.Tensor, scores: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Submit the original forward token exchange and retain its required readers."""
        executor = self.executor
        dedup = plan.token_transport
        x, probabilities = dedup.dispatch_with_scores(
            hidden.reshape(-1, hidden.shape[-1]), scores.reshape(-1, executor.top_k)
        )
        return x, probabilities

    def compute_forward_experts(self, plan: Any, incoming: tuple, weights: tuple) -> Any:
        """Evaluate the original expert GEMMs and activation after weight readiness."""
        executor = self.executor
        x, probabilities = incoming
        gate_up, down = weights
        values, saved = expert_forward_values(
            x, gate_up, down, plan.boundaries, executor.limit, compute_grouped_expert_outputs, executor.activation
        )
        return values, saved, probabilities

    def return_forward_outputs_to_source(
        self, plan: Any, values: torch.Tensor, probabilities: torch.Tensor, tokens: int, source_scores: torch.Tensor
    ) -> torch.Tensor:
        """Submit expert outputs back to their original source ranks."""
        return plan.token_transport.return_weighted(values, probabilities, tokens, source_scores)

    def dispatch_output_gradients(
        self, plan: Any, decoded: DedupBackwardActivations, grad_output: torch.Tensor
    ) -> _DedupDerivative:
        """Submit dY transport with the original score-weighting boundary."""
        executor = self.executor
        dedup = plan.token_transport
        values, probabilities = decoded.values, decoded.probabilities
        decoded.values = decoded.probabilities = None
        with torch.profiler.record_function('moonep::dedup::return_backward'):
            payload = select_dedup_vector_rows(grad_output, dedup.backward_tokens)
            received = ep_all_to_all(payload, list(dedup.backward_send), list(dedup.backward_recv), executor.group)
            if decoded.weighted:
                derivative, score_gradient = dedup.backward_weighted_outputs(values, received, probabilities)
            else:
                expanded = select_dedup_vector_rows(received, dedup.backward_lookup)
                derivative = expanded * probabilities[:, None]
                score_gradient = (expanded * values).sum(-1)
                del expanded
        del values, probabilities, payload, received
        return _DedupDerivative(derivative, score_gradient)

    def compute_expert_gradients(
        self,
        plan: Any,
        decoded: DedupBackwardActivations,
        incoming: _DedupDerivative,
        weights: tuple,
    ) -> tuple[_TokenGradientReturn, tuple]:
        """Submit the token and score gradient return before publishing expert dW."""
        executor = self.executor
        dedup = plan.token_transport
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
        dx_return = self.submit_input_gradient_return(plan, packed)
        del packed, expert_dx, score_gradient
        with torch.profiler.record_function("moonep::weight_gradients"):
            home = submit_expert_weight_gradients(
                executor, self.resources, self.statistics, plan, (x, intermediate, derivative, du)
            )
        return dx_return, home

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
        self, plan: Any, decoded: DedupBackwardActivations, dx_return: _TokenGradientReturn
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Join the original token return and restore source dX and router gradients."""
        dedup = plan.token_transport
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
    def build_token_plan(self, key, hidden, ids, scores, *, graphs, prepare_home_layout, admit_dedup):
        """Lower one admitted dedup route to collective packets."""
        logical = admit_dedup(prefetch_home_layout=lambda: self.resources.prepare_home_layout(self.executor, key))
        placement = logical.placement
        base = compile_plan_from_host_tables(
            placement.counts, placement.allocation, ids.device, self.executor.rank,
            replica_capacity=self.executor.replica_capacity, planner_fallback=placement.fallback,
        )
        self.statistics["dedup_route_samples"] += 1
        return DedupExecutionPlan(
            **{field.name: getattr(base, field.name) for field in fields(base)},
            token_transport=logical.collective(hidden, scores, self.executor.group),
        )

    def run_forward(self, runtime, key, hidden, scores, weights):
        """Run score-aware forward using the invocation's shared plan."""
        _, plan = runtime.executions[key]
        raw = DedupExpertFunction.apply(hidden, scores, *weights, key, runtime)
        runtime.finish_raw(key, raw)
        self.statistics["dedup_saved_rows"] += plan.token_transport.saved_rows
        return raw.to(hidden.dtype).reshape_as(hidden)

    def run_backward(self, ctx, grad_output):
        """Run the path-specific expert backward."""
        runtime, key = ctx.runtime, ctx.key
        operations = self
        runtime.policy.begin_backward_execution(runtime, key)
        x, preact, intermediate, boundaries, values, probabilities = ctx.saved_tensors
        ctx.maybe_clear_saved_tensors()
        decoded = DedupBackwardActivations(
            x,
            preact,
            intermediate,
            boundaries,
            values,
            probabilities,
            ctx.input_shape,
            ctx.score_shape,
            ctx.score_dtype,
            ctx.transport_dtype,
            ctx.weighted,
        )
        del x, preact, intermediate, boundaries, values, probabilities
        dx, ds, home_gate, home_down = run_collective_backward(ctx, operations, decoded, grad_output)
        return dx, ds, home_gate, home_down, None, None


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
        operations = runtime.stages[key.layer]
        incoming = operations.dispatch_forward_tokens(plan, hidden, scores)
        weights = runtime.acquire_expert_weight_views(key)
        values, saved, probabilities = operations.compute_forward_experts(plan, incoming, weights)
        ctx.save_for_backward(
            saved.x, saved.preact, saved.intermediate, saved.boundaries, values, probabilities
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
        return operations.return_forward_outputs_to_source(
            plan, values, probabilities, hidden.numel() // hidden.shape[-1], scores
        )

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
