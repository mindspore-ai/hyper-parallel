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
"""Shared collective execution contract and backward order."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class _TokenGradientReturn:
    """Keep only the source result, token fence, and original collective work."""

    returned: torch.Tensor
    ready: Any
    work: Any


class CollectiveExecution(ABC):
    """Borrow static expert configuration and its unique parameter resources."""

    def __init__(self, executor: Any, resources: Any, statistics: Any) -> None:
        """Keep the binding and resources shared by this layer."""
        self.executor, self.resources, self.statistics = executor, resources, statistics

    @abstractmethod
    def build_token_plan(self, key, hidden, ids, scores, *, graphs, prepare_home_layout, admit_dedup=None):
        """Prepare the selected token layout from the original router inputs."""

    @abstractmethod
    def run_forward(self, runtime, key, hidden, scores, weights):
        """Apply the selected forward and finish the invocation if no backward remains."""

    @abstractmethod
    def run_backward(self, ctx, grad_output):
        """Decode this path's saved tensors and return its original ABI."""

    def retire_plan(self, plan):
        """Release path-specific metadata once the final reader is submitted."""


def run_collective_backward(
    ctx: Any, operations: Any, decoded: Any, grad_output: torch.Tensor
) -> tuple:
    """Return NF source gradients and retire the lease after expert dW is published."""
    runtime, key = ctx.runtime, ctx.key
    executor, plan = runtime.executions[key]
    runtime.prepare_backward_weight_access(executor, key)
    weights = runtime.acquire_expert_weight_views(key)
    incoming = operations.dispatch_output_gradients(plan, decoded, grad_output)
    dx_return, (home_gate, home_down) = operations.compute_expert_gradients(plan, decoded, incoming, weights)
    runtime.release_expert_weight_lease(key)
    dx, ds = operations.combine_input_and_score_gradients(plan, decoded, dx_return)
    if home_gate is not None and (home_gate.shape, home_down.shape) != ctx.shapes:
        raise RuntimeError("MoonEP home gradients must match the actual autograd parameter inputs")
    runtime.complete_expert_execution(key)
    runtime.prepare_next_weights_after_backward(key, dx.device)
    return dx, ds, home_gate, home_down
