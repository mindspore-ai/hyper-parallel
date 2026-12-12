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
"""Finalize accumulated shard gradients with optional replica communication."""

from collections.abc import Mapping
from typing import Optional

from torch import Tensor, fx
from torch.ops import _c10d_functional


class ReplicaGradients:
    """Accumulate communication-dtype shards and run the replica FX graph once."""

    def __init__(self, reductions: Mapping[int, tuple[Optional[str], str]]) -> None:
        """Build the replica communication graph from gradient indices and group operations."""
        self._indices = tuple(reductions)
        self._partials: dict[int, Tensor] = {}
        graph = fx.Graph()
        inputs = [graph.placeholder(f"grad_{index}") for index in self._indices]
        reduced = []
        for index, gradient in zip(self._indices, inputs):
            group, operation = reductions[index]
            if group is not None:
                gradient = graph.call_method("contiguous", (gradient,))
                gradient = graph.call_function(_c10d_functional.all_reduce, (gradient, operation, group))
            reduced.append((gradient, group is not None))
        graph.output(tuple(
            graph.call_function(_c10d_functional.wait_tensor, (grad,)) if needs_wait else grad
            for grad, needs_wait in reduced
        ))
        self._graph = fx.GraphModule({}, graph)

    def accumulate(self, grads: list[Tensor], synchronize: bool) -> list[Tensor | None]:
        """Return gradients ready for the optimizer, deferring pending replica shards."""
        output = list(grads)
        if not synchronize:
            for index in self._indices:
                grad = grads[index]
                if index in self._partials:
                    self._partials[index].add_(grad)
                else:
                    self._partials[index] = grad.clone()
                output[index] = None
            return output

        inputs = []
        for index in self._indices:
            partial = self._partials.get(index)
            inputs.append(grads[index] if partial is None else partial.add_(grads[index]))
        reduced = self._graph(*inputs)
        for index, grad in zip(self._indices, reduced):
            output[index] = grad
        self.reset()
        return output

    def reset(self) -> None:
        """Discard any partial gradients at an optimizer-step boundary."""
        self._partials.clear()
