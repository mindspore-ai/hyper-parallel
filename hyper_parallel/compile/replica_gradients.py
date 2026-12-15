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

from collections import defaultdict
from collections.abc import Mapping
from typing import NamedTuple, Optional

import torch
from torch import Tensor, fx
from torch.ops import _c10d_functional

from hyper_parallel.core.fully_shard.param_group import AllReduceParamGroup


class ReplicaLayout(NamedTuple):
    """Eager unit ownership and physical shard layout after partitioning."""

    unit: int
    position: int
    dtype: torch.dtype
    shape: torch.Size


def _pack_bucket(graph, inputs, members, layouts, comm_fusion):
    """Match eager's packed RS output or the aligned non-fused AllReduceParamGroup."""
    first = members[0]
    padding = 0
    if first in layouts:
        members.sort(key=lambda index: layouts[index].position)
        if not comm_fusion:
            alignment = AllReduceParamGroup.ALIGNMENT_BYTES // layouts[first].dtype.itemsize
            padding = -sum(layouts[index].shape.numel() for index in members) % alignment
    if len(members) == 1 and not padding:
        return graph.call_method("contiguous", (inputs[first],)), False
    parts = [graph.call_method("reshape", (inputs[index], (-1,))) for index in members]
    if padding:
        parts.append(graph.call_method("new_zeros", (parts[0], (padding,))))
    return graph.call_function(torch.cat, (parts,)), True


class ReplicaGradients:
    """Accumulate communication-dtype shards and run the replica FX graph once."""

    def __init__(
        self,
        reductions: Mapping[int, tuple[Optional[str], str]],
        layouts: Optional[Mapping[int, ReplicaLayout]] = None,
        *,
        comm_fusion: bool = False,
    ) -> None:
        """Build replica collectives in eager unit order without changing gradient output order."""
        self._indices = tuple(reductions)
        self._partials: dict[int, Tensor] = {}
        layouts = layouts or {}
        graph = fx.Graph()
        inputs = {index: graph.placeholder(f"grad_{index}") for index in self._indices}
        outputs = inputs.copy()
        buckets = defaultdict(list)
        for index, (group, operation) in reductions.items():
            if group is None:
                continue
            # Bucket lengths affect the collective's floating-point summation order.
            layout = layouts.get(index)
            key = (layout.unit, layout.dtype) if layout else (None, index)
            buckets[group, operation, key].append(index)

        pending = []
        for (group, operation, _), members in buckets.items():
            packed, needs_split = _pack_bucket(graph, inputs, members, layouts, comm_fusion)
            reduced = graph.call_function(_c10d_functional.all_reduce, (packed, operation, group))
            pending.append((members, reduced, needs_split))
        for members, reduced, needs_split in pending:
            result = graph.call_function(_c10d_functional.wait_tensor, (reduced,))
            if not needs_split:
                outputs[members[0]] = result
                continue
            offset = 0
            for index in members:
                shape = layouts[index].shape
                part = graph.call_method("narrow", (result, 0, offset, shape.numel()))
                outputs[index] = graph.call_method("view", (part, tuple(shape)))
                offset += shape.numel()
        graph.output(tuple(outputs.values()))
        self._graph = fx.GraphModule({}, graph)

    def accumulate(self, grads: list[Tensor | None], synchronize: bool) -> None:
        """Consume joint-graph outputs in place, leaving only optimizer-ready gradients."""
        for index in self._indices:
            partial = self._partials.get(index)
            if partial is not None:
                # Release the last microbatch's shard before allocating packed communication buffers.
                grads[index] = partial.add_(grads[index])
            if not synchronize:
                if partial is None:
                    self._partials[index] = grads[index].clone()
                grads[index] = None

        if synchronize:
            reduced = self._graph(*(grads[index] for index in self._indices))
            for index, grad in zip(self._indices, reduced):
                grads[index] = grad
            self.reset()

    def reset(self) -> None:
        """Discard any partial gradients at an optimizer-step boundary."""
        self._partials.clear()
