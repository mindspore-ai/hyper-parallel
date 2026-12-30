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
"""EP member delegating only dispatch/combine to the shared context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from examples.torch.module_family.grouped_experts.grouped_experts import ExpertInputs, GroupedExpertsModule
from hyper_parallel.components.ops import moe_token_permute
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed.module_binding import ParallelModuleSpec


def _validate_layout(*, module: Any, sharding: Any, context: Any) -> None:
    if context.axis_sizes["tp"] != 1 or set(sharding.params) != {"gate_up", "down"}:
        raise ValueError("example EP experts require TP=1 and complete expert ownership")
    if any(named != {"ep": Shard(0)} for named in sharding.params.values()):
        raise ValueError("example EP experts require contiguous expert Shard(0)")
    if module.config.num_experts % context.axis_sizes["ep"]:
        raise ValueError("EP size must divide the global expert count")


@dataclass(frozen=True)
class _ExpertSlots(ExpertInputs):
    """Owner-local weighted routes and the inverse maps for this dispatch."""
    slot_positions: torch.Tensor
    send_splits: list[int]
    recv_splits: list[int]
    recv_inverse: torch.Tensor


class EPGroupedExperts(GroupedExpertsModule):
    """Reuse local SwiGLU math over EPContext's expert-major slots."""

    def bind_parallel(self, binding: Any) -> None:
        """Borrow the existing EP context.

        Args:
            binding: Public parallel resource bundle.
        """
        self.ep_context = binding.ep_context

    def dispatch(self, inputs: ExpertInputs) -> _ExpertSlots:
        """Group source slots by global expert, then recover owner-local expert IDs.

        Args:
            inputs: Tokens with their top-k expert IDs and final routing weights.
        """
        ids = inputs.expert_indices
        weights = inputs.routing_weights
        if (inputs.hidden_states.ndim != 2 or ids.ndim != 2 or ids.shape[1] == 0
                or ids.shape != weights.shape or ids.shape[0] != inputs.hidden_states.shape[0]):
            raise ValueError("Expert routes require tokens [T,H] and matching IDs and weights [T,K] with K > 0")
        hidden, order, positions = moe_token_permute(inputs.hidden_states.contiguous(), ids.contiguous())
        received, counts, local_weights, send, recv, inverse = self.ep_context.dispatch(
            hidden, ids.flatten().index_select(0, order), weights.flatten().index_select(0, order),
        )
        local_ids = torch.repeat_interleave(counts, output_size=received.shape[0])
        return _ExpertSlots(received, local_ids, local_weights, positions.view_as(ids), send, recv, inverse)

    def combine(self, values: torch.Tensor, batch: _ExpertSlots) -> torch.Tensor:
        """Return weighted slots to their source tokens and sum over top-k routes.

        Args:
            values: Expert outputs already weighted by the inherited group_experts.
            batch: Inverse maps and transport metadata for this invocation.
        """
        slots = self.ep_context.combine(values, batch.send_splits, batch.recv_splits, batch.recv_inverse)
        return slots[batch.slot_positions].sum(dim=1)

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Declare the class stages and global expert ownership contract."""
        return ParallelModuleSpec("example.swiglu_experts.ep", "ep",
                                  {"dispatch": ("inputs",), "combine": ("values", "batch")},
                                  validate=_validate_layout, options={"num_experts": self.config.num_experts})
