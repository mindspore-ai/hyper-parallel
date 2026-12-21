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
"""EP stage declarations and delegation; the default member owns all expert mathematics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn

from hyper_parallel.components.modules.module_family import FamilyShardingContext
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig,
    GroupedExpertsModule,
    match_grouped_experts_inputs,
)
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed.expert_parallel.ep_context import EPContext
from hyper_parallel.distributed.module_binding import ParallelBinding, ParallelModuleSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.trainer.runtime.monitor.interface import report_statistics


def validate_ep_layout(
    *, module: GroupedExpertsModule, sharding: ModuleShardingSpec, context: FamilyShardingContext,
) -> None:
    """Validate the final canonical expert boundary, rather than a model's source layout.

    Source adapters must convert names, shapes and mathematics before this point.
    Dense TP is allowed; each EP owner keeps complete experts (ETP=1).
    """
    if set(sharding.params) != {"gate_up_proj", "down_proj"}:
        raise ValueError("EP experts require complete canonical expert ownership")
    if any(axes != {"ep": Shard(0)} for axes in sharding.params.values()):
        raise ValueError("TP-extend-EP requires only contiguous expert Shard(0), without expert TP sharding")
    config = module.config
    expected = {"gate_up_proj": (config.num_experts, 2 * config.intermediate_size, config.hidden_size),
                "down_proj": (config.num_experts, config.hidden_size, config.intermediate_size)}
    if any(tuple(module.get_parameter(name).shape) != shape for name, shape in expected.items()):
        raise ValueError("TP-extend-EP requires complete canonical expert matrices")
    if module.config.num_experts % context.axis_sizes["ep"]:
        raise ValueError("EP size must divide the global expert count")


class EPGroupedExperts(GroupedExpertsModule):
    """Reuse the default algorithm and override only transport/binding stages."""

    def __init__(
        self, *, config: GroupedExpertsConfig | None = None, module: nn.Module | None = None,
        module_fqn: str = "", context: Mapping[str, Any] | None = None,
        overlap_shared_expert: bool = True,
        dispatch_chunks: int = 1,
        activation_dtype: str = "input", swiglu_limit: float | None = None,
    ) -> None:
        """Construct canonical parameters without acquiring communication resources.

        Args:
            config: Canonical global algorithm configuration, exclusive with module.
            module: Canonical member or packed expert source, exclusive with config.
            module_fqn: Source module path used in diagnostics.
            context: Job facts and source/ancestor configuration.
            overlap_shared_expert: Enable context-owned shared FC1/FC2 scheduling.
            dispatch_chunks: Number of contiguous token ranges per rank. One uses regular dispatch.
            activation_dtype: SwiGLU precision when adopting a packed source without a canonical config.
            swiglu_limit: Clamp override when adopting a packed source without a canonical config.
        """
        super().__init__(config=config, module=module, module_fqn=module_fqn, context=context,
                         activation_dtype=activation_dtype, swiglu_limit=swiglu_limit)
        self.ep_context: EPContext | None = None
        self.overlap_shared_expert = overlap_shared_expert
        if isinstance(dispatch_chunks, bool) or not isinstance(dispatch_chunks, int) or dispatch_chunks < 1:
            raise ValueError("dispatch_chunks must be a positive integer")
        self.dispatch_chunks = dispatch_chunks

    def forward(
        self, hidden_states: Tensor, topk_ids: Tensor | None = None, topk_weights: Tensor | None = None,
        **kwargs: Tensor,
    ) -> Tensor:
        """Pipeline variable-size EP exchanges inside one FSDP expert call.

        Args:
            hidden_states: Input token activations with the hidden dimension last.
            topk_ids: Router-selected global expert indices.
            topk_weights: Differentiable per-slot probabilities.
            **kwargs: The same source aliases accepted by the unchunked member.

        Returns:
            The routed activations in the original token order.
        """
        if self.dispatch_chunks == 1:
            return super().forward(hidden_states, topk_ids, topk_weights, **kwargs)
        if self.ep_context is None:
            raise RuntimeError("bind_parallel must run before chunked EP dispatch")
        ids, scores = match_grouped_experts_inputs(topk_ids, topk_weights, kwargs)
        hidden = self.validate_and_flatten_inputs(hidden_states, ids, scores)
        report_statistics("expert_routes", self, indices=ids, attempted=ids.numel())
        # tensor_split preserves the collective count even on ranks with fewer tokens.
        routes = ids.tensor_split(self.dispatch_chunks)
        weights = scores.tensor_split(self.dispatch_chunks)
        tokens = hidden.tensor_split(self.dispatch_chunks)
        sizes = self.ep_context.chunk_splits(routes, self.config.routing_weight_mode == "before_fc2")
        outputs = []
        pending = None
        returning = None
        for index in range(self.dispatch_chunks + 1):
            upcoming = None
            if index < self.dispatch_chunks:
                values, expert_ids, _, probs, inverse = self.permute(tokens[index], routes[index], weights[index])
                payload = self.ep_context.begin_dispatch(values, expert_ids, probs, *sizes[index], defer_wait=True)
                upcoming = (payload, inverse)
            if pending is not None:
                payload, inverse = pending
                received, counts, probs, send, recv, order = self.ep_context.finish_dispatch(payload, *sizes[index - 1])
                values = self.compute_experts(received, counts, self.gate_up_proj, self.down_proj, probs)
                result = self.ep_context.combine(values, send, recv, order, defer_wait=True)
                if returning is not None:
                    outputs.append(self.unpermute(*returning))
                returning = (result, inverse, weights[index - 1], tuple(tokens[index - 1].shape))
            pending = upcoming
        outputs.append(self.unpermute(*returning))
        return torch.cat(outputs, dim=0).view_as(hidden_states)

    def bind_parallel(self, binding: ParallelBinding) -> None:
        """Borrow the common binder's EP context, rejecting missing or conflicting resources.

        Args:
            binding: Job-owned EP resources with matching global expert ownership.
        """
        # MoonEP subclasses EPContext but its dispatch consumes a different plan protocol.
        if binding.ep_context.__class__ is not EPContext or binding.ep_context.num_experts != self.config.num_experts:
            raise ValueError("binding requires an EP context with the same global expert count")
        if self.ep_context is not None and self.ep_context is not binding.ep_context:
            raise ValueError("EP experts already have a different communication owner")
        self.ep_context = binding.ep_context

    def dispatch(
        self, hidden_states: Tensor, expert_ids: Tensor, tokens_per_expert: Tensor,
        routing_weights: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None, list[int], list[int], Tensor]:
        """Send locally prepared slots through the borrowed EP context.

        Args:
            hidden_states: Source expert-major activations [S,H].
            expert_ids: Global expert IDs [S], sorted in ascending order.
            tokens_per_expert: Source counts [E]; EP recomputes counts from the transported IDs.
            routing_weights: Optional differentiable before_fc2 probabilities [S].

        Returns:
            Owner-local hidden/counts/weights, this call's split lists and received-row inverse mapping.
        """
        del tokens_per_expert
        if self.ep_context is None:
            raise RuntimeError("bind_parallel must run before EP dispatch")
        return self.ep_context.dispatch(hidden_states, expert_ids, routing_weights)

    def combine(
        self, values: Tensor, send_splits: list[int] | None, recv_splits: list[int] | None, recv_inverse: Tensor | None,
    ) -> Tensor:
        """Return slots using this call's explicit inverse-transport arguments.

        Args:
            values: Owner-local expert outputs in expert-major order.
            send_splits: Per-peer source send sizes from dispatch.
            recv_splits: Per-peer source receive sizes from dispatch.
            recv_inverse: Mapping from peer-major rows to local expert-major rows [R].

        Returns:
            Source expert-major outputs [S,H], before token unpermutation.
        """
        if self.ep_context is None or send_splits is None or recv_splits is None or recv_inverse is None:
            raise RuntimeError("EP combine requires a bound context and this call's transport arguments")
        return self.ep_context.combine(values, send_splits, recv_splits, recv_inverse)

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Describe transport signatures and ownership without allocating runtime resources.

        Returns:
            An EP protocol declaration. The binder validates the class methods and
            layout, constructs a context on the job's EP mesh, then calls bind_parallel.
        """
        return ParallelModuleSpec(
            protocol="grouped_experts.slots.ep",
            binding_kind="ep",
            stages={
                "dispatch": ("hidden_states", "expert_ids", "tokens_per_expert", "routing_weights"),
                "combine": ("values", "send_splits", "recv_splits", "recv_inverse"),
            },
            validate=validate_ep_layout,
            options={"num_experts": self.config.num_experts, "overlap_shared_expert": self.overlap_shared_expert},
        )
