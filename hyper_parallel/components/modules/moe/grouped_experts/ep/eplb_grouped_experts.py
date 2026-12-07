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
"""Expert relocation around the ordinary EP member's unchanged computation stages."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from torch import Tensor, nn

from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import EPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig, match_grouped_experts_inputs,
)
from hyper_parallel.distributed.expert_parallel.eplb_context import EPLBContext, expert_relocation_options
from hyper_parallel.distributed.module_binding import ParallelBinding, ParallelModuleSpec


class EPLBGroupedExperts(EPGroupedExperts):
    """Add context-owned route mapping and observation to the ordinary EP stages."""

    def bind_parallel(self, binding: ParallelBinding) -> None:
        """Borrow the relocation context selected by the common family binder.

        Args:
            binding: Job-owned relocation resources with matching global expert ownership.
        """
        context = binding.ep_context
        if context.__class__ is not EPLBContext or context.num_experts != self.config.num_experts:
            raise ValueError("binding requires an EPLBContext with the same global expert count")
        if self.ep_context is not None and self.ep_context is not context:
            raise ValueError("EP experts already have a different communication owner")
        context.bind_experts(self, binding)
        self.ep_context = context

    def forward(
        self, hidden_states: Tensor, topk_ids: Tensor | None = None, topk_weights: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Map logical routes and observe the ordinary EP output without changing its mathematics.

        Args:
            hidden_states: Source token activations.
            topk_ids: Logical expert IDs.
            topk_weights: Final model routing coefficients.
            **kwargs: Supported source routing aliases.
        """
        context = self.ep_context
        if context is None:
            raise RuntimeError("bind_parallel must run before EPLB forward")
        topk_ids, topk_weights = match_grouped_experts_inputs(topk_ids, topk_weights, kwargs)
        self.validate_and_flatten_inputs(hidden_states, topk_ids, topk_weights)
        physical_ids, observation = context.prepare_routes(topk_ids)
        output = super().forward(hidden_states, physical_ids, topk_weights)
        return context.observe_output(output, observation, training=self.training)

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Extend the ordinary EP protocol with family-owned relocation runtime options."""
        spec = super().parallel_module_spec()
        return replace(spec, options={**spec.options, **expert_relocation_options(self)})


def build_ep_grouped_experts(
    *, config: GroupedExpertsConfig | None = None, module: nn.Module | None = None,
    module_fqn: str = "", context: Mapping[str, Any] | None = None,
    overlap_shared_expert: bool = True, activation_dtype: str = "input", swiglu_limit: float | None = None,
    enable_expert_relocation: bool = False, print_expert_load: bool = False,
) -> EPGroupedExperts:
    """Construct the EP member with optional relocation through the existing family entry.

    Args:
        config: Canonical expert configuration, mutually exclusive with module.
        module: Existing canonical member or packed expert source.
        module_fqn: Source module path used in diagnostics.
        context: Read-only construction facts.
        overlap_shared_expert: Enable the existing shared-expert scheduling.
        activation_dtype: SwiGLU precision when adopting a packed source.
        swiglu_limit: Optional SwiGLU clamp override.
        enable_expert_relocation: Select the member that periodically relocates experts.
        print_expert_load: Select the same member for observation without relocation.

    Returns:
        Ordinary EP or its relocation extension, preserving canonical parameter ownership.
    """
    member_type = EPLBGroupedExperts if enable_expert_relocation or print_expert_load else EPGroupedExperts
    return member_type(config=config, module=module, module_fqn=module_fqn, context=context,
                       overlap_shared_expert=overlap_shared_expert,
                       activation_dtype=activation_dtype, swiglu_limit=swiglu_limit)
