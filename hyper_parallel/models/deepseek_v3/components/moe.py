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

"""Compose DeepseekV3 grouped routing, routed experts and a shared SwiGLU branch."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3Config, DeepseekV3TopkRouter

from hyper_parallel.components.modules import GroupedExperts, MLP
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig


@dataclass(frozen=True)
class MLPConfig:
    """Bias-free SwiGLU settings for dense layers and shared experts."""

    hidden_size: int
    intermediate_size: int
    hidden_act: str
    bias: bool = False
    activation_dtype: str = "input"


class DeepseekV3MoE(nn.Module):
    """Compose the HF grouped router and public routed/shared expert families."""

    def __init__(self, config: DeepseekV3Config, *, context: Mapping[str, Any] | None = None) -> None:
        """Keep the HF correction buffer and select local or EP experts from context."""
        super().__init__()
        self.config = config
        self.gate = DeepseekV3TopkRouter(config)
        self.experts = GroupedExperts(config=GroupedExpertsConfig(
            num_experts=config.n_routed_experts, hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size, routing_weight_mode="output",
            init_method_std=config.initializer_range, num_layers=config.num_hidden_layers,
            top_k=config.num_experts_per_tok,
        ), context=context)
        self.shared_experts = MLP(
            config=MLPConfig(
                config.hidden_size, config.moe_intermediate_size * config.n_shared_experts, config.hidden_act,
            ),
            context=context,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply grouped routing and add the shared expert in the original token order.

        Args:
            hidden_states: Token activations with the model width on the last axis.

        Returns:
            Combined expert outputs with the input shape.
        """
        shape = hidden_states.shape
        _, weights, indices = self.gate(hidden_states)
        routed = self.experts(hidden_states.reshape(-1, shape[-1]), indices, weights)
        return routed.reshape(shape) + self.shared_experts(hidden_states)
