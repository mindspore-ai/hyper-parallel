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
"""Native ordinary Linear LoRA with canonical adapter parameter names."""

from __future__ import annotations

import torch
from torch import nn

from hyper_parallel.components.peft.config import LoraConfig


class LoraLinear(nn.Module):
    """Keep the original projection and add a trainable low-rank residual.

    Args:
        base_layer: Original Linear whose parameter identities are preserved.
        options: Validated configuration for a single ordinary adapter.
    """

    def __init__(self, base_layer: nn.Linear, options: LoraConfig) -> None:
        """Create A/B on the base projection's device without replacing its weights."""
        super().__init__()
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.adapter_name = options.adapter_name
        self.scaling = options.lora_alpha / options.r
        self.dropout = nn.Dropout(options.lora_dropout)
        factory = {"device": base_layer.weight.device, "dtype": base_layer.weight.dtype}
        # The standard adapter format requires these case-sensitive module names.
        self.add_module("lora_A", nn.ModuleDict({
            options.adapter_name: nn.Linear(self.in_features, options.r, bias=False, **factory),
        }))
        self.add_module("lora_B", nn.ModuleDict({
            options.adapter_name: nn.Linear(options.r, self.out_features, bias=False, **factory),
        }))
        nn.init.zeros_(self.lora_B[options.adapter_name].weight)

    @property
    def weight(self) -> nn.Parameter:
        """Expose the original projection weight without registering an alias."""
        return self.base_layer.weight

    @property
    def bias(self) -> nn.Parameter | None:
        """Expose the original projection bias, which may be None."""
        return self.base_layer.bias

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Evaluate the frozen projection plus alpha/r times the low-rank path."""
        result = self.base_layer(inputs)
        adapter_a = self.lora_A[self.adapter_name]
        adapter_b = self.lora_B[self.adapter_name]
        residual = adapter_b(adapter_a(self.dropout(inputs.to(adapter_a.weight.dtype)))) * self.scaling
        return result + residual.to(result.dtype)
