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
"""Source-compatible Kimi K3 normalization and initialization."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.checkpoint.weight_conversion import WeightConverter
from hyper_parallel.models.replacement import module_replacement


@module_replacement
class KimiRMSNorm(nn.RMSNorm):
    """Preserve K3's rounding before multiplying by the learned scale."""

    def __init__(
        self, hidden_size: int | None = None, eps: float | None = None, *,
        module: nn.Module | None = None, module_fqn: str = "", context: Mapping[str, Any] | None = None,
    ) -> None:
        """Construct a latent scale or adopt the original normalization weight without allocation."""
        del module_fqn, context
        if module is None:
            if hidden_size is None or eps is None:
                raise ValueError("K3 RMSNorm requires hidden_size and eps")
            super().__init__(hidden_size, eps=eps)
            return
        epsilon = getattr(module, "variance_epsilon", getattr(module, "eps", None))
        if epsilon is None:
            raise ValueError("K3 RMSNorm source must expose its epsilon")
        super().__init__(module.weight.numel(), eps=epsilon, device="meta")
        self.weight = module.weight
        self.train(module.training)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize in FP32, then apply the weight to rounded activations."""
        values = hidden_states.float()
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * normalized.to(hidden_states.dtype)

    def make_transforms(self) -> list[WeightConverter]:
        """Declare the reset contract while retaining the source checkpoint key."""
        return []
