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
"""Independent expert matrices retaining the source ModuleList and Muon optimizer boundaries."""
from __future__ import annotations

from typing import Any

from torch import nn

from hyper_parallel.components.modules.common.situ_mlp import SiTUMLPModule


class IndependentExpertsModule(nn.ModuleList):
    """Own source-indexed SiTU experts without flattening or concatenating their parameter matrices."""

    def __init__(
        self, *, config: Any = None, module: nn.Module | None = None
    ) -> None:
        """Retain the source's indexing protocol while replacing every expert's complete mathematics."""
        if (config is None) == (module is None):
            raise ValueError("provide exactly one of config or module")
        if module is not None:
            if not isinstance(module, nn.ModuleList) or len(module) == 0:
                raise ValueError("Independent experts require a nonempty source ModuleList")
            experts = [SiTUMLPModule(module=expert) for expert in module]
        else:
            if not isinstance(config.num_experts, int) or config.num_experts < 1:
                raise ValueError("num_experts must be a positive integer")
            experts = [SiTUMLPModule(config=config, state_layout="w1_w3_w2") for _ in range(config.num_experts)]
        super().__init__(experts)
        if module is not None:
            self.training = module.training

    def make_transforms(self) -> list:
        """Source expert indices, projection keys and independent matrix shapes remain unchanged."""
        return []
