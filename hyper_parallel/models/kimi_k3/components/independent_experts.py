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
"""SiTU experts with source-indexed or expert-axis parameter storage."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers.core_model_loading import MergeModulelist

from hyper_parallel.components.checkpoint.weight_conversion import WeightConverter
from hyper_parallel.components.modules.mlp import SiTUMLPModule
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.distributed.expert_parallel.moonep_context import MoonEPContext


_PROJECTIONS = ("w1", "w2", "w3")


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
            experts = [SiTUMLPModule(config=config) for _ in range(config.num_experts)]
        super().__init__(experts)
        if module is not None:
            self.training = module.training

    def forward(self, hidden: torch.Tensor, counts: list[int]) -> torch.Tensor:
        """Evaluate the source-indexed experts on their assigned token rows."""
        return torch.cat([expert(rows) for expert, rows in zip(self, hidden.split(counts), strict=True)], dim=0)


class PackedExpertsModule(nn.Module):
    """Stack each projection over experts so EP can shard dimension zero."""

    w1: nn.Parameter
    w2: nn.Parameter
    w3: nn.Parameter

    def __init__(self, experts: IndependentExpertsModule, initializer_range: float) -> None:
        """Pack complete source matrices in global expert order."""
        super().__init__()
        self.initializer_range = initializer_range
        self.act_fn = experts[0].act_fn
        for name in _PROJECTIONS:
            weights = [expert.get_parameter(f"{name}.weight") for expert in experts]
            first = weights[0]
            contract = (first.shape, first.device, first.dtype, first.requires_grad)
            if any((w.shape, w.device, w.dtype, w.requires_grad) != contract for w in weights):
                raise ValueError(f"K3 EP requires uniform expert {name} matrices and trainability")
            with torch.no_grad():
                packed = torch.stack(weights)
            self.register_parameter(name, nn.Parameter(packed, requires_grad=first.requires_grad))
        self._hp_reset_after_materialization = self.w1.is_meta
        self.training = experts.training

    def reset_parameters(self) -> None:
        """Initialize the EP matrices in the source's training distribution."""
        for weight in self.parameters(recurse=False):
            nn.init.normal_(weight, std=self.initializer_range)

    def make_transforms(self) -> list[WeightConverter]:
        """Translate numbered HF checkpoint keys to and from expert-axis tensors."""
        return [
            WeightConverter(
                source_patterns=f"experts.*.{name}.weight",
                target_patterns=f"experts.{name}",
                operations=[MergeModulelist(dim=0)],
            )
            for name in _PROJECTIONS
        ]

    def forward(
        self, hidden: torch.Tensor, counts: torch.Tensor,
        context: MoonEPContext | None = None, plan: dict | None = None,
    ) -> torch.Tensor:
        """Evaluate home and temporary replica rows, retaining the source SiTU order."""
        w1, w2, w3 = (w.to_local() if isinstance(w, DTensor) else w
                      for w in (self.w1, self.w2, self.w3))
        if (context is None) != (plan is None):
            raise ValueError("K3 MoonEP requires both its context and the current dispatch plan")
        if context is not None and plan["weight_exchange"]:
            gate_up, w2 = context.expert_weights(torch.cat((w1, w3), dim=1), w2, plan)
            w1, w3 = gate_up.chunk(2, dim=1)
        if hidden.device.type == "npu" and hidden.dtype in (torch.bfloat16, torch.float16) and hidden.shape[0]:
            # The optional kernel imports torch_npu. CPU reference runs use the same compute table.
            from hyper_parallel.components.functional.grouped_matmul import grouped_matmul

            ends = counts.to(device=hidden.device, dtype=torch.int64).cumsum(0)
            gate = grouped_matmul(hidden, w1.transpose(1, 2), group_list=ends)
            up = grouped_matmul(hidden, w3.transpose(1, 2), group_list=ends)
            activated = self.act_fn(torch.cat((gate, up), dim=-1))
            return grouped_matmul(activated, w2.transpose(1, 2), group_list=ends)
        # Include empty groups so an idle rank still participates in replica backward.
        outputs = []
        splits = counts.tolist()
        for rows, gate_weight, down_weight, up_weight in zip(hidden.split(splits), w1, w2, w3, strict=True):
            gate = F.linear(rows, gate_weight)
            up = F.linear(rows, up_weight)
            outputs.append(F.linear(self.act_fn(torch.cat((gate, up), dim=-1)), down_weight))
        return torch.cat(outputs, dim=0)
