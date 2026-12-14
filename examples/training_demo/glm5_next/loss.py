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
"""Collect GLM loss contributions and scale the KPool auxiliary gradients."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from hyper_parallel.components.losses.aux_loss import bind_aux_loss_scale
from hyper_parallel.components.losses.model_output import ModelOutputLoss
from hyper_parallel.core.utils.communication import differentiable_all_reduce


class Glm5NextLoss(ModelOutputLoss):
    """Combine CP contributions before Trainer applies its per-shard token weights."""

    def __init__(self) -> None:
        """Initialize the loss before parallel groups are bound."""
        super().__init__()
        self.cp_group = None

    def bind_model(self, model: nn.Module, distributed_setup: Any) -> None:
        """Bind the context-parallel process group for loss aggregation.

        Args:
            model: GLM training model.
            distributed_setup: Trainer parallel setup with the built mesh.
        """
        del model
        mesh = distributed_setup.mesh_context
        self.cp_group = mesh.device_mesh["cp"].get_group() if mesh.cp_size > 1 else None

    def forward(
        self, *, model_output: Any, labels: torch.Tensor | None, valid_token_count: torch.Tensor | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Return model losses with KL scaled by the full CP sample's token weight.

        Args:
            model_output: Named loss contributions normalized by each objective's full-row target count.
            labels: Targets supplied by the Trainer.
            valid_token_count: Aligned token count for regular scalar model outputs.

        Returns:
            The scalar or named losses for Trainer aggregation.
        """
        losses = super().forward(model_output=model_output, labels=labels, valid_token_count=valid_token_count)
        if self.cp_group is None or not isinstance(losses, dict):
            return losses
        # Both objectives share one Trainer token weight. The local hook sees
        # its CP sum before KPool's injected gradient can reach the indexer.
        for value in losses.values():
            bind_aux_loss_scale(value)
        local = torch.stack(tuple(losses.values()))
        reduced = differentiable_all_reduce(local, "sum", self.cp_group)
        return dict(zip(losses, reduced.unbind()))
