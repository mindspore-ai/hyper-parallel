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
"""Loss module that reads the loss produced by a model."""

__all__ = ["ModelOutputLoss"]

from collections.abc import Mapping
from typing import Any, Dict, Optional, Union

# AutoModels loss components implement the Transformers/PyTorch Trainer API.
import torch

from hyper_parallel.data.constants import IGNORE_INDEX


class ModelOutputLoss(torch.nn.Module):
    """Return the loss field from a Transformers-style model output."""

    def prepare_model_inputs(
        self,
        model_inputs: Mapping[str, Any],
        loss_inputs: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Apply the Trainer's exclusion mask before the model computes CE.

        A mask accompanying ``shift_labels`` is already prediction-aligned.
        Otherwise mask the raw labels before the model's causal shift. Keep
        input tokens and the original batch intact: masked prompt targets
        still provide context to supervised positions.

        Args:
            model_inputs: Forward arguments before loss-specific preparation.
            loss_inputs: Labels and an optional prediction-exclusion mask.

        Returns:
            A new mapping whose target labels match the Trainer's token accounting.
        """
        prepared = dict(model_inputs)
        prepared.pop("loss_mask", None)
        prepared.pop("token_mask", None)
        loss_mask = loss_inputs.get("loss_mask")
        if loss_mask is None:
            return prepared
        target_name = "shift_labels" if loss_inputs.get("shift_labels") is not None else "labels"
        targets = loss_inputs.get(target_name)
        if not isinstance(targets, torch.Tensor):
            raise ValueError("ModelOutputLoss requires labels when loss_mask is supplied")
        if not isinstance(loss_mask, torch.Tensor) or loss_mask.shape != targets.shape:
            raise ValueError("loss_mask must be a Tensor with the same shape as targets")
        mask = loss_mask.to(device=targets.device, dtype=torch.bool)
        prepared[target_name] = targets.masked_fill(~mask, IGNORE_INDEX)
        return prepared

    def forward(  # pylint: disable=unused-argument
        self,
        *,
        model_output: Any,
        labels: Optional[torch.Tensor],
        valid_token_count: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Read the model-computed loss.

        Args:
            model_output: Model output exposing a ``loss`` attribute.
            labels: Unshifted labels used by legacy callers that do not supply
                an aligned token count.
            valid_token_count: Trainer count after target alignment and masking.
                When omitted, preserve the legacy unshifted-label convention.

        Returns:
            The loss tensor or named loss mapping from ``model_output.loss``.
        """
        local_loss = model_output.loss
        if not isinstance(local_loss, torch.Tensor):
            return local_loss

        # Packed inputs may already be shifted: dropping their first target
        # again can erase the only supervised token on a CP shard. Trainer owns
        # target alignment, so use its count whenever it is available.
        if valid_token_count is not None:
            has_valid_labels = valid_token_count > 0
        elif labels is not None:
            has_valid_labels = labels[..., 1:].ne(IGNORE_INDEX).any()
        else:
            return local_loss
        local_loss = torch.where(has_valid_labels, local_loss, torch.zeros_like(local_loss))

        return local_loss
