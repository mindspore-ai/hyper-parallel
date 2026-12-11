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
"""Model-owned loss extraction for the configurable DiT Trainer objective."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


class WallWMLoss(nn.Module):
    """Use only the native total loss; detached action/video values are diagnostics."""

    def forward(self, model_output: Any, labels: Any = None) -> torch.Tensor:
        """Extract the scalar objective without summing its diagnostics twice."""
        del labels
        loss = (model_output.get("total_loss") if isinstance(model_output, Mapping)
                else getattr(model_output, "total_loss", None))
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise ValueError("WALL-WM total_loss must be a scalar tensor")
        return loss
