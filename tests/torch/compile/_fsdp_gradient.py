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
"""Joint-graph regression fixture for writes through gradient views."""

from typing import Any

import torch


class ViewGradient(torch.autograd.Function):
    """Return a gradient allocation and the view used to fill it."""

    @staticmethod
    def forward(ctx: Any, weight: torch.Tensor, other: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Use both parameters with identical derivatives."""
        ctx.save_for_backward(x)
        return ((weight + other) * x).sum()

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None]:
        """Expose the write as a separate live FX node."""
        x, = ctx.saved_tensors
        grad = torch.zeros_like(x)
        view = grad[:].copy_(dy * x)
        return grad, view, None
