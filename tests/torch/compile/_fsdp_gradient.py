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


class SavedWeightLoss(torch.autograd.Function):
    """Quadratic root loss whose unit-cotangent derivative aliases its input."""

    @staticmethod
    def forward(ctx: Any, weight: torch.Tensor, view: bool | str) -> torch.Tensor:
        """Save the parameter itself or a forward view of the same storage."""
        if view == "late_slice":
            loss = weight.square().sum() / 2
            ctx.save_for_backward(weight[:])
            return loss
        if view:
            weight = weight.view_as(weight)
        ctx.save_for_backward(weight)
        return weight.square().sum() / 2

    @staticmethod
    def backward(ctx: Any, _unit: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Return the saved value directly, valid only for this sole root loss."""
        return ctx.saved_tensors[0], None


class SavedBindingLoss(torch.autograd.Function):
    """Save the binding for the unit-cotangent backward of a scalar root."""

    @staticmethod
    def forward(ctx: Any, other: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Bind two independent gathered inputs before computing the loss."""
        bound = torch.ops.aten.set.source_Tensor(other, weight)
        ctx.save_for_backward(bound)
        return other.sum() + bound.square().sum() / 2

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the bound storage directly for the weight gradient."""
        bound, = ctx.saved_tensors
        return torch.ones(4, device=dy.device, dtype=dy.dtype), bound
