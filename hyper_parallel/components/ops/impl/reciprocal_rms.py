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
"""Differentiable reciprocal RMS for weighted reductions."""

from typing import Protocol

import torch

from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec
from .._dependency import require_package, require_symbol


class ReciprocalRMSFn(Protocol):
    """Compute a differentiable FP32 reciprocal RMS over the last dimension."""

    def __call__(self, x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        """Return one inverse scale per row of x."""


RECIPROCAL_RMS = OpSpec[ReciprocalRMSFn](config_key="reciprocal_rms")


def reciprocal_rms(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Compute rsqrt(mean(x**2, dim=-1) + eps) and preserve gradients.

    Args:
        x: Floating states [..., hidden] in FP16, BF16 or FP32.
        eps: Stability term added to the mean square.

    Returns:
        FP32 scales with shape x.shape[:-1].

    Notes:
        The reduction uses FP32. Only the final axis is reduced, preserving stream axes.
    """
    if x.ndim == 0 or x.shape[-1] == 0 or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("reciprocal_rms requires FP16, BF16 or FP32 rows with a nonempty hidden dimension")
    return _select_for_call(RECIPROCAL_RMS, device=x.device)(x.float(), eps)


def _load_native_reciprocal() -> ReciprocalRMSFn:
    def run(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        return (x.square().mean(-1) + eps).rsqrt()

    return run


def _load_npu_reciprocal() -> ReciprocalRMSFn:
    """Load the NPU reciprocal RMS implementation with a custom backward pass."""
    extension = require_package("torch_npu")
    require_symbol(extension, "npu_rms_norm")
    kernel = extension.npu_rms_norm

    class _ReciprocalRMS(torch.autograd.Function):
        """The NPU kernel exposes the scale as a non-differentiable auxiliary output."""

        @staticmethod
        def forward(ctx, x, eps):
            unit = x.new_ones((x.size(-1),))
            scale = kernel(x, unit, epsilon=eps)[1].squeeze(-1)
            ctx.save_for_backward(x, scale)
            return scale

        @staticmethod
        def backward(ctx, grad):
            x, scale = ctx.saved_tensors
            factor = -grad * scale.pow(3) / x.size(-1)
            return x * factor.unsqueeze(-1), None

    def run(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        if x.numel() == 0:
            return x.sum(-1)
        return _ReciprocalRMS.apply(x, eps)

    return run


def register_reciprocal_rms(registry: OpRegistry) -> None:
    """Keep the fused inverse scale independent of existing RMSNorm settings."""
    registry.register_family("reciprocal_rms", specs=(RECIPROCAL_RMS,))
    registry.register_impl(
        RECIPROCAL_RMS, name="native", devices=("cuda", "cpu", "npu"), load=_load_native_reciprocal,
    )
    registry.register_impl(RECIPROCAL_RMS, name="torch_npu", devices=("npu",), load=_load_npu_reciprocal)
