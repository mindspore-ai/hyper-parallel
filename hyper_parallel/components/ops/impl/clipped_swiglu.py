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
"""Packed FP32-clipped SwiGLU with an optional fused Ascend forward."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from typing import Any, Protocol

import torch
from torch.nn import functional as F

from .._dependency import require_package, require_symbol
from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec


class ClippedSwiGLUFn(Protocol):
    """Apply FP32 clipped SwiGLU to packed Gate/Up and return the input dtype."""

    def __call__(self, x: torch.Tensor, limit: float) -> torch.Tensor:
        """Apply a positive clip limit before the SiLU and multiply."""


CLIPPED_SWIGLU = OpSpec[ClippedSwiGLUFn](config_key="clipped_swiglu")


def clipped_swiglu(x: torch.Tensor, limit: float) -> torch.Tensor:
    """Apply FP32-clipped SiLU(gate) times clipped up, returning the packed input dtype.

    Args:
        x: Input whose last dimension packs equally sized Gate and Up projections.
        limit: Positive, finite bound used before SiLU and on both sides of Up.
    """
    if x.ndim == 0 or x.shape[-1] == 0 or x.shape[-1] % 2:
        raise ValueError("Clipped SwiGLU requires a positive, even packed Gate/Up dimension")
    if limit <= 0 or not isfinite(limit):
        raise ValueError("Clipped SwiGLU requires a positive finite limit")
    operation = _select_for_call(CLIPPED_SWIGLU, device=x.device)
    return operation(x, limit)


def _native(x: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = x.float().chunk(2, dim=-1)
    return (F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)).to(x.dtype)


class _ClippedSwiGLU(torch.autograd.Function):
    """Supply the input gradient missing from the fused forward API."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, limit: float, kernel: Callable[..., torch.Tensor]) -> torch.Tensor:
        """Apply the fused forward on non-interleaved Gate/Up."""
        ctx.save_for_backward(x)
        ctx.limit = limit
        return kernel(x, alpha=1.0, limit=limit, bias=0.0, interleaved=False)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        """Differentiate the original FP32 activation and clamp boundaries."""
        (x,) = ctx.saved_tensors
        limit = ctx.limit
        gate, up = x.float().chunk(2, dim=-1)
        clipped_gate = gate.clamp(max=limit)
        clipped_up = up.clamp(-limit, limit)
        grad_output = grad_output.float()
        grad_gate = torch.ops.aten.silu_backward(grad_output * clipped_up, clipped_gate)
        grad_gate = torch.where(gate <= limit, grad_gate, 0.0)
        grad_up = grad_output * F.silu(clipped_gate)
        grad_up = torch.where((up >= -limit) & (up <= limit), grad_up, 0.0)
        return torch.cat((grad_gate, grad_up), dim=-1).to(x.dtype), None, None


def _load_npu() -> ClippedSwiGLUFn:
    extension = require_package("torch_npu")
    require_symbol(extension, "npu_clipped_swiglu")

    def run(x: torch.Tensor, limit: float) -> torch.Tensor:
        """Use the NPU forward with the explicit gradient."""
        if x.dtype != torch.bfloat16 or not x.is_contiguous() or not x.numel():
            raise ValueError("Clipped SwiGLU NPU backend requires packed contiguous, nonempty BF16 activations")
        return _ClippedSwiGLU.apply(x, limit, extension.npu_clipped_swiglu)

    return run


def register_clipped_swiglu(registry: OpRegistry) -> None:
    """Register both the reference and qualified Ascend implementations."""
    registry.register_family("clipped_swiglu", specs=(CLIPPED_SWIGLU,))
    registry.register_impl(CLIPPED_SWIGLU, name="native", devices=("cpu", "cuda", "npu"), load=lambda: _native)
    registry.register_impl(
        CLIPPED_SWIGLU, name="torch_npu", devices=("npu",), load=_load_npu,
    )
