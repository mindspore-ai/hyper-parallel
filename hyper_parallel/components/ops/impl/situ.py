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
"""SiTU with separate or gate-first packed projections."""

from collections.abc import Callable
from math import isfinite
from typing import Any, Protocol

import torch
from torch.autograd.function import once_differentiable

from .._dependency import require_package, require_symbol
from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec


class SiTUFn(Protocol):
    """Apply SiTU to two same-shaped projections."""

    def __call__(self, gate: torch.Tensor, up: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
        """Return the activated product in the projection dtype."""


class PackedSiTUFn(Protocol):
    """Apply SiTU to a gate-first packed projection."""

    def __call__(self, packed: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
        """Return the activated product with the last dimension halved."""


SITU = OpSpec[SiTUFn](config_key="situ")
SITU_PACKED = OpSpec[PackedSiTUFn](config_key="situ", variant="packed")


def _up_scale(beta: float, linear_beta: float | None) -> float:
    if not isfinite(beta) or beta <= 0:
        raise ValueError("SiTU beta must be finite and positive")
    if linear_beta is None:
        return 0.0
    if not isfinite(linear_beta):
        raise ValueError("SiTU linear_beta must be finite")
    return max(linear_beta, 0.0)


def situ(
    gate: torch.Tensor, up: torch.Tensor, beta: float = 1.0, linear_beta: float | None = None,
) -> torch.Tensor:
    """Multiply a tanh-saturated SiLU gate by the optionally saturated up projection.

    Args:
        gate: Floating gate projection with at least one dimension.
        up: Projection with the same shape, dtype and device as gate.
        beta: Positive saturation scale for the gate.
        linear_beta: Up saturation scale. None or nonpositive values disable saturation.

    Returns:
        Activated values with the shape and dtype of gate.

    Notes:
        The gate factor is beta * tanh(gate / beta) * sigmoid(gate).
        Both projections are differentiable. AscendC supports first-order gradients.
    """
    if gate.ndim < 1 or gate.shape != up.shape or gate.dtype != up.dtype or gate.device != up.device:
        raise ValueError("SiTU gate and up must have identical non-scalar shapes, dtype and device")
    if not gate.is_floating_point():
        raise ValueError("SiTU requires floating-point projections")
    scale = _up_scale(beta, linear_beta)
    operation = _select_for_call(SITU, device=gate.device)
    return operation(gate, up, beta, scale)


def situ_packed(
    packed: torch.Tensor, beta: float = 1.0, linear_beta: float | None = None,
) -> torch.Tensor:
    """Apply SiTU without repacking an existing gate-first projection.

    Args:
        packed: Floating tensor of shape [..., 2H] with gate channels followed by up channels.
        beta: Positive saturation scale for the gate.
        linear_beta: Up saturation scale. None or nonpositive values disable saturation.

    Returns:
        Activated values of shape [..., H] in the input dtype.

    Notes:
        Shares the situ family setting with the separate-input variant.
        Noncontiguous and empty projections retain their gradient connections.
    """
    if packed.ndim < 1 or packed.shape[-1] % 2 or not packed.is_floating_point():
        raise ValueError("Packed SiTU requires a floating tensor with an even final dimension")
    scale = _up_scale(beta, linear_beta)
    operation = _select_for_call(SITU_PACKED, device=packed.device)
    return operation(packed, beta, scale)


def _native(gate: torch.Tensor, up: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
    gate_float, up_float = gate.float(), up.float()
    activated_gate = beta * torch.tanh(gate_float / beta) * torch.sigmoid(gate_float)
    if linear_beta > 0:
        up_float = linear_beta * torch.tanh(up_float / linear_beta)
    return (activated_gate * up_float).to(gate.dtype)


def _native_packed(packed: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
    gate, up = packed.chunk(2, dim=-1)
    return _native(gate, up, beta, linear_beta)


class _SituAutograd(torch.autograd.Function):
    """Connect ops-nn's separate SituGlu and SituGluGrad entry points."""

    @staticmethod
    def forward(ctx: Any, packed: torch.Tensor, beta: float, linear_beta: float,
                situ_glu: Callable, situ_glu_grad: Callable) -> torch.Tensor:
        """Run dense gate-first rows and retain the native backward inputs.

        Args:
            ctx: Autograd context holding inputs for backward.
            packed: Input tensor with gate channels followed by up channels.
            beta: Gate saturation scale.
            linear_beta: Up saturation scale. Nonpositive values disable saturation.
            situ_glu: Loaded forward operator.
            situ_glu_grad: Loaded backward operator.

        Returns:
            Activated tensor with half the input's last dimension.
        """
        rows = packed.reshape(-1, packed.shape[-1]).contiguous()
        ctx.save_for_backward(rows)
        ctx.input_shape = packed.shape
        ctx.beta = beta
        ctx.linear_beta = linear_beta
        ctx.situ_glu_grad = situ_glu_grad
        output = situ_glu(rows, dim=-1, beta=beta, linear_beta=linear_beta, activate_left=True)
        return output.reshape(*packed.shape[:-1], packed.shape[-1] // 2)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None]:
        """Restore the packed gradient with the same saturation parameters.

        Args:
            ctx: Autograd context populated by forward.
            grad_output: Gradient with respect to the activated output.

        Returns:
            Packed input gradient and no gradients for the scalar attributes.
        """
        (rows,) = ctx.saved_tensors
        grad_rows = grad_output.reshape(-1, rows.shape[-1] // 2).contiguous()
        gradient = ctx.situ_glu_grad(
            grad_rows, rows, dim=-1, beta=ctx.beta, linear_beta=ctx.linear_beta, activate_left=True,
        )
        return gradient.reshape(ctx.input_shape), None, None, None, None


def _load_ascendc_packed() -> PackedSiTUFn:
    """Load the AscendC forward and backward kernels for packed SiTU."""
    extension = require_package("cann_ops_nn")
    require_symbol(extension, "situ_glu")
    require_symbol(extension, "situ_glu_grad")

    def run(packed: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
        if not packed.numel():
            return packed[..., :packed.shape[-1] // 2]
        return _SituAutograd.apply(packed, beta, linear_beta, extension.situ_glu, extension.situ_glu_grad)

    return run


def _load_ascendc() -> SiTUFn:
    packed_operation = _load_ascendc_packed()

    def run(gate: torch.Tensor, up: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
        return packed_operation(torch.cat((gate, up), dim=-1), beta, linear_beta)

    return run


def register_situ(registry: OpRegistry) -> None:
    """Register separate and packed contracts under a single SiTU setting."""
    registry.register_family("situ", specs=(SITU, SITU_PACKED))
    registry.register_impl(SITU, name="native", devices=("cpu", "cuda", "npu"), load=lambda: _native)
    registry.register_impl(SITU, name="ascendc", devices=("npu",), load=_load_ascendc)
    registry.register_impl(SITU_PACKED, name="native", devices=("cpu", "cuda", "npu"), load=lambda: _native_packed)
    registry.register_impl(SITU_PACKED, name="ascendc", devices=("npu",), load=_load_ascendc_packed)
