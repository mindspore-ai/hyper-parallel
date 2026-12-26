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
"""Gated residual stream mixing and optional block injection."""

from collections.abc import Callable
from functools import partial
from math import isfinite
from typing import Protocol

import torch
import torch.nn.functional as F

from .._dependency import require_package, require_symbol
from ..factory import _select_for_call
from ..registry import ImplementationUnavailable, OpRegistry
from ..spec import OpSpec


class GatedResidualFn(Protocol):
    """Mix normalized residual branches with learned gates."""

    def __call__(
        self, x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, w_gate: torch.Tensor | None,
        gamma: torch.Tensor | None, channels: int, eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return mixed states and optional injection weights in the residual dtype."""


GATED_RESIDUAL = OpSpec[GatedResidualFn](config_key="gated_residual")


def gated_residual(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None = None,
    *,
    channels: int = 4,
    gamma: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run the low-rank gated residual mixer with optional write injection.

    Args:
        x: Residual state with final width ``channels * hidden_size``.
        w_down: Low-rank down projection with shape ``[rank, channels * hidden_size]``.
        w_up: Low-rank up projection with shape ``[channels * hidden_size, rank]``.
        w_gate: Optional write-gate projection with shape ``[channels, channels * hidden_size]``.
        channels: Number of residual branches.
        gamma: Optional zero-centered RMSNorm scale. The effective scale is ``1 + gamma``.
        eps: RMSNorm epsilon.

    Returns:
        A pair ``(mixed, injection)``. ``injection`` is ``None`` when ``w_gate`` is absent.

    Notes:
        Both outputs follow the input dtype. AscendC computes FP32 residual streams
        in the autocast or down-projection dtype, leaving the bypass unchanged.

    Raises:
        ValueError: The input layout or execution dtype is invalid.
    """
    _validate_input_layout(x, channels)
    _validate_eps(eps)
    _validate_projection_shapes(x, w_down, w_up, w_gate, gamma, channels)
    operation = _select_for_call(GATED_RESIDUAL, device=x.device)
    if not x.numel():
        return _empty_result(x, w_down, w_up, w_gate, gamma, channels)
    return operation(x, w_down, w_up, w_gate, gamma, channels, eps)


def _validate_input_layout(x: torch.Tensor, channels: int) -> None:
    """Validate the input layout needed by the Python dispatcher."""
    if x.ndim < 1:
        raise ValueError("Gated Residual input must have at least one dimension")
    if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
        raise ValueError("Gated Residual channels must be a positive integer")
    if x.shape[-1] == 0 or x.shape[-1] % channels:
        raise ValueError("Gated Residual input width must be positive and divisible by channels")


def _validate_eps(eps: float) -> None:
    """Validate epsilon for every implementation."""
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not isfinite(eps) or eps <= 0:
        raise ValueError("Gated Residual eps must be finite and positive")


def _validate_projection_shapes(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None,
    gamma: torch.Tensor | None,
    channels: int,
) -> None:
    """Validate projection and optional parameter shapes."""
    hidden_size = x.shape[-1]
    if w_down.ndim != 2 or w_down.shape[1] != hidden_size:
        raise ValueError("Gated Residual w_down must have shape [rank, input_width]")
    if w_up.ndim != 2 or tuple(w_up.shape) != (hidden_size, w_down.shape[0]):
        raise ValueError("Gated Residual w_up must have shape [input_width, rank]")
    if w_gate is not None and (w_gate.ndim != 2 or tuple(w_gate.shape) != (channels, hidden_size)):
        raise ValueError("Gated Residual w_gate must have shape [channels, input_width]")
    if gamma is not None and (gamma.ndim != 1 or gamma.shape[0] != hidden_size):
        raise ValueError("Gated Residual gamma must have shape [input_width]")


def _empty_result(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None,
    gamma: torch.Tensor | None,
    channels: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return shape-correct empty results while retaining all gradient edges."""
    hidden_size = x.shape[-1] // channels
    zero = x.reshape(-1)[:0].sum()
    for tensor in (w_down, w_up, w_gate, gamma):
        if tensor is not None:
            zero = zero + tensor.reshape(-1)[:0].sum().to(dtype=zero.dtype)
    mixed = x[..., :hidden_size].to(dtype=x.dtype) + zero.to(dtype=x.dtype)
    if w_gate is None:
        return mixed, None
    injection = x[..., :channels].to(dtype=x.dtype) + zero.to(dtype=x.dtype)
    return mixed, injection


def _native(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None,
    gamma: torch.Tensor | None,
    channels: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Evaluate the Gated Residual formula with Torch operators."""
    hidden_size = x.shape[-1] // channels
    values = x.float().unflatten(-1, (channels, hidden_size))
    normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + eps)
    if gamma is not None:
        normalized = normalized * (1.0 + gamma.float().unflatten(-1, (channels, hidden_size)))
    flattened = normalized.flatten(-2)
    lowrank = F.silu(F.linear(flattened, w_down.float()) / channels)
    gate = torch.sigmoid(F.linear(lowrank, w_up.float()))
    mixed = (gate.unflatten(-1, (channels, hidden_size)) * normalized).mean(dim=-2).to(dtype=x.dtype)
    if w_gate is None:
        return mixed, None
    injection = (2.0 * torch.sigmoid(F.linear(flattened, w_gate.float()) / channels)).to(dtype=x.dtype)
    return mixed, injection


def _ascendc(
    operator: Callable,
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None,
    gamma: torch.Tensor | None,
    channels: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Invoke the differentiable ops-transformer TextGatedResidual API."""
    output_dtype = x.dtype
    if output_dtype == torch.float32:
        # Only the mixer uses reduced precision. Preserve the bypass and the caller's dtype.
        device = x.device.type
        compute_dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else w_down.dtype
        x = x.to(compute_dtype)
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("AscendC Gated Residual requires a float16 or bfloat16 mixer dtype")
    output_shape = tuple(x.shape[:-1])
    hidden_size = x.shape[-1] // channels
    # The native API takes [B, S, D]. Flatten arbitrary leading token axes while
    # preserving differentiable reshape edges back to the model's layout.
    native_x = x.reshape(1, -1, x.shape[-1]).contiguous()
    native_dtype = native_x.dtype
    native_down = w_down.to(dtype=native_dtype).contiguous()
    native_up = w_up.to(dtype=native_dtype).contiguous()
    native_gate = None if w_gate is None else w_gate.to(dtype=native_dtype).contiguous()
    native_gamma = None if gamma is None else gamma.float().contiguous()
    result = operator(
        native_x,
        native_down,
        native_up,
        w_gate=native_gate,
        channels=channels,
        gamma=native_gamma,
        eps=eps,
    )
    if w_gate is None:
        mixed = result
        injection = None
    else:
        if not isinstance(result, tuple) or len(result) != 2:
            raise RuntimeError("TextGatedResidual must return (mixed, inject) when w_gate is provided")
        mixed, injection = result
    mixed = mixed.reshape(output_shape + (hidden_size,)).to(output_dtype)
    if injection is not None:
        injection = injection.reshape(output_shape + (channels,)).to(output_dtype)
    return mixed, injection


def _load_ascendc() -> GatedResidualFn:
    """Support the standalone and custom distributions of the differentiable wrapper."""
    errors = []
    missing_symbol = None
    for package in ("cann_ops_transformer", "cann_ops_transformer_custom"):
        try:
            module = require_package(f"{package}.ops.mhc.text_gated_residual")
        except ImplementationUnavailable as error:
            errors.append(str(error))
            continue
        try:
            require_symbol(module, "text_gated_residual")
        except ImplementationUnavailable as error:
            missing_symbol = error
            continue
        return partial(_ascendc, module.text_gated_residual)
    if missing_symbol is not None:
        raise missing_symbol
    raise ImplementationUnavailable(", ".join(errors))


def register_gated_residual(registry: OpRegistry) -> None:
    """Register the native mixer and optional AscendC implementation."""
    registry.register_family("gated_residual", specs=(GATED_RESIDUAL,))
    registry.register_impl(GATED_RESIDUAL, name="native", devices=("cpu", "cuda", "npu"), load=lambda: _native)
    registry.register_impl(GATED_RESIDUAL, name="ascendc", devices=("npu",), load=_load_ascendc)
