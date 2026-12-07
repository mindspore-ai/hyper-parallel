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
"""Gated Residual formulas with eager and optional CANN implementations."""

import importlib
from collections.abc import Callable
from math import isfinite

import torch
import torch.nn.functional as F


_BACKEND_ALIASES = {
    "eager": "eager",
    "torch": "eager",
    "ascendc": "ascendc",
    "cann": "ascendc",
}


def _validate_input_layout(x: torch.Tensor, channels: int) -> None:
    """Validate the input layout needed by the Python dispatcher."""
    if x.ndim < 1:
        raise ValueError("Gated Residual input must have at least one dimension")
    if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
        raise ValueError("Gated Residual channels must be a positive integer")
    if x.shape[-1] % channels:
        raise ValueError("Gated Residual input width must be divisible by channels")


def _validate_eps(eps: float) -> None:
    """Validate epsilon for the eager and empty-input paths."""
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


def _gated_residual_eager(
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


def _load_text_gated_residual() -> Callable:
    """Load the optional differentiable ops-transformer Python entry point."""
    errors = []
    for package_name in ("cann_ops_transformer", "cann_ops_transformer_custom"):
        try:
            module = importlib.import_module(f"{package_name}.ops.mhc.text_gated_residual")
        except (ImportError, OSError) as error:
            errors.append(f"{package_name}.ops.mhc.text_gated_residual: {error}")
            continue
        operator = getattr(module, "text_gated_residual", None)
        if callable(operator):
            return operator
        errors.append(f"{module.__name__}: text_gated_residual is not exported")
    detail = "; ".join(errors)
    raise ImportError(
        "Gated Residual backend='ascendc' requires the ops-transformer differentiable "
        "text_gated_residual Python wrapper and matching native forward/backward kernels. Install the matching "
        f"standalone package. Import details: {detail}"
    )


def _gated_residual_fused(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None,
    gamma: torch.Tensor | None,
    channels: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Invoke the differentiable ops-transformer TextGatedResidual API."""
    operator = _load_text_gated_residual()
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
    mixed = mixed.reshape(output_shape + (hidden_size,))
    if injection is not None:
        injection = injection.reshape(output_shape + (channels,))
    return mixed, injection


def gated_residual(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None = None,
    *,
    channels: int = 4,
    gamma: torch.Tensor | None = None,
    eps: float = 1e-6,
    backend: str = "eager",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run Gated Residual with eager Torch or the CANN fused implementation.

    Args:
        x: Residual state with final width ``channels * hidden_size``.
        w_down: Low-rank down projection with shape ``[rank, channels * hidden_size]``.
        w_up: Low-rank up projection with shape ``[channels * hidden_size, rank]``.
        w_gate: Optional write-gate projection with shape ``[channels, channels * hidden_size]``.
        channels: Number of residual branches.
        gamma: Optional zero-centered RMSNorm scale. The effective scale is ``1 + gamma``.
        eps: RMSNorm epsilon.
        backend: ``eager``/``torch`` or ``ascendc``/``cann``.

    Returns:
        A pair ``(mixed, injection)``. ``injection`` is ``None`` when ``w_gate`` is absent.

    Raises:
        ImportError: The selected native backend is unavailable or lacks its training API.
        ValueError: The backend or input layout is invalid.
    """
    try:
        resolved_backend = _BACKEND_ALIASES[backend]
    except (KeyError, TypeError) as error:
        raise ValueError("Gated Residual backend must be eager or ascendc") from error

    _validate_input_layout(x, channels)
    if x.numel() == 0 or any(size == 0 for size in x.shape[:-1]):
        # The native kernel is skipped for empty inputs, so validate the complete
        # eager contract here rather than relying on CANN's operator checks.
        _validate_eps(eps)
        _validate_projection_shapes(x, w_down, w_up, w_gate, gamma, channels)
        return _empty_result(x, w_down, w_up, w_gate, gamma, channels)
    if resolved_backend == "eager":
        _validate_eps(eps)
        _validate_projection_shapes(x, w_down, w_up, w_gate, gamma, channels)
        return _gated_residual_eager(x, w_down, w_up, w_gate, gamma, channels, eps)
    if x.device.type != "npu":
        raise ValueError("Gated Residual backend='ascendc' requires NPU tensors")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("Gated Residual backend='ascendc' supports float16 or bfloat16 inputs")
    # For nonempty AscendC calls, CANN validates projection shapes, optional
    # inputs, dtypes and epsilon. Keep only the checks needed before Python
    # reshaping and backend dispatch above.
    return _gated_residual_fused(x, w_down, w_up, w_gate, gamma, channels, eps)


__all__ = ["gated_residual"]
