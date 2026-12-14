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
"""Backends for residual mixing after an mHC-wrapped sublayer."""

from __future__ import annotations

from typing import Any, Protocol, Tuple

import torch
from torch.autograd.function import once_differentiable

from .._dependency import require_package, require_symbol
from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec


class MhcPostFn(Protocol):
    """Mix transformed and residual streams using learned mHC coefficients.

    Reshape residual into streams and compute, for output stream j,
    h_post[j] * x + sum_i(h_res[i, j] * residual[i]). Flatten output stream
    and hidden axes. The native implementation restores the sublayer output dtype.
        TileKernels uses the native formula for two-stream training.
    """

    def __call__(
        self, x: torch.Tensor, residual: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor, num_stream: int,
    ) -> torch.Tensor:
        """Return mixed streams with the stream dimension flattened.

        Args:
            x: Sublayer outputs [batch, sequence, hidden].
            residual: Residual states [batch, sequence, num_stream * hidden].
            h_post: Sublayer mixing coefficients [batch, sequence, num_stream].
            h_res: Residual mixing coefficients [batch, sequence, num_stream, num_stream].
            num_stream: Number of residual streams.

        Returns:
            Mixed residual states [batch, sequence, num_stream * hidden] in the x dtype.
        """


def mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    num_stream: int,
) -> torch.Tensor:
    """Mix residual streams using the process-wide backend configuration.

    Args:
        x: Sublayer outputs [batch, sequence, hidden].
        residual: Residual states [batch, sequence, num_stream * hidden].
        h_post: Sublayer mixing coefficients [batch, sequence, num_stream].
        h_res: Residual mixing coefficients [batch, sequence, num_stream, num_stream].
        num_stream: Number of residual streams.

    Returns:
        Mixed residual states [batch, sequence, num_stream * hidden] in the x dtype.

    Notes:
        Mix transformed and residual streams using learned mHC coefficients.

        Reshape residual into streams and compute, for output stream j,
        h_post[j] * x + sum_i(h_res[i, j] * residual[i]). Flatten output stream
        and hidden axes. The native implementation restores the sublayer output dtype.
        TileKernels uses the native formula for two-stream training.
    """
    operation = _select_for_call(MHC_POST, device=x.device)
    return operation(x, residual, h_post, h_res, num_stream)


MHC_POST = OpSpec[MhcPostFn](config_key='mhc_post')


def _native(
    x: torch.Tensor, residual: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor, num_stream: int,
) -> torch.Tensor:
    streams = residual.reshape(x.shape[0], x.shape[1], num_stream, x.shape[-1])
    transformed = h_post.unsqueeze(-1) * x.unsqueeze(-2)
    mixed = (h_res.unsqueeze(-1) * streams.unsqueeze(-2)).sum(dim=2)
    return (transformed + mixed).flatten(2).to(x.dtype)


class _CannMhcPost(torch.autograd.Function):
    """Pair CANN dispatcher forward and backward under the ops hardware boundary."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        h_res: torch.Tensor,
        h_out: torch.Tensor,
        h_post: torch.Tensor,
    ) -> torch.Tensor:
        """Save the stream inputs and invoke the registered CANN operator."""
        ctx.save_for_backward(x, h_res, h_out, h_post)
        return torch.ops.cann_ops_transformer.mhc_post(x, h_res, h_out, h_post)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load and invoke CANN's explicit dispatcher backward lazily."""
        require_package("cann_ops_transformer.ops.mhc_post_backward")
        x, h_res, h_out, h_post = ctx.saved_tensors
        return torch.ops.cann_ops_transformer.mhc_post_backward(
            grad_output.contiguous(), x, h_res, h_out, h_post,
        )


class _MhcPost(torch.autograd.Function):
    """Autograd bridge for the legacy omni NPU MHC post operator."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        h_res: torch.Tensor,
        h_out: torch.Tensor,
        h_post: torch.Tensor,
    ) -> torch.Tensor:
        """Run the legacy omni NPU MHC post forward operator."""
        ctx.save_for_backward(x, h_res, h_out, h_post)
        return torch.ops.custom.npu_ai_infra_manifold_constrained_hyper_connection_post(
            x,
            h_res,
            h_out,
            h_post,
        )

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the legacy omni NPU MHC post backward operator."""
        x, h_res, h_out, h_post = ctx.saved_tensors
        grad_x, grad_h_res, grad_h_out, grad_h_post = torch.ops.custom.npu_ai_infra_mhc_post_grad(
            grad_output.contiguous(),
            x,
            h_res,
            h_out,
            h_post,
        )
        return grad_x, grad_h_res, grad_h_out, grad_h_post


def _load_native() -> MhcPostFn:
    return _native


def _load_omni() -> MhcPostFn:
    """Load the Omni mHC post kernel and its autograd adapter."""
    require_package("omni_training_custom_ops")
    require_symbol(torch.ops.custom, "npu_ai_infra_manifold_constrained_hyper_connection_post")
    require_symbol(torch.ops.custom, "npu_ai_infra_mhc_post_grad")

    def run(
        x: torch.Tensor, residual: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor, num_stream: int,
    ) -> torch.Tensor:
        """Adapt flattened streams to the Omni autograd bridge."""
        if x.dtype == torch.float32:
            raise ValueError("Fused mHC post does not support FP32 inputs; configure ops.mhc_post='native'")
        streams = residual.reshape(x.shape[0], x.shape[1], num_stream, -1)
        return _MhcPost.apply(streams, h_res, x, h_post).flatten(2)

    return run


def _load_cann() -> MhcPostFn:
    """Load the CANN mHC post dispatcher and its autograd adapter."""
    require_package("cann_ops_transformer.ops.mhc_post")
    require_symbol(torch.ops.cann_ops_transformer, "mhc_post")

    def run(
        x: torch.Tensor, residual: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor, num_stream: int,
    ) -> torch.Tensor:
        """Adapt flattened streams to CANN's residual-first argument order."""
        if x.dtype == torch.float32:
            raise ValueError("Fused mHC post does not support FP32 inputs; configure ops.mhc_post='native'")
        streams = residual.reshape(x.shape[0], x.shape[1], num_stream, -1)
        return _CannMhcPost.apply(streams, h_res, x, h_post).flatten(2)

    return run


class _TileKernelsMhcPost(torch.autograd.Function):
    """Connect upstream's raw post forward and backward kernels."""

    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor,
        combine: torch.Tensor, kernels: Any,
    ) -> torch.Tensor:
        """Save the exact activation and coefficient tensors consumed by the kernel.

        Args:
            ctx: Autograd context.
            x: Sublayer output.
            residual: Explicit residual streams.
            post: Sublayer-mix coefficients.
            combine: Residual-mix coefficients.
            kernels: The upstream mHC module.

        Returns:
            Mixed residual streams.
        """
        ctx.save_for_backward(x, residual, post, combine)
        ctx.backward_kernel = kernels.mhc_post_bwd
        return kernels.mhc_post_fwd(x, residual, post, combine)

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, gradient: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        """Return the four tensor gradients from the upstream kernel.

        Args:
            ctx: Autograd context.
            gradient: Upstream gradient in explicit stream layout.

        Returns:
            Activation and coefficient gradients followed by the empty module gradient.
        """
        return (*ctx.backward_kernel(*ctx.saved_tensors, gradient.contiguous()), None)


def _load_tile_kernels() -> MhcPostFn:
    """Load the TileKernels mHC post implementation."""
    kernels = require_package("tile_kernels.mhc")
    for symbol in ("mhc_post_fwd", "mhc_post_bwd"):
        require_symbol(kernels, symbol)

    def run(
        x: torch.Tensor, residual: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor, num_stream: int,
    ) -> torch.Tensor:
        """Apply stream mixing with a precision-safe two-stream training path.

        Args:
            x: Sublayer output.
            residual: Flattened residual streams.
            h_post: Post-mix coefficients.
            h_res: Residual-mix coefficients.
            num_stream: Number of residual streams.

        Returns:
            The mixed streams flattened along the final axis.
        """
        # The Ascend kernel can corrupt the coefficient gradients for two streams.
        if num_stream == 2 and torch.is_grad_enabled() and any(
                tensor.requires_grad for tensor in (x, residual, h_post, h_res)):
            return _native(x, residual, h_post, h_res, num_stream)

        streams = residual.reshape(*x.shape[:2], num_stream, x.shape[-1]).contiguous()
        output = _TileKernelsMhcPost.apply(
            x.contiguous(), streams, h_post.unsqueeze(-1).contiguous(), h_res.contiguous(), kernels,
        )
        return output.flatten(2)

    return run


def register_mhc_post(registry: OpRegistry) -> None:
    """Register Torch residual mixing and the optional CANN and Omni kernels."""
    registry.register_family("mhc_post", specs=(MHC_POST,))
    registry.register_impl(MHC_POST, name="native", devices=("cuda", "cpu", "npu"), load=_load_native)
    registry.register_impl(MHC_POST, name="cann", devices=("npu",), load=_load_cann)
    registry.register_impl(MHC_POST, name="omni", devices=("npu",), load=_load_omni)
    registry.register_impl(MHC_POST, name="tile_kernels", devices=("npu",), load=_load_tile_kernels)
