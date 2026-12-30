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
"""Sinkhorn normalization of mHC residual mixing logits."""

from typing import Any, Protocol, Tuple

import torch
from torch.autograd.function import once_differentiable

from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec
from .._dependency import require_package, require_symbol


class SinkhornFn(Protocol):
    """Approximately balance square residual-mixing logits using Sinkhorn iterations.

    Start with row softmax plus eps, normalize columns once, then alternate
    row and column normalization for the remaining sinkhorn_iters - 1 rounds.
    Each denominator includes eps, so row and column sums are approximate.
    The native reference uses the input dtype; logits remain differentiable.
    """

    def __call__(self, x: torch.Tensor, sinkhorn_iters: int = 20, eps: float = 1e-6) -> torch.Tensor:
        """Return the normalized matrix.

        Args:
            x: Square mixing logits [..., streams, streams].
            sinkhorn_iters: Number of normalization rounds, normally at least one.
            eps: Stability term added after softmax and to normalization denominators.

        Returns:
            Balanced mixing matrices with the input shape.
        """


SINKHORN = OpSpec[SinkhornFn](config_key='sinkhorn')


def sinkhorn(x: torch.Tensor, sinkhorn_iters: int = 20, eps: float = 1e-06) -> torch.Tensor:
    """Return the normalized matrix.

    Args:
        x: Square mixing logits [..., streams, streams].
        sinkhorn_iters: Number of normalization rounds, normally at least one.
        eps: Stability term added after softmax and to normalization denominators.

    Returns:
        Balanced mixing matrices with the input shape.

    Notes:
        Approximately balance square residual-mixing logits using Sinkhorn iterations.

        Start with row softmax plus eps, normalize columns once, then alternate
        row and column normalization for the remaining sinkhorn_iters - 1 rounds.
        Each denominator includes eps, so row and column sums are approximate.
        The native reference uses the input dtype; logits remain differentiable.
    """
    operation = _select_for_call(SINKHORN, device=x.device)
    return operation(x, sinkhorn_iters, eps)


class _Sinkhorn(torch.autograd.Function):
    """Autograd bridge for the NPU Sinkhorn custom operator."""

    @staticmethod
    def forward(
        ctx: Any,
        h_res: torch.Tensor,
        sinkhorn_iters: int = 20,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Run the NPU Sinkhorn forward operator."""
        output, norm_out, sum_out = torch.ops.custom.npu_sinkhorn(
            h_res,
            out_flag=1,
            eps=eps,
            num_iters=sinkhorn_iters,
        )
        ctx.save_for_backward(norm_out, sum_out)
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        """Run the NPU Sinkhorn backward operator."""
        norm_out, sum_out = ctx.saved_tensors
        grad_h_res = torch.ops.custom.npu_sinkhorn_grad(grad_output, norm_out, sum_out)
        grads = [grad_h_res, None, None]
        return tuple(grads)


def native_sinkhorn(h_res: torch.Tensor, sinkhorn_iters: int = 20, eps: float = 1e-6) -> torch.Tensor:
    """Normalize a square mixing matrix with the portable PyTorch algorithm.

    Args:
        h_res: Residual mixing logits.
        sinkhorn_iters: Number of normalization iterations.
        eps: Numerical stability epsilon.

    Returns:
        The normalized residual mixing matrix.
    """
    h_res = h_res.softmax(-1) + eps
    col_sum = h_res.sum(-2, keepdim=True)
    h_res = h_res / (col_sum + eps)
    for _ in range(sinkhorn_iters - 1):
        row_sum = h_res.sum(-1, keepdim=True)
        h_res = h_res / (row_sum + eps)
        col_sum = h_res.sum(-2, keepdim=True)
        h_res = h_res / (col_sum + eps)
    return h_res


def _load_omni() -> SinkhornFn:
    require_package("omni_training_custom_ops")
    require_symbol(torch.ops.custom, "npu_sinkhorn")
    require_symbol(torch.ops.custom, "npu_sinkhorn_grad")
    return _Sinkhorn.apply


class _FourStreamNorm(torch.autograd.Function):
    """Keep softmax in the eager graph and fuse only the alternating divisions."""

    @staticmethod
    def forward(ctx, soft, iterations, eps):
        """Save the exact probabilities used by forward for backward recomputation."""
        from ._sinkhorn_asc import _normalize  # pylint: disable=import-outside-toplevel

        ctx.save_for_backward(soft)
        ctx.normalize = _normalize
        ctx.options = (2 * iterations - 1, eps, require_package("tile_kernels.config").get_num_vec_cores())
        result = torch.empty_like(soft)
        _normalize(soft, soft, result, *ctx.options, False)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        """Match the eager quotient derivative before reducing broadcast gradients."""
        (soft,) = ctx.saved_tensors
        result = torch.empty_like(soft)
        ctx.normalize(soft, gradient.contiguous(), result, *ctx.options, True)
        return result, None, None


class _TileKernelsSinkhorn(torch.autograd.Function):
    """Bind upstream's buffer-writing normalization kernels to autograd."""

    @staticmethod
    def forward(ctx, x, iterations, eps, kernels):
        """Retain logits because the upstream backward recomputes normalization."""
        # Match eager reductions before the BF16 residual update. The fused
        # backward reconstructs its own normalization statistics from x.
        output = native_sinkhorn(x, iterations, eps)
        ctx.save_for_backward(x)
        ctx.iterations, ctx.eps, ctx.backward_kernel = iterations, eps, kernels.mhc_sinkhorn_bwd
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        """Fill the logit gradient using the matching iteration count and epsilon."""
        (x,) = ctx.saved_tensors
        result = torch.empty_like(x)
        ctx.backward_kernel(gradient.contiguous(), x, result, ctx.iterations, ctx.eps)
        return result, None, None, None


def _load_tile_kernels() -> SinkhornFn:
    """Load TileKernels Sinkhorn normalization and its gradient."""
    kernels = require_package("tile_kernels.mhc")
    for symbol in ("mhc_sinkhorn_fwd", "mhc_sinkhorn_bwd"):
        require_symbol(kernels, symbol)

    def run(x, sinkhorn_iters=20, eps=1e-6):
        """Keep the 4-stream restriction of the Ascend SIMD normalization."""
        if x.shape[-2:] != (4, 4):
            raise ValueError("TileKernels Sinkhorn requires 4-by-4 mixing matrices")
        flat = x.reshape(-1, 4, 4).contiguous()
        if x.requires_grad and flat.device.type == "npu" and flat.dtype == torch.float32:
            # Four matrices per vector. Bound the on-chip recomputation buffer.
            if not 1 <= sinkhorn_iters <= 20 or not flat.numel():
                return native_sinkhorn(x, sinkhorn_iters, eps)
            count = flat.shape[0]
            soft = flat.softmax(-1).view(count, 16)
            if count % 4:
                soft = torch.nn.functional.pad(soft, (0, 0, 0, -count % 4))
            output = _FourStreamNorm.apply(soft, sinkhorn_iters, eps)
            if count % 4:
                output = output[:count]
        elif x.requires_grad:
            output = _TileKernelsSinkhorn.apply(flat, sinkhorn_iters, eps, kernels)
        else:
            output = torch.empty_like(flat)
            kernels.mhc_sinkhorn_fwd(flat, output, sinkhorn_iters, eps)
        return output.reshape(x.shape)

    return run


def register_sinkhorn(registry: OpRegistry) -> None:
    """Register basic Torch normalization and Omni's fused implementation."""
    registry.register_family("sinkhorn", specs=(SINKHORN,))
    registry.register_impl(SINKHORN, name="native", devices=("cpu", "cuda", "npu"), load=lambda: native_sinkhorn)
    registry.register_impl(SINKHORN, name="omni", devices=("npu",), load=_load_omni)
    registry.register_impl(SINKHORN, name="tile_kernels", devices=("npu",), load=_load_tile_kernels)
