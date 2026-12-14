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
"""mHC pre composition, coefficient splitting and stream aggregation."""

from __future__ import annotations

from typing import Any, Protocol

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F


from .._dependency import require_package, require_symbol
from .gemm import kernel_symbol
from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec
from .sinkhorn import _load_tile_kernels as load_tile_sinkhorn
from .sinkhorn import native_sinkhorn


class MhcPreFn(Protocol):
    """Return block input, post/residual coefficients and unchanged residual streams."""

    def __call__(
        self, x: torch.Tensor, phi: torch.Tensor, branch_alpha: torch.Tensor, branch_beta: torch.Tensor,
        num_stream: int, sinkhorn_iters: int = 20, norm_eps: float = 1e-6, hc_eps: float = 1e-6,
        gamma: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Normalize, project and mix flattened residual streams."""


class MhcSplitFn(Protocol):
    """Generate pre, post and unnormalized residual coefficients."""

    def __call__(
        self, mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, num_stream: int,
        *, post_multiplier: float = 2.0, epsilon: float = 1e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split the projected coefficients without normalizing the residual matrix."""


class MhcApplyFn(Protocol):
    """Aggregate explicit residual streams using the supplied pre coefficients."""

    def __call__(self, hidden: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
        """Return the weighted sum in the activation dtype."""


MHC_PRE = OpSpec[MhcPreFn](config_key="mhc_pre")
MHC_SPLIT = OpSpec[MhcSplitFn](config_key="mhc_pre", variant="split_mixes")
MHC_PRE_APPLY = OpSpec[MhcApplyFn](config_key="mhc_pre", variant="apply_mix")


def _native_split(mixes, scale, base, num_stream, *, post_multiplier=2.0, epsilon=1e-6):
    pre, post, residual = mixes.split((num_stream, num_stream, num_stream * num_stream), dim=-1)
    pre_bias, post_bias, res_bias = base.reshape(-1).split((num_stream, num_stream, num_stream * num_stream))
    alpha = scale.reshape(-1)
    return (torch.sigmoid(pre * alpha[0] + pre_bias) + epsilon,
            torch.sigmoid(post * alpha[1] + post_bias) * post_multiplier,
            (residual * alpha[2] + res_bias).unflatten(-1, (num_stream, num_stream)))


def _native_apply(hidden, pre):
    return (hidden.float() * pre.unsqueeze(-1)).sum(-2).to(hidden.dtype)


def _compose_pre(split, normalize, collapse, *, share_activation=False) -> MhcPreFn:
    """Compose the projection, mixing coefficients and collapsed mHC input."""
    def run(
        x: Any,
        phi: Any,
        branch_alpha: Any,
        branch_beta: Any,
        num_stream: Any,
        sinkhorn_iters: Any=20,
        norm_eps: Any=1e-6,
        hc_eps: Any=1e-6,
        gamma: Any=None,
    ) -> Any:
        """Keep normalization/projection differentiable and parameters owned by the module."""
        activation = x.float()
        normalized = F.rms_norm(activation, (x.shape[-1],), eps=norm_eps)
        if gamma is not None:
            normalized = normalized * gamma.reshape(-1).float()
        mixes = F.linear(normalized, phi.float())  # pylint: disable=not-callable
        pre, post, residual = split(mixes, branch_alpha, branch_beta, num_stream, epsilon=hc_eps)
        # Native projection and collapse share the cast so their VJPs sum in FP32.
        # The TileKernels collapse ABI consumes the original activation dtype.
        hidden = (activation if share_activation else x).unflatten(-1, (num_stream, x.shape[-1] // num_stream))
        collapsed = collapse(hidden, pre).to(x.dtype)
        # Accumulate the identity VJP with projection and collapse before rounding.
        skip = activation.to(x.dtype) if share_activation and activation.requires_grad else x
        return collapsed, post, normalize(residual, sinkhorn_iters, hc_eps), skip

    return run


class _TileSplit(torch.autograd.Function):
    """Bind the upstream coefficient kernels, including scale and bias gradients."""

    @staticmethod
    def forward(ctx: Any, mixes: Any, scale: Any, base: Any, multiplier: Any, epsilon: Any, kernels: Any) -> Any:
        """Write the three coefficient outputs using the upstream 4-stream ABI."""
        pre = mixes.new_empty(mixes.shape[0], 4)
        post = torch.empty_like(pre)
        residual = mixes.new_empty(mixes.shape[0], 16)
        kernels.mhc_pre_split_mixes_fwd(mixes, scale, base, pre, post, residual, multiplier, epsilon)
        ctx.save_for_backward(mixes, post, scale, base)
        ctx.multiplier, ctx.backward_kernel = multiplier, kernels.mhc_pre_split_mixes_bwd
        return pre, post, residual

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, pre_grad: Any, post_grad: Any, residual_grad: Any) -> Any:
        """Return input, scale and bias gradients from the upstream backward."""
        mixes, post, scale, base = ctx.saved_tensors
        grad_mixes, grad_scale, grad_base = (torch.empty_like(t) for t in (mixes, scale, base))
        ctx.backward_kernel(pre_grad.contiguous(), post_grad.contiguous(), residual_grad.contiguous(),
                            mixes, post, scale, base, grad_mixes, grad_scale, grad_base, ctx.multiplier)
        return grad_mixes, grad_scale, grad_base, None, None, None


class _TileApply(torch.autograd.Function):
    """Bind the upstream stream aggregation and its accumulating backward."""

    @staticmethod
    def forward(ctx: Any, hidden: Any, pre: Any, kernels: Any) -> Any:
        """Keep explicit streams and coefficients for backward."""
        output = hidden.new_empty(hidden.shape[0], hidden.shape[-1])
        kernels.mhc_pre_apply_mix_fwd(hidden, pre, output)
        ctx.save_for_backward(hidden, pre)
        ctx.backward_kernel = kernels.mhc_pre_apply_mix_bwd
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, gradient: Any) -> Any:
        """Zero the activation gradient because the upstream kernel adds into it."""
        hidden, pre = ctx.saved_tensors
        hidden_grad = torch.zeros_like(hidden)
        pre_grad = ctx.backward_kernel(gradient.contiguous(), hidden, pre, hidden_grad)
        return hidden_grad, pre_grad, None


def _load_tile_split() -> MhcSplitFn:
    """Load the TileKernels mHC coefficient splitter."""
    kernels = require_package("tile_kernels.mhc")
    for name in ("mhc_pre_split_mixes_fwd", "mhc_pre_split_mixes_bwd"):
        require_symbol(kernels, name)

    def run(mixes: Any, scale: Any, base: Any, num_stream: Any, *, post_multiplier: Any=2.0, epsilon: Any=1e-6) -> Any:
        """Flatten token axes while preserving the coefficient shapes and gradient links."""
        if num_stream != 4:
            raise ValueError("TileKernels mHC coefficient splitting requires four streams")
        flat = mixes.reshape(-1, 24).contiguous()
        alpha, bias = scale.reshape(-1).contiguous(), base.reshape(-1).contiguous()
        _, _, residual = _TileSplit.apply(flat, alpha, bias, post_multiplier, epsilon, kernels)
        # Keep the sigmoid and its VJP on the same FP32 path. A one-ULP
        # difference can change BF16 stream reductions and later expert IDs.
        # Split each projection once to avoid chained slice gradients.
        projected, _ = flat.split((8, 16), dim=-1)
        weights, _ = alpha.split((2, 1))
        offsets, _ = bias.split((8, 16))
        logits = projected.view(-1, 2, 4) * weights.view(2, 1) + offsets.view(2, 4)
        pre, post = logits.sigmoid().unbind(1)
        pre, post = pre + epsilon, post * post_multiplier
        shape = mixes.shape[:-1]
        return pre.reshape(*shape, 4), post.reshape(*shape, 4), residual.reshape(*shape, 4, 4)

    return run


def _load_tile_apply() -> MhcApplyFn:
    """Load the TileKernels mHC input reduction."""
    kernels = require_package("tile_kernels.mhc")
    for name in ("mhc_pre_apply_mix_fwd", "mhc_pre_apply_mix_bwd"):
        require_symbol(kernels, name)

    def run(hidden: Any, pre: Any) -> Any:
        """Restore token axes after the upstream three-dimensional stream aggregation."""
        output = _TileApply.apply(hidden.reshape(-1, *hidden.shape[-2:]).contiguous(),
                                  pre.reshape(-1, pre.shape[-1]).contiguous(), kernels)
        return output.reshape(*hidden.shape[:-2], hidden.shape[-1])

    return run


def _load_tile_pre() -> MhcPreFn:
    return _compose_pre(_load_tile_split(), load_tile_sinkhorn(), _load_tile_apply())


_native_pre = _compose_pre(_native_split, native_sinkhorn, _native_apply, share_activation=True)


class _CannPreWithSkip(torch.autograd.Function):
    """Use CANN's separate Pre and Sinkhorn kernels to fuse the skip into dx."""

    @staticmethod
    def forward(ctx: Any, x: Any, phi: Any, alpha: Any, beta: Any, gamma: Any, options: Any, npu: Any) -> Any:
        """Retain the intermediate statistics required by the two CANN backwards."""
        streams, iterations, norm_eps, hc_eps = options
        hidden = x.unflatten(-1, (streams, -1))
        block, post, logits, inv_rms, mixes, pre = npu.npu_mhc_pre(
            hidden, phi, alpha, beta, gamma=gamma, norm_eps=norm_eps, hc_eps=hc_eps, out_flag=1, inner_precise=0,
        )
        residual, norm, sums = npu.npu_mhc_sinkhorn(logits, eps=hc_eps, num_iters=iterations, out_flag=1)
        ctx.save_for_backward(hidden, phi, alpha, gamma, inv_rms, mixes, pre, post, norm, sums)
        ctx.npu, ctx.hc_eps = npu, hc_eps
        return block, post, residual, x

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, block: Any, post: Any, residual: Any, skip: Any) -> Any:
        """Accumulate the identity gradient inside Pre before the final BF16 cast."""
        hidden, phi, alpha, gamma, inv_rms, mixes, pre, saved_post, norm, sums = ctx.saved_tensors
        logits = ctx.npu.npu_mhc_sinkhorn_backward(residual.contiguous(), norm, sums)
        dx, dphi, dalpha, dbeta, dgamma = ctx.npu.npu_mhc_pre_backward(
            hidden, phi, alpha, block.contiguous(), post.contiguous(), logits, inv_rms, mixes, pre, saved_post,
            gamma=gamma, hc_eps=ctx.hc_eps, grad_x_post=skip.reshape_as(hidden).contiguous(),
        )
        return dx.flatten(-2), dphi, dalpha, dbeta, dgamma if gamma is not None else None, None, None


def _load_cann() -> MhcPreFn:
    """Bind the CANN mHC pre operators for training and inference."""
    require_package("cann_ops_transformer.ops.mhc_pre_sinkhorn")
    require_symbol(torch.ops.cann_ops_transformer, "mhc_pre_sinkhorn")
    # The fused implementation is imported only on selection to avoid an Ops initialization cycle.
    from hyper_parallel.components.functional.mhc_pre import mhc_pre as fused_mhc_pre  # pylint: disable=C0415

    def run(x: Any, phi: Any, branch_alpha: Any, branch_beta: Any, num_stream: Any,
            sinkhorn_iters: Any = 20, norm_eps: Any = 1e-6, hc_eps: Any = 1e-6, gamma: Any = None) -> Any:
        """Use the FP32 input derivative for BF16 training on Ascend 950."""
        options = (num_stream, sinkhorn_iters, norm_eps, hc_eps)
        if (x.dtype == torch.bfloat16 and x.requires_grad and torch.is_grad_enabled()
                and x.device.type == "npu"
                and torch.npu.get_device_name(x.device).startswith(("Ascend950", "Ascend910_95"))):
            npu = require_package("torch_npu")
            for name in ("npu_mhc_pre", "npu_mhc_pre_backward", "npu_mhc_sinkhorn", "npu_mhc_sinkhorn_backward"):
                require_symbol(npu, name)
            gain = None if gamma is None else gamma.float().reshape(num_stream, -1)
            return _CannPreWithSkip.apply(x, phi.float(), branch_alpha.float(), branch_beta.float(), gain, options, npu)
        return fused_mhc_pre(x, phi, branch_alpha, branch_beta, *options, gamma, backend="cann")

    return run


class MhcPrenormFn(Protocol):
    """Return projection partials and squared sums; this operation does not apply RMSNorm."""

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        num_splits: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split contiguous 256-column blocks, with earlier splits receiving remainder blocks."""


MHC_PRENORM = OpSpec[MhcPrenormFn](config_key="mhc_pre", variant="prenorm_projection")


def _ranges(width, splits):
    if width <= 0 or width % 256 or not 1 <= splits <= width // 256:
        raise ValueError("Prenorm projection requires positive K divisible by 256 and 1..K/256 splits")
    blocks, extra = divmod(width // 256, splits)
    return [(256 * (i * blocks + min(i, extra)), 256 * ((i + 1) * blocks + min(i + 1, extra))) for i in range(splits)]


def native_prenorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve split dimension only when explicitly requested."""
    projected, squared = [], []
    for start, end in _ranges(x.shape[-1], num_splits or 1):
        columns = x[..., start:end].float()
        projected.append(columns @ weight[..., start:end].float().T)
        squared.append(columns.square().sum(-1))
    return (torch.stack(projected), torch.stack(squared)) if num_splits is not None else (projected[0], squared[0])


class _PrenormProjection(torch.autograd.Function):
    """Attach both projection and squared-sum gradients to upstream forward outputs."""

    @staticmethod
    def forward(ctx: Any, x: Any, weight: Any, splits: Any, kernel: Any) -> Any:
        """Execute the selected backend and retain the tensors needed for backward."""
        shape = (x.shape[0], weight.shape[0])
        prefix = () if splits is None else (splits,)
        projection = torch.empty((*prefix, *shape), device=x.device, dtype=torch.float32)
        squared = torch.empty((*prefix, x.shape[0]), device=x.device, dtype=torch.float32)
        kernel(x, weight, projection, squared, num_splits=splits)
        ctx.save_for_backward(x, weight)
        ctx.splits = splits
        ctx.set_materialize_grads(False)
        return projection, squared

    @staticmethod
    def backward(ctx: Any, grad_projection: Any, grad_squared: Any) -> Any:
        """Return the input gradients required by the operator contract."""
        x, weight = ctx.saved_tensors
        if ctx.splits is None:
            grad_projection = None if grad_projection is None else grad_projection.unsqueeze(0)
            grad_squared = None if grad_squared is None else grad_squared.unsqueeze(0)
        grad_x, grad_w = torch.zeros_like(x, dtype=torch.float32), torch.zeros_like(weight, dtype=torch.float32)
        for i, (start, end) in enumerate(_ranges(x.shape[-1], ctx.splits or 1)):
            if grad_projection is not None:
                grad_x[:, start:end] = grad_projection[i] @ weight[:, start:end].float()
                grad_w[:, start:end] = grad_projection[i].T @ x[:, start:end].float()
            if grad_squared is not None:
                grad_x[:, start:end] += 2 * x[:, start:end].float() * grad_squared[i, :, None]
        return grad_x.to(x.dtype), grad_w.to(weight.dtype), None, None


def load_prenorm() -> MhcPrenormFn:
    """Load DeepGEMM's fused projection/squared-sum forward lazily."""
    kernel = kernel_symbol(require_package("deep_gemm"), "tf32_hc_prenorm_gemm")

    def run(x: Any, weight: Any, *, num_splits: Any=None) -> Any:
        """Apply the operator contract using the selected implementation."""
        return _PrenormProjection.apply(x, weight, num_splits, kernel)

    return run


def register_mhc_pre(registry: OpRegistry) -> None:
    """Register complete Pre and its reusable coefficient/aggregation stages."""
    registry.register_family("mhc_pre", specs=(MHC_PRE, MHC_SPLIT, MHC_PRE_APPLY, MHC_PRENORM))
    registry.register_impl(MHC_PRENORM, name="native", devices=("cpu", "cuda", "npu"), load=lambda: native_prenorm)
    registry.register_impl(MHC_PRENORM, name="deep_gemm", devices=("npu",), load=load_prenorm)
    for spec, native, tile in (
        (MHC_PRE, lambda: _native_pre,
         _load_tile_pre),
        (MHC_SPLIT, lambda: _native_split, _load_tile_split),
        (MHC_PRE_APPLY, lambda: _native_apply, _load_tile_apply),
    ):
        registry.register_impl(spec, name="native", devices=("cpu", "cuda", "npu"), load=native)
        registry.register_impl(spec, name="tile_kernels", devices=("npu",), load=tile)
    registry.register_impl(MHC_PRE, name="cann", devices=("npu",), load=_load_cann)


def mhc_pre(
    x: torch.Tensor,
    phi: torch.Tensor,
    branch_alpha: torch.Tensor,
    branch_beta: torch.Tensor,
    num_stream: int,
    sinkhorn_iters: int = 20,
    norm_eps: float = 1e-6,
    hc_eps: float = 1e-6,
    gamma: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalize, project and mix flattened residual streams.

    Args:
        x: Input tensor or encoded data and scale pair, according to the contract.
        phi: Mixing projection matrix.
        branch_alpha: Learned coefficient scales.
        branch_beta: Learned coefficient biases.
        num_stream: Number of residual streams.
        sinkhorn_iters: Number of Sinkhorn iterations.
        norm_eps: RMS normalization epsilon.
        hc_eps: Mixing normalization epsilon.
        gamma: Optional learned normalization gain.

    Returns:
        Collapsed input, post coefficients, residual mixing coefficients, and residual.

    Notes:
        The result preserves the tensor layout expected by mHC module families.
    """
    implementation = _select_for_call(MHC_PRE, device=x.device)
    return implementation(x, phi, branch_alpha, branch_beta, num_stream, sinkhorn_iters, norm_eps, hc_eps, gamma)


def mhc_pre_apply(hidden: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """Return the weighted sum in the activation dtype.

    Args:
        hidden: Residual stream activations.
        pre: Pre-mixing coefficients.

    Returns:
        Collapsed input in the residual activation dtype.

    Notes:
        The coefficients reduce the stream dimension.
    """
    return _select_for_call(MHC_PRE_APPLY, device=hidden.device)(hidden, pre)


def mhc_split_mixes(
    mixes: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    num_stream: int,
    *,
    post_multiplier: float = 2.0,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split the projected coefficients without normalizing the residual matrix.

    Args:
        mixes: Projected mixing logits.
        scale: Learned coefficient scales.
        base: Learned coefficient biases.
        num_stream: Number of residual streams.
        post_multiplier: Scale applied after the post sigmoid.
        epsilon: Offset added after the pre sigmoid.

    Returns:
        Pre coefficients, post coefficients, and the unnormalized mixing matrix.

    Notes:
        The residual matrix is normalized by the caller.
    """
    implementation = _select_for_call(MHC_SPLIT, device=mixes.device)
    return implementation(mixes, scale, base, num_stream, post_multiplier=post_multiplier, epsilon=epsilon)


def mhc_prenorm_projection(
    x: torch.Tensor, weight: torch.Tensor, *, num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split contiguous 256-column blocks, with earlier splits receiving remainder blocks.

    Args:
        x: Input tensor or encoded data and scale pair, according to the contract.
        weight: Projection weight.
        num_splits: Optional number of projection splits.

    Returns:
        Per-split projection contributions and squared sums.

    Notes:
        The caller combines splits before applying normalization.
    """
    return _select_for_call(MHC_PRENORM, device=x.device)(x, weight, num_splits=num_splits)
