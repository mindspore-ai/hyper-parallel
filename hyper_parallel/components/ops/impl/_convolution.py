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
"""Optional NPU kernels for dense and packed depthwise causal convolution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch.nn import functional as F

if TYPE_CHECKING:
    from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import (
        PackedSequenceInfo,
    )


class _AscendCConvolution(torch.autograd.Function):
    """Shared dense/packed convolution with joint SiLU and convolution backward."""

    @staticmethod
    def forward(
        ctx: Any,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        offsets: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Save preactivation and per-call metadata for joint backward.

        Args:
            ctx: Autograd context owning this call's saved tensors.
            inputs: Dense or packed token activations, including any valid history.
            weight: Depthwise convolution parameter with shape ``[C,1,W]``.
            bias: Optional channel bias.
            offsets: Packed document boundaries, or None for independent dense samples.
        """
        # Optional native operators must not be loaded by ordinary framework imports.
        from fla_npu.ops.ascendc import causal_conv1d_fn  # pylint: disable=import-outside-toplevel

        op_inputs = inputs if offsets is None else inputs.reshape(-1, inputs.shape[-1])
        op_inputs = op_inputs.contiguous()
        op_weight = weight[:, 0].transpose(0, 1).contiguous()
        cpu_offsets = None if offsets is None else torch.tensor(offsets, dtype=torch.int64, device="cpu")
        preactivation = causal_conv1d_fn(
            op_inputs, op_weight, bias, conv_states=None, activation=None,
            query_start_loc_cpu=cpu_offsets, head_num=0,
        )
        ctx.save_for_backward(op_inputs, op_weight, preactivation, cpu_offsets)
        ctx.input_shape = tuple(inputs.shape)
        ctx.has_bias = bias is not None
        ctx.input_layout = "BSND" if offsets is None else "TND"
        return F.silu(preactivation).reshape_as(inputs)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, None]:
        """Differentiate SiLU once inside the native convolution backward.

        Args:
            ctx: Autograd context holding this call's forward tensors and layout.
            grad_output: Gradient of the activated convolution output.
        """
        # Keep the optional native dependency lazy in backward as well as forward.
        from fla_npu.ops.ascendc import causal_conv1d_bwd  # pylint: disable=import-outside-toplevel

        inputs, weight, preactivation, cpu_offsets = ctx.saved_tensors
        grad_input, grad_weight, grad_bias, _ = causal_conv1d_bwd(
            x=inputs, y=preactivation, weight=weight,
            dy=grad_output.reshape_as(inputs).contiguous(),
            query_start_loc=cpu_offsets, activation=1, input_layout=ctx.input_layout,
        )
        return (
            grad_input.reshape(ctx.input_shape),
            grad_weight.transpose(0, 1).unsqueeze(1).contiguous(),
            grad_bias if ctx.has_bias else None,
            None,
        )


def _triton_convolution(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    info: PackedSequenceInfo | None,
) -> torch.Tensor:
    """Use one FLA entry for dense batches and immutable packed document plans."""
    # OpSelect imports this adapter during registration; defer its dependency loader.
    from hyper_parallel.components.ops._dependency import import_fla_module  # pylint: disable=import-outside-toplevel
    # FLA is optional and must not be imported for the default eager backend.
    causal_conv1d = import_fla_module("fla.modules.causal_conv1d").causal_conv1d

    if info is None:
        cu_seqlens, cu_seqlens_cpu, chunk_indices = None, None, None
    else:
        plan = info.materialize(inputs.device, 64)
        cu_seqlens, cu_seqlens_cpu = plan.cu_seqlens, plan.cu_seqlens_cpu
        chunk_indices = plan.chunk_indices
    # Contiguous BTD enables the NPU kernel without its strided fallback workspace.
    output, _ = causal_conv1d(
        inputs.contiguous(), weight=weight[:, 0], bias=bias, activation=None, backend="triton",
        cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, chunk_indices=chunk_indices,
    )
    return F.silu(output)


def _validate_fused_inputs(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    info: PackedSequenceInfo | None,
) -> None:
    """Check layouts before a selected backend is allowed to launch kernels."""
    if inputs.ndim != 3 or any(size < 1 for size in inputs.shape):
        raise ValueError("Fused convolution expects nonempty [B,S,C] or packed [1,T,C] inputs.")
    if weight.ndim != 3 or weight.shape[:2] != (inputs.shape[-1], 1):
        raise ValueError("Fused convolution weight must have shape [C,1,W] matching input channels.")
    if bias is not None and bias.shape != (inputs.shape[-1],):
        raise ValueError("Fused convolution bias must have shape [C] matching input channels.")
    if weight.device != inputs.device or (bias is not None and bias.device != inputs.device):
        raise ValueError("Fused convolution input, weight and bias must be on the same device.")
    if info is not None and inputs.shape[:2] != (1, info.length):
        raise ValueError("Packed convolution expects [1,T,C] matching its token interval.")


def fused_causal_conv1d(
    inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, info: PackedSequenceInfo | None,
    *, backend: str,
) -> torch.Tensor:
    """Apply the selected local convolution to tokens including any CP prefix.

    Args:
        inputs: Projected token activations in BSC layout.
        weight: Depthwise filter of shape [C, 1, W].
        bias: Optional channel bias.
        info: Local document boundaries for packed inputs.
        backend: Fused implementation selected by OpSelect.
    """
    _validate_fused_inputs(inputs, weight, bias, info)
    if backend == "triton":
        return _triton_convolution(inputs, weight, bias, info)
    offsets = None if info is None else info.local_offsets
    return _AscendCConvolution.apply(inputs, weight, bias, offsets)


class _PackedConvTap(torch.autograd.Function):
    """Recreate a masked tap in backward instead of retaining its FP32 copy."""

    @staticmethod
    def forward(
        ctx: Any, extended: torch.Tensor, weight: torch.Tensor, valid: torch.Tensor, offset: int, length: int,
    ) -> torch.Tensor:
        """Save shared input storage while preserving the eager product precision.

        Args:
            ctx: Autograd context owning tensors and communication metadata for this invocation.
            extended: Input tokens extended by the predecessor halo.
            weight: Depthwise convolution weights.
            valid: Mask excluding taps that cross document boundaries.
            offset: Start of the local output within the extended input.
            length: Number of local output tokens.
        """
        ctx.save_for_backward(extended, weight, valid)
        ctx.offset, ctx.length = offset, length
        values = extended[:, offset : offset + length].to(weight.dtype)
        values = torch.where(valid[None, :, None], values, 0.0)
        return values * weight[None, None, :]

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None, None]:
        """Rebuild only this tap; differentiable autograd operations retain higher derivatives.

        Args:
            ctx: Autograd context owning tensors and communication metadata for this invocation.
            grad_output: Gradient of the local operator output.
        """
        extended, weight, valid = ctx.saved_tensors
        grad_extended = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_values = grad_output * weight[None, None, :]
            grad_values = torch.where(valid[None, :, None], grad_values, 0.0).to(extended.dtype)
            grad_extended = F.pad(grad_values, (0, 0, ctx.offset, extended.shape[1] - ctx.offset - ctx.length))
        if ctx.needs_input_grad[1]:
            values = extended[:, ctx.offset : ctx.offset + ctx.length].to(weight.dtype)
            values = torch.where(valid[None, :, None], values, 0.0)
            grad_weight = (grad_output * values).sum(dim=(0, 1))
        return grad_extended, grad_weight, None, None, None


def packed_causal_conv1d(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    info: PackedSequenceInfo,
    dilation: int,
) -> torch.Tensor:
    """Apply local causal taps with FP32 accumulation and exact document isolation.

    Args:
        inputs: Packed projected tokens in [1, T, C] layout.
        weight: Depthwise filter with shape [C, 1, W].
        bias: Optional channel bias.
        info: Document boundaries for the local token interval.
        dilation: Distance between consecutive filter taps.
    """
    if inputs.ndim != 3 or inputs.shape[:2] != (1, info.length):
        raise ValueError("Packed convolution expects [1,T,C] matching its token interval.")
    if weight.ndim != 3 or weight.shape[:2] != (inputs.shape[-1], 1):
        raise ValueError("Packed convolution weight must match the local head channels.")
    width = weight.shape[-1]
    # Share the promoted input across taps so their VJPs add in FP32 before
    # the single cast back to the projected token dtype.
    dtype = torch.float32 if inputs.dtype in (torch.bfloat16, torch.float16) else inputs.dtype
    extended = F.pad(inputs.to(dtype), (0, 0, (width - 1) * dilation, 0))
    positions = torch.arange(info.start, info.end, device=inputs.device)
    boundaries = torch.tensor(info.global_offsets, device=inputs.device)
    sample_indices = torch.bucketize(positions, boundaries[1:], right=True)
    starts = boundaries[sample_indices]
    output = torch.zeros_like(inputs, dtype=dtype)
    weights = weight[:, 0].to(dtype)
    for tap in range(width):
        valid = positions - (width - 1 - tap) * dilation >= starts
        output = output + _PackedConvTap.apply(extended, weights[:, tap], valid, tap * dilation, info.length)
    if bias is not None:
        output = output + bias.to(dtype)
    return F.silu(output.to(inputs.dtype))
