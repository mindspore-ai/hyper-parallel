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
"""Fused SwiGLU/quantization within one grouped-expert autograd boundary."""

from typing import TYPE_CHECKING, Optional

import torch
from torch.autograd.function import once_differentiable

from hyper_parallel.components.quantization.ops.npu_mxfp8 import mxfp8_grouped_matmul
from hyper_parallel.components.quantization.tensor import MXFP8Tensor
from hyper_parallel.components.quantization.functional._saved_quantized import (
    save_weight_references, restore_weight_references,
)

if TYPE_CHECKING:
    from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer


def _save_operands(ctx, counts, projected, operands):
    """Expose only needed physical tensors to saved-tensor hooks, never carrier wrappers."""
    metadata = []
    buffers = []
    for operand in operands:
        if operand is None:
            metadata.append(None)
            buffers.extend((None,) * 4)
        else:
            metadata.append((tuple(operand.shape), operand.dtype, operand.quantizer))
            buffers.extend((operand.row_data, operand.row_scale, operand.col_data, operand.col_scale))
    ctx.operand_metadata = tuple(metadata)
    ctx.save_for_backward(counts, projected, *buffers)


def _restore_operands(ctx):
    """Use the same physical-buffer reconstruction as the upstream Dense/GMM path."""
    counts, projected, *buffers = ctx.saved_tensors
    operands = []
    for index, meta in enumerate(ctx.operand_metadata):
        if meta is None:
            operands.append(None)
            continue
        shape, dtype, quantizer = meta
        row, row_scale, col, col_scale = buffers[4 * index:4 * index + 4]
        operands.append(MXFP8Tensor(shape, dtype, quantizer=quantizer, row_data=row,
                                   row_scale=row_scale, col_data=col, col_scale=col_scale))
    return counts, projected, operands


def _fused_quant(projected, quantizer, counts, gradient=None, clamp_limit=None):
    """Keep prequantized operands internal to this Function's GMM calls."""
    options = {
        "quant_dtype": quantizer.quant_dtype,
        "group_index": counts.cumsum(0).to(torch.int64),
        "clamp_limit": clamp_limit,
    }
    if gradient is None:
        buffers = quantizer.npu_ops.swiglu_mx_quant_dual_axis(projected, **options)
        shape = (projected.shape[0], projected.shape[1] // 2)
    else:
        buffers = quantizer.npu_ops.swiglu_backward_mx_quant_dual_axis(
            projected, gradient.contiguous(), **options)
        shape = projected.shape
    row, row_scale, col, col_scale = buffers
    return MXFP8Tensor(shape, projected.dtype, quantizer=quantizer,
                       row_data=row, row_scale=row_scale, col_data=col, col_scale=col_scale)


def _gmm(left, right, counts, dtype, layout="NT"):
    """Use the existing MXFP8 adapter and count-based expert partitioning."""
    return mxfp8_grouped_matmul(left, right, layout=layout, group_list=counts,
                               group_type=2 if layout == "TN" else 0,
                               group_list_type=1, output_dtype=dtype)


class _FusedGroupedSwiGLU(torch.autograd.Function):
    """Own both GMMs and fusion directly on canonical [E, O, K] weights without physical transpose copies."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx, inputs: torch.Tensor,
        gate_up: torch.Tensor, down: torch.Tensor, counts: torch.Tensor, quantizer: "MXFP8Quantizer",
        clamp_limit: Optional[float],
    ) -> torch.Tensor:
        """Use persistent [E, O, K] weights for NT MXFP8 GMMs and save backward activations.

        Args:
            ctx: Autograd save context.
            inputs: Expert-major token matrix ``[R, H]``.
            gate_up: Canonical packed gate/up weights ``[E, 2I, H]``.
            down: Canonical down weights ``[E, H, I]``.
            counts: Per-expert token counts ``[E]``.
            quantizer: MXFP8 quantizer.
            clamp_limit: Optional positive clipping limit for DeepSeek experts.
        """
        ctx.shapes = (inputs.shape, gate_up.shape, down.shape)
        ctx.dtype, ctx.device, ctx.quantizer = inputs.dtype, inputs.device, quantizer
        ctx.clamp_limit = clamp_limit
        save_weight_references(ctx, gate_up, down)
        if inputs.shape[0] == 0:
            ctx.save_for_backward()
            return inputs.new_empty((0, down.shape[1]))
        needs_input = inputs.requires_grad
        needs_gate = gate_up.requires_grad
        needs_down = down.requires_grad
        needs_swiglu_bwd = needs_input or needs_gate

        input_q = quantizer.quantize(
            inputs.contiguous(), group_list=counts if needs_gate else None, group_list_type=1,
            rowwise=True, colwise=needs_gate,
        )
        gate_up_q = quantizer.quantize_weight(gate_up, rowwise=True, colwise=False)
        projected = _gmm(input_q, gate_up_q, counts, inputs.dtype, "NT")
        input_q.update_usage(rowwise=False, colwise=needs_gate)

        activated_q = _fused_quant(projected, quantizer, counts, clamp_limit=clamp_limit)
        down_q = quantizer.quantize_weight(down, rowwise=True, colwise=False)
        output = _gmm(activated_q, down_q, counts, inputs.dtype, "NT")
        activated_q.update_usage(rowwise=False, colwise=needs_down)

        _save_operands(
            ctx,
            counts,
            projected if needs_swiglu_bwd else None,
            (
                input_q if needs_gate else None,
                activated_q if needs_down else None,
            ),
        )
        return output

    @staticmethod
    @once_differentiable
    def backward(
        ctx: torch.autograd.function.FunctionCtx, gradient: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], None, None, None]:
        """Fuse SwiGLU derivative/quantization and emit contiguous [E, O, K] weight gradients directly.

        Args:
            ctx: Saved forward context.
            gradient: Output gradient ``[R, H]``.
        """
        needs_input, needs_gate, needs_down = ctx.needs_input_grad[:3]
        if ctx.shapes[0][0] == 0:
            grads = [torch.zeros(shape, device=ctx.device, dtype=ctx.dtype) if needed else None
                     for shape, needed in zip(ctx.shapes, (needs_input, needs_gate, needs_down))]
            return *grads, None, None, None
        if not (needs_input or needs_gate or needs_down):
            return None, None, None, None, None, None
        counts, projected, (input_q, activated_q) = _restore_operands(ctx)
        gate_up, down = restore_weight_references(ctx)
        gate_up_q = ctx.quantizer.quantize_weight(gate_up, rowwise=False, colwise=True) if needs_input else None
        down_q = ctx.quantizer.quantize_weight(down, rowwise=False, colwise=True) if needs_input or needs_gate else None
        grad_q = ctx.quantizer.quantize(
            gradient.contiguous(), group_list=counts if needs_down else None, group_list_type=1,
            rowwise=needs_input or needs_gate, colwise=needs_down,
        )
        grad_down = _gmm(grad_q, activated_q, counts, ctx.dtype, "TN") if needs_down else None
        grad_input = grad_gate = None
        if needs_input or needs_gate:
            grad_activated = _gmm(grad_q, down_q, counts, ctx.dtype, "NN")
            grad_projected_q = _fused_quant(projected, ctx.quantizer, counts, grad_activated, ctx.clamp_limit)
            if needs_input:
                grad_input = _gmm(grad_projected_q, gate_up_q, counts, ctx.dtype, "NN")
            if needs_gate:
                grad_gate = _gmm(grad_projected_q, input_q, counts, ctx.dtype, "TN")
        return grad_input, grad_gate, grad_down, None, None, None


def fused_grouped_swiglu(
    inputs: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor,
    counts: torch.Tensor, quantizer: "MXFP8Quantizer",
    *, clamp_limit: Optional[float] = None,
) -> torch.Tensor:
    """Compute expert-major outputs with canonical HuggingFace [E, 2I, H] / [E, H, I] weights.

    Args:
        inputs: BF16/FP16 expert-major token matrix ``[R, H]``.
        gate_up: Canonical packed gate/up weights ``[E, 2I, H]``.
        down: Canonical down weights ``[E, H, I]``.
        counts: Per-local-expert token counts, including zero-token experts.
        quantizer: MXFP8 recipe with both fused NPU kernels available.
        clamp_limit: Optional positive clipping limit for gate and up projections.

    Returns:
        Ordinary BF16/FP16 outputs before outer routing weights are applied.
    """
    if inputs.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Fused MXFP8 SwiGLU requires BF16 or FP16 inputs")
    if gate_up.dtype != inputs.dtype or down.dtype != inputs.dtype:
        raise ValueError("Fused MXFP8 SwiGLU requires matching input and weight dtypes")
    if inputs.ndim != 2 or gate_up.ndim != 3 or down.ndim != 3:
        raise ValueError("Fused MXFP8 SwiGLU requires 2D inputs and 3D expert weights")
    if (gate_up.shape[0] != down.shape[0] or gate_up.shape[2] != inputs.shape[1]
            or gate_up.shape[1] != 2 * down.shape[2] or down.shape[1] != inputs.shape[1]):
        raise ValueError("Fused MXFP8 SwiGLU weight dimensions do not match inputs")
    if counts.ndim != 1 or counts.numel() != gate_up.shape[0] or counts.dtype not in (torch.int32, torch.int64):
        raise ValueError("Fused MXFP8 SwiGLU requires one integer count per expert")
    return _FusedGroupedSwiGLU.apply(inputs, gate_up, down, counts, quantizer, clamp_limit)
