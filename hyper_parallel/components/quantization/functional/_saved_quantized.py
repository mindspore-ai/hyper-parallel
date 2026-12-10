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
"""Save activation payloads through autograd hooks and retain live weight references."""

from typing import Optional

import torch

from hyper_parallel.components.quantization.tensor.quantized_tensor import QuantizedTensor


def save_weight_references(ctx: torch.autograd.function.FunctionCtx, *weights: QuantizedTensor) -> None:
    """Retain stable weight sources, without retaining gathered physical payloads.

    Args:
        ctx: Autograd context receiving the weight references.
        weights: Original computation views, before selecting directional buffers.
    """
    ctx.weight_refs = weights


def restore_weight_references(ctx: torch.autograd.function.FunctionCtx) -> tuple[QuantizedTensor, ...]:
    """Read the current FSDP payloads through the original computation views.

    Args:
        ctx: Autograd context populated by save_weight_references.
    """
    return tuple(weight.current_weight() for weight in ctx.weight_refs)


def save_quantized_operands(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: Optional[QuantizedTensor],
    weight: Optional[QuantizedTensor],
    group_list: Optional[torch.Tensor] = None,
) -> None:
    """Save activation payloads through hooks and retain stable weight references.

    Args:
        ctx: Context for one Dense or grouped projection.
        inputs: Input operand needed for the weight gradient, or None.
        weight: Stable original weight view, or None when no weight is used.
        group_list: Group boundaries or counts for grouped projections.
    """
    save_weight_references(ctx, *(() if weight is None else (weight,)))
    if inputs is None:
        ctx.quantized_metadata = None
        ctx.save_for_backward(group_list)
    else:
        ctx.quantized_metadata = (type(inputs), tuple(inputs.shape), inputs.dtype, inputs.quantizer)
        ctx.save_for_backward(group_list, inputs.row_data, inputs.row_scale, inputs.col_data, inputs.col_scale)


def restore_quantized_operands(
    ctx: torch.autograd.function.FunctionCtx,
) -> tuple[Optional[torch.Tensor], Optional[QuantizedTensor], Optional[QuantizedTensor]]:
    """Rebuild wrappers from tensors restored by autograd, without requantization.

    Args:
        ctx: Context populated by save_quantized_operands.

    Returns:
        Grouping tensor, input operand and weight operand, in that order.
    """
    tensors = ctx.saved_tensors
    inputs = None
    if ctx.quantized_metadata is not None:
        tensor_type, shape, dtype, quantizer = ctx.quantized_metadata
        row_data, row_scale, col_data, col_scale = tensors[1:]
        inputs = tensor_type(
            shape, dtype, quantizer=quantizer,
            row_data=row_data, row_scale=row_scale, col_data=col_data, col_scale=col_scale,
        )
    weights = restore_weight_references(ctx)
    return tensors[0], inputs, weights[0] if weights else None
