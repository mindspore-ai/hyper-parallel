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
"""Weighted SwiGLU and MXFP8 GMM for PanGu's before-FC2 routing contract."""

from importlib import import_module

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from hyper_parallel.components.quantization.ops.npu_mxfp8 import mxfp8_grouped_matmul
from hyper_parallel.components.quantization.tensor import MXFP8Tensor


def _gmm(left, right, counts, layout):
    return mxfp8_grouped_matmul(left, right, layout=layout, group_list=counts,
                               group_type=2 if layout == "TN" else 0, group_list_type=1,
                               output_dtype=torch.bfloat16)


def _operand(data, scales, quantizer, *, column=False):
    return MXFP8Tensor(data.shape, torch.bfloat16, quantizer=quantizer,
                       col_data=data if column else None, col_scale=scales if column else None,
                       row_data=None if column else data, row_scale=None if column else scales)


class _WeightedExperts(torch.autograd.Function):
    """Differentiate router probabilities as well as input and both expert projections."""

    @staticmethod
    def forward(ctx, x, first, second, counts, probs, quantizer, limit):
        """Keep column operands for both weight gradients and recompute the unweighted activation."""
        ctx.quantizer = quantizer
        ctx.limit = limit
        if x.shape[0] == 0:
            ctx.save_for_backward(x, first, second, counts, probs)
            return x.new_empty((0, second.size(1)))
        import_module("cann_ops_nn")
        import_module("omni_training_custom_ops")
        inputs = quantizer.quantize(x.contiguous(), group_list=counts, group_list_type=1, rowwise=True, colwise=True)
        projected = _gmm(inputs, quantizer.quantize_weight(first, colwise=False), counts, "NT")
        row, scale, col, col_scale, _ = torch.ops.cann_ops_nn.swiglu_group_quant_with_dual_axis(
            projected, weight=probs.detach().flatten().float(), group_index=counts.long().cumsum(0),
            dst_type=292, quant_mode=1, clamp_limit=limit, output_origin=False,
        )
        ctx.save_for_backward(projected, first, second, counts, probs,
                              inputs.col_data, inputs.col_scale, col, col_scale)
        return _gmm(_operand(row, scale, quantizer), quantizer.quantize_weight(second, colwise=False), counts, "NT")

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        """Use the PanGu weighted dual-axis backward kernel for dFC1 and dRouter."""
        projected, first, second, counts, probs, *saved = ctx.saved_tensors
        if not saved:
            return (torch.zeros_like(projected), torch.zeros_like(first), torch.zeros_like(second),
                    None, torch.zeros_like(probs), None, None)
        quantizer = ctx.quantizer
        inputs = _operand(*saved[:2], quantizer, column=True)
        activated = _operand(*saved[2:], quantizer, column=True)
        dy = quantizer.quantize(grad.contiguous(), group_list=counts, group_list_type=1, rowwise=True, colwise=True)
        dsecond = _gmm(dy, activated, counts, "TN")
        dact = _gmm(dy, quantizer.quantize_weight(second, rowwise=False), counts, "NN")
        _, _, origin = torch.ops.cann_ops_nn.swiglu_group_quant(
            projected, dst_type=292, quant_mode=5, round_scale=True, clamp_limit=ctx.limit, output_origin=True,
        )
        row, row_scale, col, col_scale, dprobs = torch.ops.custom.npu_pangu_swiglu_backward_group_quant_with_dual_axis(
            dact, projected, weight=probs.detach().flatten().float(), y_origin=origin,
            group_index=counts.long().cumsum(0),
            clamp_limit=ctx.limit, quant_mode=1, dst_type=36,
        )
        dfirst = _gmm(_operand(col, col_scale, quantizer, column=True), inputs, counts, "TN")
        dx = _gmm(_operand(row, row_scale, quantizer), quantizer.quantize_weight(first, rowwise=False), counts, "NN")
        return dx, dfirst, dsecond, None, dprobs.reshape_as(probs).to(probs.dtype), None, None


class WeightedExecutor:
    """GroupedExperts executor for E4M3 data with FP32 routing probabilities."""

    @staticmethod
    def execute(owner, hidden_states: Tensor, gate_up: Tensor, down: Tensor, counts: Tensor,
                routing_weights: Tensor) -> Tensor:
        """Run the weighted fusion on BF16 expert-major slots."""
        if hidden_states.dtype != torch.bfloat16 or routing_weights is None:
            raise ValueError("PanGu fused experts require BF16 slots and before-FC2 routing weights")
        return _WeightedExperts.apply(hidden_states, gate_up, down, counts, routing_weights,
                                      owner.quantizer, owner.config.swiglu_limit)
