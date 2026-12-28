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
"""A5 PanGu recipes with MXFP8 activations and model-oriented weights."""

from importlib import import_module

import torch
from torch import Tensor, nn

from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.linear.linear import LowPrecisionLinear
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.quantizers.base import WeightQuantizationContext
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.components.quantization.tensor import MXFP8Tensor, QuantizedTensor
from hyper_parallel.models.pangu_vl.fused_experts import WeightedExecutor


class PanguQuantizer(MXFP8Quantizer):
    """Support floating master weights for eager validation and persistent quantized weights."""

    def __init__(self, recipe: str) -> None:
        super().__init__()
        if recipe not in ("fp8_block_2d", "mxfp8"):
            raise ValueError(f"Unsupported PanGu FP8 recipe {recipe}")
        self.recipe = recipe

    def quantize_weight(self, tensor: Tensor, *, rowwise: bool = True, colwise: bool = True) -> MXFP8Tensor:
        """Keep already prepared weights in their stored format."""
        if isinstance(tensor, QuantizedTensor):
            return super().quantize_weight(tensor, rowwise=rowwise, colwise=colwise)
        return self.quantize_parameter(tensor).directional_view(rowwise=rowwise, colwise=colwise)

    @torch.no_grad()
    def quantize_parameter(
        self, tensor: Tensor, *, context: WeightQuantizationContext | None = None,
    ) -> MXFP8Tensor:
        """Reuse one E4M3 data buffer for both directions of a 32x32 block weight."""
        if self.recipe == "mxfp8" or tensor.numel() == 0:
            return super().quantize_parameter(tensor, context=context)
        if tensor.dtype != torch.bfloat16 or any(dim % 32 for dim in tensor.shape[-2:]):
            raise ValueError("PanGu FP8 block weights require BF16 and 32-aligned matrix dimensions")
        import_module("omni_training_custom_ops")
        data, rows, columns = torch.ops.custom.npu_pangu_dynamic_block_mx_quant(
            tensor.contiguous(), round_mode="rint", dst_type=self.quant_dtype, scale_alg=1,
        )
        data = data.view(self.quant_dtype)
        return MXFP8Tensor(shape=tensor.shape, dtype=tensor.dtype, quantizer=self, device=tensor.device,
                           row_data=data, row_scale=rows, col_data=data, col_scale=columns)


def apply_precision(model: nn.Module, recipe: str, context=None) -> None:
    """Replace decoder attention, dense, shared and routed projections before parallel binding."""
    if recipe not in ("mxfp8", "fp8_block_2d", "fp8_block_2d_fused"):
        raise ValueError(f"Unsupported PanGu FP8 recipe {recipe}")
    quantizer = PanguQuantizer(recipe.removesuffix("_fused"))
    for block in model.layers:
        for root in (block.self_attn, block.mlp.shared if block.routed else block.mlp):
            for name, module in list(root.named_children()):
                # The reference linear_qkv packs the down projections. CLA has
                # a separate BF16 local KV path. All up projections stay BF16.
                if root is block.self_attn and not (
                    name in ("q_down", "out") or (name == "kv_down" and root.source is None)
                ):
                    continue
                if not isinstance(module, nn.Linear):
                    continue
                if any(dim % 32 for dim in module.weight.shape):
                    raise ValueError(f"Unaligned FP8 target {name} with shape {tuple(module.weight.shape)}")
                setattr(root, name, LowPrecisionLinear.from_linear(
                    module, strategy=MXFP8LinearStrategy(quantizer),
                ))
        if block.routed and model.config.megakernel:
            block.mlp.experts.enable_mxfp8(quantizer)
        elif block.routed:
            experts = GroupedExperts(module=block.mlp.experts, use_mxfp8=True, context=context)
            experts.quantizer = quantizer
            if recipe.endswith("_fused"):
                experts.executor = WeightedExecutor()
            block.mlp.experts = experts
