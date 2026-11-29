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
"""CPU doubles for MXFP8 geometry and native-kernel boundaries (worker-side only)."""

from typing import Any, Optional

import torch
from torch import nn

from hyper_parallel.components.quantization.functional.base_linear_func import _LinearFunction
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.functional.mxfp8_projection import mxfp8_projection
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.components.quantization.tensor.mxfp8_tensor import MXFP8Tensor


class CPUQuantOps:
    """Model physical geometry on CPU; native MXFP8 numerical coverage belongs to ST."""

    def __init__(self) -> None:
        """Record valid native quantizer inputs for data-flow assertions."""
        self.inputs = []

    def dynamic_mx_quant_dual_axis(
        self, tensor: torch.Tensor, *, quant_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return deterministic directional payloads with native paired-scale geometry.

        Args:
            tensor: Valid nonempty BF16 input.
            quant_dtype: Requested native payload dtype, unused by this double.
        """
        del quant_dtype
        if tensor.dtype != torch.bfloat16 or tensor.numel() == 0:
            raise AssertionError("The native quantizer must only receive valid BF16 weights")
        self.inputs.append(tensor.clone())
        shapes = MXFP8Tensor.physical_shapes(tensor.shape)
        return (tensor.float().clone(), torch.ones(shapes[1], dtype=torch.uint8),
                tensor.float().clone(), torch.ones(shapes[3], dtype=torch.uint8))

    def dynamic_mx_quant(self, tensor: torch.Tensor, *, axis: int,
                         quant_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Select one deterministic quantization direction.

        Args:
            tensor: Floating input.
            axis: Quantization axis.
            quant_dtype: Requested native payload dtype.
        """
        result = self.dynamic_mx_quant_dual_axis(tensor, quant_dtype=quant_dtype)
        return result[:2] if axis == -1 else result[2:]

    def grouped_dynamic_mx_quant(self, tensor: torch.Tensor, group_list: torch.Tensor,
                                 *, quant_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace the native grouped activation quantizer without emulating accuracy.

        Args:
            tensor: Floating activation matrix.
            group_list: Native expert offsets, unused by the numerical double.
            quant_dtype: Requested native payload dtype.
        """
        del group_list
        return self.dynamic_mx_quant(tensor, axis=-2, quant_dtype=quant_dtype)

    @staticmethod
    def quant_grouped_matmul(left: torch.Tensor, right: torch.Tensor, scale: torch.Tensor,
                            *, group_list: torch.Tensor, group_type: int, group_list_type: int,
                            output_dtype: torch.dtype, **kwargs: Any) -> torch.Tensor:
        """Compute the grouped reference product after production operand selection.

        Args:
            left: Selected left data.
            right: Selected right data.
            scale: Quantization scales, unused by the numerical double.
            group_list: Expert token boundaries or counts.
            group_type: Split the M axis or contracting axis.
            group_list_type: Select offsets or counts.
            output_dtype: Floating result dtype.
            **kwargs: Other native-kernel options, unused by the double.
        """
        del scale, kwargs
        counts = group_list if group_list_type else torch.diff(group_list, prepend=group_list.new_zeros(1))
        if group_type == 0:
            output = torch.cat([inputs.float() @ weight.float()
                                for inputs, weight in zip(left.split(counts.tolist()), right)])
        else:
            output = torch.stack([inputs.float() @ gradient.float() for inputs, gradient in zip(
                left.split(counts.tolist(), dim=1), right.split(counts.tolist()))])
        return output.to(output_dtype)


class MXFP8WeightModule(nn.Module):
    """Use the same parameter-spec contract as native grouped-expert modules."""

    def __init__(self, dtype: torch.dtype, shape: tuple[int, ...] = (128, 64)) -> None:
        """Construct a deterministic weight and injected quantizer."""
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(-1, 1, torch.Size(shape).numel()).reshape(shape).to(dtype))
        self.quantizer = MXFP8Quantizer(npu_ops=CPUQuantOps())

    def mxfp8_parameter_specs(self) -> tuple[tuple[str, MXFP8Quantizer], ...]:
        """Select the weight using the native expert-module contract."""
        return (("weight", self.quantizer),)

    def forward(self, inputs: torch.Tensor, counts: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Use the production custom-autograd flow with only the native kernels replaced.

        Args:
            inputs: Floating activation matrix.
            counts: Per-expert counts for a grouped projection, or None for dense.
        """
        weight = self.weight.to_local() if hasattr(self.weight, "to_local") else self.weight
        if counts is not None:
            return mxfp8_projection(inputs, weight.transpose(-2, -1), counts, self.quantizer)
        return _LinearFunction.apply(inputs, weight, MXFP8LinearStrategy(self.quantizer))


def cpu_mxfp8_matmul(
    left: MXFP8Tensor, right: MXFP8Tensor, *, layout: str, output_dtype: torch.dtype,
) -> torch.Tensor:
    """Replace only the native matrix kernel while retaining its layout semantics.

    Args:
        left: Quantized left operand.
        right: Quantized right operand.
        layout: Transposition flags for both operands.
        output_dtype: Floating result dtype.
    """
    a = left.row_data if left.row_data is not None else left.col_data
    b = right.row_data if right.row_data is not None else right.col_data
    if layout[0] == "T":
        a = a.transpose(-2, -1)
    if layout[1] == "T":
        b = b.transpose(-2, -1)
    return (a @ b).to(output_dtype)
