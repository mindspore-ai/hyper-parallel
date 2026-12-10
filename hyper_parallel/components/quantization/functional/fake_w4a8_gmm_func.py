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
"""Fake-QAT W4A8 strategy for the shared grouped-linear lifecycle."""

import torch

from hyper_parallel.components.quantization.config import (
    GROUP_LIST_COUNTS,
    GROUP_LIST_OFFSETS,
    MX_BLOCK_SIZE_32,
)
from hyper_parallel.components.quantization.functional.base_gmm_func import GroupedLinear
from hyper_parallel.components.quantization.quantizers.fake_w4a8 import FakeW4A8Quantizer
from hyper_parallel.components.quantization.tensor import MXFP8Tensor


class FakeW4A8GroupedLinear(GroupedLinear):
    """Use fake MXFP4 weights with the ordinary MXFP8 GMM contract.

    The common flow owns the three autograd phases. This strategy declares its
    forward weight view and provides the two backward quantizers:

    * ``NN`` output and ``NT`` input-gradient (dA) use ``npu_dynamic_mx_quant``;
    * ``TN`` weight-gradient (dX) uses grouped dynamic quantization for block32.
    """

    FORMAT_NAME = "Fake W4A8"

    def __init__(self, block_size: int = MX_BLOCK_SIZE_32) -> None:
        """Create a fake-W4A8 grouped strategy for one MX block size."""
        self.quantizer = FakeW4A8Quantizer(block_size)
        self.block_size = self.quantizer.block_size

    def normalize_group_list(
        self,
        group_list: torch.Tensor,
        group_list_type: int,
    ) -> tuple[torch.Tensor, int]:
        """Return cumulative offsets/type 0 for fake-W4A8 grouped matmul.

        Router output is normally per-expert counts (type 1); convert those
        counts once and pass existing cumulative offsets (type 0) through.
        The fake-W4A8 NPU adapter also invokes grouped matmul with type 0.
        """
        if group_list_type == GROUP_LIST_COUNTS:
            return torch.cumsum(group_list, dim=0), GROUP_LIST_OFFSETS
        return group_list, GROUP_LIST_OFFSETS

    def output_features(self, weight: torch.Tensor) -> int:
        """Return the output width ``O`` from the live ``[E, O, K]`` weight."""
        return weight.shape[-2]

    @property
    def weight_forward_is_rowwise(self) -> bool:
        """Use the row-wise ``[E, O, K]`` weight view in the forward NT GMM."""
        return True

    def quantize_input(
        self,
        inputs: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
        group_list: torch.Tensor,
        group_list_type: int,
    ) -> MXFP8Tensor:
        """Quantize routed input activations in the requested directions."""
        return self.quantizer.quantize_activation(
            inputs,
            rowwise=rowwise,
            colwise=colwise,
            group_list=group_list,
            group_list_type=group_list_type,
        )

    def quantize_weight(
        self,
        weight: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
    ) -> MXFP8Tensor:
        """Select optimizer-maintained fake-W4A8 weight buffers.

        Args:
            weight: Persistent computation weight in model parameter orientation.
            rowwise: Include the row-wise computation representation.
            colwise: Include the column-wise computation representation.
        """
        return self.quantizer.quantize_weight(
            weight,
            rowwise=rowwise,
            colwise=colwise,
        )

    def quantize_grad_output(
        self,
        grad_output: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
        group_list: torch.Tensor,
        group_list_type: int,
    ) -> MXFP8Tensor:
        """Quantize routed output gradients in the requested directions."""
        return self.quantizer.quantize_activation(
            grad_output,
            rowwise=rowwise,
            colwise=colwise,
            group_list=group_list,
            group_list_type=group_list_type,
        )

    @staticmethod
    def _select_operands(left, right, layout: str):
        """Select directional data and scales for one GMM layout."""
        if layout == "NN":
            left_data, left_scale = left.row_data, left.row_scale
            right_data, right_scale = right.col_data, right.col_scale
        elif layout == "NT":
            left_data, left_scale = left.row_data, left.row_scale
            right_data = right.row_data.transpose(-1, -2)
            right_scale = right.row_scale.transpose(-3, -2)
        elif layout == "TN":
            left_data = left.col_data.transpose(0, 1)
            left_scale = left.col_scale.transpose(0, 1)
            right_data, right_scale = right.col_data, right.col_scale
        else:
            raise ValueError(
                f"Unsupported fake W4A8 GMM layout {layout!r}; expected NN, NT, or TN."
            )
        if any(value is None for value in (left_data, left_scale, right_data, right_scale)):
            raise ValueError(
                f"Fake W4A8 GMM layout {layout!r} requires both directional operands."
            )
        return left_data, left_scale, right_data, right_scale

    def grouped_matmul(
        self,
        left: MXFP8Tensor,
        right: MXFP8Tensor,
        *,
        layout: str,
        group_list: torch.Tensor,
        group_type: int,
        group_list_type: int,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Execute fake-W4A8 grouped matmul for NN, NT, or TN layout."""
        del group_list_type
        left_data, left_scale, right_data, right_scale = self._select_operands(
            left, right, layout
        )
        return self.quantizer.npu_ops.grouped_matmul(
            left_data,
            right_data,
            right_scale,
            left_scale=left_scale,
            group_list=group_list,
            group_type=group_type,
            block_size=self.block_size,
            output_dtype=output_dtype,
        )


__all__ = ["FakeW4A8GroupedLinear"]
