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
"""Native W4A8 quantizer for grouped expert training."""

from typing import Optional

import torch

from hyper_parallel.components.quantization.config import (
    GROUPED_NDIM,
    GROUP_LIST_COUNTS,
    GROUP_LIST_OFFSETS,
    MATRIX_NDIM,
    MX_BLOCK_SIZE_32,
    validate_mx_block_size,
)
from hyper_parallel.components.quantization.ops.npu_w4a8 import (
    W4A8NpuOps,
    _get_w4a8_npu_ops,
)
from hyper_parallel.components.quantization.quantizers.base import Quantizer, WeightQuantizationContext, empty_parameter
from hyper_parallel.components.quantization.tensor import (
    QuantizedTensor,
    W4A8Tensor,
)

_ROLE_NAMES = ("activation", "weight")


class W4A8Quantizer(Quantizer):
    """Quantize MXFP4 weights and MXFP8 activations for native GMM."""

    def __init__(
        self,
        block_size: int = MX_BLOCK_SIZE_32,
    ) -> None:
        """Create a block-size-specific native W4A8 quantizer."""

        self.block_size = validate_mx_block_size(block_size)

    @property
    def npu_ops(self) -> W4A8NpuOps:
        """Return the process-local native W4A8 ops adapter."""

        return _get_w4a8_npu_ops()

    @staticmethod
    def _validate_group_list(
        group_list: Optional[torch.Tensor],
        group_list_type: int,
    ) -> None:
        """Validate the grouped activation metadata representation."""
        if group_list_type not in (GROUP_LIST_OFFSETS, GROUP_LIST_COUNTS):
            raise ValueError(
                "W4A8 group_list_type must be 0 or 1, "
                f"but got {group_list_type}."
            )
        if group_list is not None and (
            not isinstance(group_list, torch.Tensor) or group_list.ndim != 1
        ):
            raise ValueError("W4A8 group_list must be a one-dimensional Tensor.")

    @staticmethod
    def _boundaries(
        group_list: Optional[torch.Tensor],
        group_list_type: int,
    ) -> Optional[torch.Tensor]:
        if group_list is None:
            return None
        return (
            group_list
            if group_list_type == GROUP_LIST_OFFSETS
            else torch.cumsum(group_list, dim=0)
        )

    def _quantize_activation(
        self,
        tensor: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
        group_list: Optional[torch.Tensor],
        group_list_type: int,
    ) -> W4A8Tensor:
        """Quantize activations into the native W4A8 directions."""
        row_data = row_scale = col_data = col_scale = None
        boundaries = self._boundaries(group_list, group_list_type)
        if rowwise:
            row_data, row_scale = self.npu_ops.dynamic_mx_quant(
                tensor,
                axis=-1,
                block_size=self.block_size,
                quant_dtype=self.npu_ops.activation_dtype,
            )
        if colwise:
            if boundaries is not None:
                col_data, col_scale = self.npu_ops.grouped_dynamic_mx_quant(
                    tensor,
                    boundaries,
                    block_size=MX_BLOCK_SIZE_32,
                    quant_dtype=self.npu_ops.activation_dtype,
                )
            else:
                col_data, col_scale = self.npu_ops.dynamic_mx_quant(
                    tensor,
                    axis=-2,
                    block_size=self.block_size,
                    quant_dtype=self.npu_ops.activation_dtype,
                )
        return W4A8Tensor(
            shape=tensor.shape,
            dtype=tensor.dtype,
            quantizer=self,
            row_data=row_data,
            row_scale=row_scale,
            col_data=col_data,
            col_scale=col_scale,
            device=tensor.device,
        )

    def _quantize_weight(
        self,
        tensor: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
    ) -> W4A8Tensor:
        """Pack master weights into the native MXFP4 representation."""
        if any(dimension % MX_BLOCK_SIZE_32 for dimension in tensor.shape[1:]):
            raise ValueError(
                "Native MXFP4 weight dimensions must be divisible by 32, "
                f"got shape {tuple(tensor.shape)}."
            )
        row_data = row_scale = col_data = col_scale = None
        if rowwise:
            # Forward NT GMM consumes [E, K/2, O] packed NZ data. Quantizing the
            # live [E, O, K] source along K directly gives that native contract.
            row_data, row_scale = self.npu_ops.pack_mxfp4_weight(
                tensor.contiguous(),
                block_size=MX_BLOCK_SIZE_32,
            )
        if colwise:
            # Dgrad NN GMM uses the opposite matrix direction, so its FP4 scales
            # are generated from the transposed [E, K, O] orientation.
            col_data, col_scale = self.npu_ops.pack_mxfp4_weight(
                tensor.transpose(-2, -1).contiguous(),
                block_size=MX_BLOCK_SIZE_32,
            )
        return W4A8Tensor(
            shape=tensor.shape,
            dtype=tensor.dtype,
            quantizer=self,
            row_data=row_data,
            row_scale=row_scale,
            col_data=col_data,
            col_scale=col_scale,
            device=tensor.device,
        )

    def quantize(
        self,
        tensor: torch.Tensor,
        *,
        rowwise: bool = False,
        colwise: bool = False,
        group_list: Optional[torch.Tensor] = None,
        group_list_type: int = GROUP_LIST_OFFSETS,
        role: str = "activation",
    ) -> W4A8Tensor:
        """Quantize an activation or target-layout expert weight.

        Args:
            tensor: High-precision source tensor.
            rowwise: Keep the forward representation.
            colwise: Keep the representation required by backward.
            group_list: Optional cumulative expert boundaries or token counts.
            group_list_type: ``0`` for boundaries and ``1`` for token counts.
            role: ``"weight"`` quantizes a 3D MXFP4 expert weight with no
                grouping; ``"activation"`` quantizes a 2D activation with
                optional grouped boundaries.
        """

        if not isinstance(tensor, torch.Tensor) or isinstance(tensor, QuantizedTensor):
            raise TypeError("W4A8Quantizer expects a high-precision torch.Tensor.")
        if not rowwise and not colwise:
            raise ValueError("W4A8Quantizer requires rowwise=True or colwise=True.")
        if role not in _ROLE_NAMES:
            raise ValueError(f"Unsupported W4A8 quantization role {role!r}.")
        self._validate_group_list(group_list, group_list_type)
        if role == "weight":
            if tensor.ndim != GROUPED_NDIM:
                raise ValueError(
                    "Native W4A8 weights must be three-dimensional, "
                    f"got shape {tuple(tensor.shape)}."
                )
            if group_list is not None:
                raise ValueError("W4A8 weight quantization does not accept group_list.")
            return self._quantize_weight(
                tensor,
                rowwise=rowwise,
                colwise=colwise,
            )
        if tensor.ndim != MATRIX_NDIM:
            raise ValueError(
                "Native W4A8 activations must be two-dimensional, "
                f"got shape {tuple(tensor.shape)}."
            )
        return self._quantize_activation(
            tensor,
            rowwise=rowwise,
            colwise=colwise,
            group_list=group_list,
            group_list_type=group_list_type,
        )

    def quantize_activation(
        self,
        tensor: torch.Tensor,
        *,
        rowwise: bool = False,
        colwise: bool = False,
        group_list: Optional[torch.Tensor] = None,
        group_list_type: int = GROUP_LIST_OFFSETS,
    ) -> W4A8Tensor:
        """Quantize an MXFP8 activation representation."""

        return self.quantize(
            tensor,
            rowwise=rowwise,
            colwise=colwise,
            group_list=group_list,
            group_list_type=group_list_type,
            role="activation",
        )

    def validate_parameter_layout(self, context: WeightQuantizationContext) -> None:
        """Require expert-axis sharding with complete packed matrices.

        Args:
            context: FSDP weight shape, shard geometry and process group.
        """
        super().validate_parameter_layout(context)
        if len(context.shape) != GROUPED_NDIM:
            raise ValueError("Native W4A8 persistent weights require 3D expert matrices")

    def quantize_parameter(
        self, tensor: torch.Tensor, *, context: Optional[WeightQuantizationContext] = None,
    ) -> W4A8Tensor:
        """Prepare packed ND payloads for FSDP after updating floating weights.

        Args:
            tensor: Valid BF16 [E,O,K] optimizer shard.
            context: Validated FSDP geometry.
        """
        del context
        if tensor.numel() == 0:
            return empty_parameter(W4A8Tensor, tensor, self, data_dtype=torch.int8)
        row_data, row_scale = self.npu_ops.pack_mxfp4_weight(tensor, to_nz=False)
        col_data, col_scale = self.npu_ops.pack_mxfp4_weight(tensor.transpose(-2, -1).contiguous(), to_nz=False)
        return W4A8Tensor(
            tensor.shape, tensor.dtype, quantizer=self,
            row_data=row_data, row_scale=row_scale, col_data=col_data, col_scale=col_scale,
        )


__all__ = [
    "W4A8Quantizer",
]
