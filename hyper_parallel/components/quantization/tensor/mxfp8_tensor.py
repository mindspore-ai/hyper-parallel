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
"""MXFP8 directional storage and logical Tensor wrapper."""

from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional, Sequence

import torch

from hyper_parallel.components.quantization.config import MX_SCALE_SLOTS, MX_SCALE_TILE
from hyper_parallel.components.quantization.tensor.base import (
    QuantizedTensorStorage,
)
from hyper_parallel.components.quantization.tensor.quantized_tensor import (
    QuantizedTensor,
)

if TYPE_CHECKING:
    from hyper_parallel.core.fully_shard.tensor_extension import FSDPGatherContext
    from hyper_parallel.components.quantization.quantizers.mxfp8 import (
        MXFP8Quantizer,
    )


class MXFP8TensorStorage(QuantizedTensorStorage):
    """Store row-wise and column-wise MXFP8 data with paired scales."""

    def __init__(
        self,
        shape: Iterable[int],
        dtype: torch.dtype,
        *,
        quantizer: "MXFP8Quantizer",
        row_data: Optional[torch.Tensor] = None,
        row_scale: Optional[torch.Tensor] = None,
        col_data: Optional[torch.Tensor] = None,
        col_scale: Optional[torch.Tensor] = None,
    ) -> None:
        """Initialize one typed MXFP8 representation."""

        self._validate_pair("row", row_data, row_scale)
        self._validate_pair("column", col_data, col_scale)
        if row_data is None and col_data is None:
            raise ValueError(
                "MXFP8TensorStorage requires a row-wise or column-wise "
                "representation."
            )
        if not isinstance(self, torch.Tensor):
            self.shape = tuple(shape)
            self.dtype = dtype
        self.quantizer = quantizer
        self.row_data = row_data
        self.row_scale = row_scale
        self.col_data = col_data
        self.col_scale = col_scale

    @staticmethod
    def _validate_pair(
        direction: str,
        data: Optional[torch.Tensor],
        scale: Optional[torch.Tensor],
    ) -> None:
        if (data is None) != (scale is None):
            raise ValueError(
                f"MXFP8 {direction}-wise data and scale must either both be "
                "present or both be absent."
            )

    def update_usage(self, rowwise: bool = True, colwise: bool = True) -> None:
        """Release directional data that subsequent computation will not use."""

        if not rowwise:
            self.row_data = None
            self.row_scale = None
        if not colwise:
            self.col_data = None
            self.col_scale = None

    def is_rowwise(self) -> bool:
        """Return whether row-wise data and scale are available."""

        return self.row_data is not None and self.row_scale is not None

    def is_colwise(self) -> bool:
        """Return whether column-wise data and scale are available."""

        return self.col_data is not None and self.col_scale is not None

    def get_metadata(self) -> dict[str, Any]:
        """Return directional storage and quantizer metadata."""

        return {
            "row_data": self.row_data,
            "row_scale": self.row_scale,
            "col_data": self.col_data,
            "col_scale": self.col_scale,
            "quantizer": self.quantizer,
        }


class MXFP8Tensor(MXFP8TensorStorage, QuantizedTensor):
    """Expose MXFP8 storage as a logical Tensor with the original dtype."""

    _hp_fsdp_extension = True

    def directional_view(self, *, rowwise: bool, colwise: bool) -> "MXFP8Tensor":
        """Return a disposable compute view without copying persistent storage.

        Args:
            rowwise: Retain the row-wise representation.
            colwise: Retain the column-wise representation.
        """
        if (rowwise and not self.is_rowwise()) or (colwise and not self.is_colwise()):
            raise ValueError("The gathered MXFP8 weight is missing a required direction")
        return type(self)(
            self.shape, self.dtype, quantizer=self.quantizer,
            row_data=self.row_data if rowwise else None,
            row_scale=self.row_scale if rowwise else None,
            col_data=self.col_data if colwise else None,
            col_scale=self.col_scale if colwise else None,
        )

    def fsdp_pre_all_gather(
        self, context: "FSDPGatherContext",
    ) -> tuple[tuple[torch.Tensor, ...], tuple]:
        """Expose padded physical payloads and their reconstruction geometry.

        Args:
            context: Logical FSDP shard geometry.
        """
        if context.shard_dim != 0:
            raise ValueError(f"{context.param_fqn}: MXFP8 FSDP currently requires Shard(0)")
        payloads = (self.row_data, self.row_scale, self.col_data, self.col_scale)
        if any(value is None for value in payloads):
            raise ValueError("Persistent MXFP8 parameters require both data/scale directions")
        padded_shapes = self.physical_shapes(context.padded_shard_shape)
        full_shapes = self.physical_shapes(context.shape)
        inputs = []
        for value, shape in zip(payloads, padded_shapes):
            if tuple(value.shape) == shape:
                inputs.append(value.contiguous().view(-1))
            else:
                padded = value.new_zeros(shape)
                padded[:value.shape[0]].copy_(value)
                inputs.append(padded.view(-1))
        return tuple(inputs), (padded_shapes, full_shapes, context.shape)

    def fsdp_post_all_gather(
        self, outputs: Sequence[torch.Tensor], metadata: tuple, *, out: Optional["MXFP8Tensor"] = None,
    ) -> "MXFP8Tensor":
        """Reconstruct a stable logical tensor from four gathered payloads.

        Args:
            outputs: Gathered physical tensors in row-data/scale, col-data/scale order.
            metadata: Geometry returned by pre-all-gather.
            out: Existing logical tensor whose identity must be retained.
        """
        if len(outputs) != 4:
            raise ValueError("MXFP8 all-gather requires four physical outputs")
        padded_shapes, full_shapes, shape = metadata
        values = [
            value.view(-1, *padded[1:])[:full[0]].view(full)
            for value, padded, full in zip(outputs, padded_shapes, full_shapes)
        ]
        if out is None:
            return type(self)(
                shape, self.dtype, quantizer=self.quantizer,
                row_data=values[0], row_scale=values[1], col_data=values[2], col_scale=values[3],
            )
        if tuple(out.shape) != tuple(shape):
            raise ValueError("MXFP8 gathered parameter shape changed")
        out.row_data, out.row_scale, out.col_data, out.col_scale = values
        return out

    @staticmethod
    def physical_shapes(shape: Sequence[int]) -> tuple[tuple[int, ...], ...]:
        """Return native dual-axis data and paired-scale shapes.

        Args:
            shape: Logical two- or three-dimensional weight shape.
        """
        if len(shape) not in (2, 3):
            raise ValueError("MXFP8 FSDP weights must be matrices or batched matrices")
        prefix, rows, cols = tuple(shape[:-2]), shape[-2], shape[-1]
        return (
            tuple(shape), (*prefix, rows, (cols + MX_SCALE_TILE - 1) // MX_SCALE_TILE, MX_SCALE_SLOTS),
            tuple(shape), (*prefix, (rows + MX_SCALE_TILE - 1) // MX_SCALE_TILE, cols, MX_SCALE_SLOTS),
        )

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        tensor = args[0]
        if func == torch.ops.aten.copy_.default:
            source = args[1]
            if isinstance(source, MXFP8Tensor):
                for name in ("row_data", "row_scale", "col_data", "col_scale"):
                    getattr(tensor, name).copy_(getattr(source, name))
            else:
                tensor.quantizer.quantize_and_update(tensor, source)
            return tensor
        if func in (torch.ops.aten.transpose.int, torch.ops.aten.t.default):
            dim0, dim1 = args[1:] if len(args) > 1 else (-2, -1)
            if {dim0 % tensor.ndim, dim1 % tensor.ndim} != {tensor.ndim - 2, tensor.ndim - 1}:
                raise ValueError("MXFP8 transpose only supports its matrix dimensions")
            return type(tensor)(
                (*tensor.shape[:-2], tensor.shape[-1], tensor.shape[-2]), tensor.dtype,
                quantizer=tensor.quantizer,
                row_data=None if tensor.col_data is None else tensor.col_data.transpose(-2, -1),
                row_scale=None if tensor.col_scale is None else tensor.col_scale.transpose(-3, -2),
                col_data=None if tensor.row_data is None else tensor.row_data.transpose(-2, -1),
                col_scale=None if tensor.row_scale is None else tensor.row_scale.transpose(-3, -2),
            )
        return super().__torch_dispatch__(func, types, args, kwargs)

    def __new__(
        cls,
        shape: Iterable[int],
        dtype: torch.dtype,
        *,
        quantizer: "MXFP8Quantizer",
        row_data: Optional[torch.Tensor] = None,
        row_scale: Optional[torch.Tensor] = None,
        col_data: Optional[torch.Tensor] = None,
        col_scale: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        requires_grad: bool = False,
    ) -> "MXFP8Tensor":
        """Create an MXFP8 wrapper from at least one directional pair."""

        del quantizer, row_scale, col_scale
        physical_data = row_data if row_data is not None else col_data
        if physical_data is None:
            raise ValueError("MXFP8Tensor requires row_data or col_data.")
        wrapper_device = physical_data.device if device is None else device
        return QuantizedTensor.__new__(
            cls,
            shape,
            dtype,
            device=wrapper_device,
            requires_grad=requires_grad,
        )

    def __init__(
        self,
        shape: Iterable[int],
        dtype: torch.dtype,
        *,
        quantizer: "MXFP8Quantizer",
        row_data: Optional[torch.Tensor] = None,
        row_scale: Optional[torch.Tensor] = None,
        col_data: Optional[torch.Tensor] = None,
        col_scale: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        requires_grad: bool = False,
    ) -> None:
        """Initialize directional storage after wrapper allocation."""

        del device, requires_grad
        MXFP8TensorStorage.__init__(
            self,
            shape,
            dtype,
            quantizer=quantizer,
            row_data=row_data,
            row_scale=row_scale,
            col_data=col_data,
            col_scale=col_scale,
        )

    def _new_with_transformed_data(
        self,
        transform: Callable[[torch.Tensor], torch.Tensor],
        *,
        requires_grad: bool,
    ) -> "MXFP8Tensor":
        def _transform_optional(
            value: Optional[torch.Tensor],
        ) -> Optional[torch.Tensor]:
            return None if value is None else transform(value)

        return type(self)(
            shape=self.shape,
            dtype=self.dtype,
            quantizer=self.quantizer,
            row_data=_transform_optional(self.row_data),
            row_scale=_transform_optional(self.row_scale),
            col_data=_transform_optional(self.col_data),
            col_scale=_transform_optional(self.col_scale),
            requires_grad=requires_grad,
        )

    def __repr__(self) -> str:
        """Return logical shape and directional storage state."""

        return (
            "MXFP8Tensor("
            f"shape={tuple(self.shape)}, dtype={self.dtype}, "
            f"device={self.device}, rowwise={self.is_rowwise()}, "
            f"colwise={self.is_colwise()})"
        )
