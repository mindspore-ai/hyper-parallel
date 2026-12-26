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
"""Abstract interface for low-precision tensor quantizers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import torch

from hyper_parallel.components.quantization.tensor import QuantizedTensor
from hyper_parallel.components.quantization.config import MX_BLOCK_SIZE_32, MX_SCALE_TILE


@dataclass(frozen=True)
class WeightQuantizationContext:
    """Describe the floating shard used to refresh one computation weight."""

    shape: tuple[int, ...]
    padded_shard_shape: tuple[int, ...]
    world_size: int
    process_group: Any = None


def empty_parameter(
    tensor_type: type[QuantizedTensor], source: torch.Tensor, quantizer: "Quantizer",
    *, data_dtype: torch.dtype = torch.float8_e4m3fn, scale_dtype: torch.dtype = torch.uint8,
) -> QuantizedTensor:
    """Build zero-valid-element storage without invoking a device quantization kernel.

    Args:
        tensor_type: Physical representation used by this weight recipe.
        source: Empty valid floating shard.
        quantizer: Recipe retained for subsequent refreshes.
        data_dtype: Physical dtype of quantized data.
        scale_dtype: Physical dtype of scales.
    """
    names = tensor_type.fsdp_payload_names
    shapes = tensor_type.physical_shapes(tuple(source.shape))
    payloads = {}
    for index, (name, shape) in enumerate(zip(names, shapes)):
        # Avoid FP8 fill kernels on empty shards while retaining the unit scale for HiFloat8.
        allocate = source.new_empty if 0 in shape else source.new_ones
        payloads[name] = allocate(shape, dtype=data_dtype if index % 2 == 0 else scale_dtype)
    if len(names) == 2:
        payloads.update(col_data=payloads["row_data"], col_scale=payloads["row_scale"])
    return tensor_type(source.shape, source.dtype, quantizer=quantizer, **payloads)


class Quantizer(ABC):
    """Convert high-precision tensors into typed quantized representations."""

    parameter_shard_block_size = 1

    def validate_parameter_layout(self, context: WeightQuantizationContext) -> None:
        """Reject shards that split an MX scale tile across ranks.

        Args:
            context: Full shape and equal-sized FSDP shard geometry.
        """
        if len(context.shape) not in (2, 3) or any(
                size % MX_BLOCK_SIZE_32 for size in context.shape[-2:]):
            raise ValueError("MX weight matrix dimensions must be divisible by 32")
        if len(context.shape) == 2 and context.world_size > 1 and context.padded_shard_shape[0] % MX_SCALE_TILE:
            raise ValueError(f"Two-dimensional MX FSDP shards must align to {MX_SCALE_TILE} rows")

    def quantize_parameter(
        self, tensor: torch.Tensor, *, context: Optional[WeightQuantizationContext] = None,
    ) -> QuantizedTensor:
        """Create a persistent weight from a BF16 optimizer shard.

        Args:
            tensor: Valid update shard converted to BF16 in model parameter orientation.
            context: FSDP geometry, including the scale reduction group.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement persistent weights")

    def quantize_weight(
        self, tensor: torch.Tensor, *, rowwise: bool = True, colwise: bool = True,
    ) -> QuantizedTensor:
        """Select existing weight buffers without performing quantization.

        Args:
            tensor: Weight installed by prepare_quantized_parameters.
            rowwise: Require the row-wise compute representation.
            colwise: Require the column-wise compute representation.
        """
        if not isinstance(tensor, QuantizedTensor):
            raise TypeError("Quantized weights must be prepared by prepare_quantized_parameters before forward")
        return tensor.directional_view(rowwise=rowwise, colwise=colwise)

    @torch.no_grad()
    def quantize_and_update(self, destination: QuantizedTensor, source: torch.Tensor) -> None:
        """Refresh persistent data and scale buffers after an optimizer update.

        Args:
            destination: Existing model weight with reusable physical storage.
            source: BF16 update shard without communication padding.
        """
        result = self.quantize_parameter(source, context=destination.weight_quantization_context)
        updated = set()
        for name in destination.fsdp_payload_names:
            buffer = getattr(destination, name)
            if id(buffer) not in updated:
                buffer.copy_(getattr(result, name))
                updated.add(id(buffer))

    @abstractmethod
    def quantize(
        self,
        tensor: torch.Tensor,
        *,
        rowwise: bool,
        colwise: bool,
    ) -> QuantizedTensor:
        """Quantize a tensor in the requested directional representations."""
