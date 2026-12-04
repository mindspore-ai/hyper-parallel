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
"""Floating logical cache wrapper whose physical storage contains only bytes.

Autograd attaches to this wrapper; codecs and transport Functions access its
packed bytes. The wrapper allocates no dense floating storage and imports no
codec, keeping the storage type independent of quantization.
"""

from collections.abc import Callable
from typing import Literal

import torch
from torch import Tensor

from hyper_parallel.components.quantization.tensor.quantized_tensor import QuantizedTensor

CSA2CacheFormat = Literal["indexer_k", "main_kv", "swa_kv"]
CSA2ScaleFormat = Literal["e8m0", "e4m3", "e8m7"]


class CSA2CacheTensor(QuantizedTensor):
    """Logical floating tensor whose only physical storage is a packed byte row."""

    def __new__(cls, packed: Tensor, logical_shape: tuple[int, ...], logical_dtype: torch.dtype,
                cache_format: CSA2CacheFormat, scale_format: CSA2ScaleFormat,
                requires_grad: bool = False) -> "CSA2CacheTensor":
        """Expose logical shape and dtype without allocating dense storage."""
        return QuantizedTensor.__new__(
            cls, logical_shape, logical_dtype, device=packed.device, requires_grad=requires_grad,
        )

    def __init__(self, packed: Tensor, logical_shape: tuple[int, ...], logical_dtype: torch.dtype,
                 cache_format: CSA2CacheFormat, scale_format: CSA2ScaleFormat,
                 requires_grad: bool = False) -> None:
        """Attach the packed bytes and their format metadata."""
        super().__init__()
        del logical_shape, logical_dtype, requires_grad
        self.packed = packed
        self.cache_format = cache_format
        self.scale_format = scale_format

    def _new_with_transformed_data(self, transform: Callable[[Tensor], Tensor], *,
                                   requires_grad: bool) -> "CSA2CacheTensor":
        """Preserve metadata while detach, clone or device-copy transforms the bytes."""
        return type(self)(transform(self.packed), tuple(self.shape), self.dtype,
                          self.cache_format, self.scale_format, requires_grad)

    @property
    def packed_nbytes(self) -> int:
        """Physical data bytes, including quantization scales."""
        return self.packed.numel()


__all__ = ["CSA2CacheTensor"]
