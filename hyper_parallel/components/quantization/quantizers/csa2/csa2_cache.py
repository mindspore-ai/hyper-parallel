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
"""CSA2 packed-cache write, decode and selected-row autograd boundaries.

Only quantized bytes are stored. Writes and full reads pass logical floating
gradients through an identity STE; selected reads scatter-add duplicate rows.
Per-format codecs own encoding and decoding, without importing this module.
"""

from typing import Any, Optional

import torch
from torch import Tensor

from hyper_parallel.components.quantization.quantizers.csa2.indexer_qk import (
    dequantize_indexer_k,
    quantize_indexer_k,
)
from hyper_parallel.components.quantization.quantizers.csa2.main_kv import (
    dequantize_main_kv,
    quantize_main_kv,
)
from hyper_parallel.components.quantization.quantizers.csa2.swa_kv import (
    dequantize_swa_kv,
    quantize_swa_kv,
)
from hyper_parallel.components.quantization.tensor.csa2_cache_tensor import (
    CSA2CacheFormat,
    CSA2CacheTensor,
    CSA2ScaleFormat,
)


class _WriteCSA2Cache(torch.autograd.Function):
    """Pack cache bytes while retaining an identity STE to their producer."""

    @staticmethod
    def forward(ctx: Any, value: Tensor, cache_format: CSA2CacheFormat,
                scale_format: CSA2ScaleFormat) -> CSA2CacheTensor:
        """Encode physical bytes and return a floating logical wrapper."""
        del ctx
        if cache_format == "indexer_k":
            packed = quantize_indexer_k(value)
        elif cache_format == "main_kv":
            packed = quantize_main_kv(value, scale_format)
        else:
            packed = quantize_swa_kv(value, scale_format)
        return CSA2CacheTensor(packed, tuple(value.shape), value.dtype,
                               cache_format, scale_format, value.requires_grad)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None, None]:
        """Pass consumer gradients to the floating producer without saving its data."""
        del ctx
        return grad_output, None, None


class _ReadCSA2Cache(torch.autograd.Function):
    """Decode an entire cache bank with an identity STE."""

    @staticmethod
    def forward(ctx: Any, cache: CSA2CacheTensor) -> Tensor:
        """Decode using the format and logical dtype stored on the cache."""
        del ctx
        width = cache.shape[-1]
        if cache.cache_format == "indexer_k":
            return dequantize_indexer_k(cache.packed, width, cache.dtype)
        if cache.cache_format == "main_kv":
            return dequantize_main_kv(cache.packed, width, cache.dtype, cache.scale_format)
        return dequantize_swa_kv(cache.packed, width, cache.scale_format)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor]:
        """Return floating consumer gradients to the logical cache."""
        del ctx
        return (grad_output,)


class _ReadSelectedCSA2Cache(torch.autograd.Function):
    """Gather physical rows before decoding; invalid rows contribute zero."""

    @staticmethod
    def forward(ctx: Any, cache: CSA2CacheTensor, indices: Tensor) -> Tensor:
        """Decode selected rows, retaining indices and validity for backward."""
        batch = cache.shape[0]
        length, width = cache.shape[-2:]
        valid = (indices >= 0) & (indices < length)
        safe = indices.long().clamp(min=0, max=max(length - 1, 0))
        ctx.save_for_backward(safe, valid)
        ctx.bank_shape = (batch, length, width)
        ctx.is_swa = cache.cache_format == "swa_kv"
        ctx.scale_format = cache.scale_format
        if length == 0 or indices.numel() == 0:
            return torch.zeros((*indices.shape, width), dtype=cache.dtype, device=cache.device)
        offsets = torch.arange(batch, device=cache.device).view(-1, 1, 1) * length
        rows = cache.packed.reshape(batch * length, -1).index_select(0, (safe + offsets).reshape(-1))
        packed = rows.reshape(*indices.shape, cache.packed.shape[-1])
        decoded = (dequantize_swa_kv(packed, width, ctx.scale_format) if ctx.is_swa
                   else dequantize_main_kv(packed, width, cache.dtype, ctx.scale_format))
        return decoded.masked_fill(~valid.unsqueeze(-1), 0)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        """Accumulate repeated row gradients in FP32 before restoring the input dtype."""
        safe, valid = ctx.saved_tensors
        batch, length, width = ctx.bank_shape
        grad_bank = torch.zeros((batch * length, width), device=grad_output.device, dtype=torch.float32)
        if safe.numel() and length:
            offsets = torch.arange(batch, device=safe.device).view(-1, 1, 1) * length
            row_ids = (safe + offsets).reshape(-1)
            grad_values = grad_output.masked_fill(~valid.unsqueeze(-1), 0).reshape(-1, width).float()
            grad_bank.index_add_(0, row_ids, grad_values)
        grad_bank = grad_bank.reshape(ctx.bank_shape).to(grad_output.dtype)
        return grad_bank.unsqueeze(1) if ctx.is_swa else grad_bank, None


class CSA2CacheQuantizer:
    """Bind a validated cache format at construction and expose autograd reads."""

    _DEFAULT_SCALE = {"indexer_k": "e8m0", "main_kv": "e4m3", "swa_kv": "e8m0"}
    _ALLOWED_SCALES = {"indexer_k": ("e8m0",), "main_kv": ("e4m3", "e8m7"),
                       "swa_kv": ("e8m0", "e8m7")}

    def __init__(self, cache_format: CSA2CacheFormat,
                 scale_format: Optional[CSA2ScaleFormat] = None) -> None:
        """Validate the storage format and resolve its default scale format."""
        if cache_format not in self._DEFAULT_SCALE:
            raise ValueError(f"Unsupported CSA2 cache format: {cache_format!r}.")
        effective_scale = self._DEFAULT_SCALE[cache_format] if scale_format is None else scale_format
        if effective_scale not in self._ALLOWED_SCALES[cache_format]:
            raise ValueError(f"Unsupported {cache_format} scale format: {effective_scale!r}.")
        self.cache_format = cache_format
        self.scale_format = effective_scale

    def quantize(self, value: Tensor) -> CSA2CacheTensor:
        """Pack a producer tensor while preserving identity STE gradients."""
        return _WriteCSA2Cache.apply(value, self.cache_format, self.scale_format)

    @staticmethod
    def dequantize(cache: CSA2CacheTensor) -> Tensor:
        """Decode a full bank using the format metadata on its wrapper."""
        return _ReadCSA2Cache.apply(cache)

    @staticmethod
    def dequantize_selected(cache: CSA2CacheTensor, indices: Tensor) -> Tensor:
        """Decode [B, Q, K] row indices; invalid IDs return zero and receive no gradient."""
        valid_main = cache.cache_format == "main_kv" and cache.ndim == 3
        valid_swa = cache.cache_format == "swa_kv" and cache.ndim == 4 and cache.shape[1] == 1
        if not (valid_main or valid_swa) or indices.ndim != 3:
            raise ValueError("Selected reads require [B, K, D] Main or [B, 1, K, D] SWA cache.")
        if indices.shape[0] != cache.shape[0]:
            raise ValueError("Selected cache indices must share the cache batch size.")
        if indices.dtype not in (torch.int32, torch.int64) or indices.device != cache.device:
            raise ValueError("Selected cache indices must be int32 or int64 on the cache device.")
        return _ReadSelectedCSA2Cache.apply(cache, indices)


__all__ = ["CSA2CacheQuantizer"]
