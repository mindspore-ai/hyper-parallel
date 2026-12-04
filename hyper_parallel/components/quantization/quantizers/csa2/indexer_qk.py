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
"""NPU MXFP4 codecs for Indexer keys and the query QDQ boundary.

Each 32-element block uses E2M1 values with an E8M0 scale. Scale slots are
paired by the native ABI; groups never span token or head boundaries.
Query QDQ injects the same rounding into TopK scoring and passes STE gradients.
"""

from importlib import import_module
from typing import Any

import torch
from torch import Tensor

from hyper_parallel.components.quantization.config import (
    MX_BLOCK_SIZE_32,
    MX_SCALE_ALG_OCP,
    MX_SCALE_SLOTS,
    MXFP4_VALUES_PER_BYTE,
)

_ANTI_QUANT_DST_TYPES = {torch.float16: 5, torch.float32: 6, torch.bfloat16: 15}


def _indexer_row_bytes(width: int) -> int:
    """Count E2M1 data bytes and pair-padded E8M0 scale bytes."""
    scale_slots = MX_SCALE_SLOTS * ((width // MX_BLOCK_SIZE_32 + 1) // 2)
    return width // MXFP4_VALUES_PER_BYTE + scale_slots


def quantize_indexer_k(key: Tensor) -> Tensor:
    """Encode Indexer K rows as E2M1 data followed by paired E8M0 scales."""
    width = key.shape[-1]
    if width <= 0 or width % MX_BLOCK_SIZE_32:
        raise ValueError("Indexer K width must be positive and divisible by 32.")
    if key.numel() == 0:
        return torch.empty((*key.shape[:-1], _indexer_row_bytes(width)),
                           dtype=torch.uint8, device=key.device)
    npu = import_module("torch_npu")
    data, scale = npu.npu_dynamic_mx_quant(
        key.reshape(-1, width).contiguous(), dst_type=npu.float4_e2m1fn_x2,
        block_size=MX_BLOCK_SIZE_32, round_mode="rint", scale_alg=MX_SCALE_ALG_OCP,
    )
    return torch.cat((data.reshape(*key.shape[:-1], width // MXFP4_VALUES_PER_BYTE),
                      scale.reshape(*key.shape[:-1], -1)), dim=-1)


def dequantize_indexer_k(packed: Tensor, logical_width: int, dtype: torch.dtype) -> Tensor:
    """Decode packed Indexer K rows to the requested floating dtype."""
    if logical_width <= 0 or logical_width % MX_BLOCK_SIZE_32:
        raise ValueError("Indexer K width must be positive and divisible by 32.")
    if packed.numel() == 0:
        return torch.empty((*packed.shape[:-1], logical_width), dtype=dtype, device=packed.device)
    npu = import_module("torch_npu")
    scale_pairs = (logical_width // MX_BLOCK_SIZE_32 + 1) // 2
    data = packed[..., :logical_width // MXFP4_VALUES_PER_BYTE].contiguous()
    scale = packed[..., logical_width // MXFP4_VALUES_PER_BYTE:].reshape(
        *packed.shape[:-1], scale_pairs, MX_SCALE_SLOTS
    ).contiguous()
    values = npu.npu_anti_mx_quant(
        data.reshape(-1, logical_width // MXFP4_VALUES_PER_BYTE),
        scale.reshape(-1, scale_pairs, MX_SCALE_SLOTS),
        axis=-1, dst_type=_ANTI_QUANT_DST_TYPES[dtype],
        src_type=npu.float4_e2m1fn_x2,
    )
    return values.reshape(*packed.shape[:-1], logical_width)


class _MXFP4QDQFunction(torch.autograd.Function):
    """Quantize and decode each Indexer query head, using an identity STE."""

    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        """Apply native block-32 OCP MXFP4 quantization and decode to the input dtype."""
        del ctx
        width = x.shape[-1]
        if width <= 0 or width % MX_BLOCK_SIZE_32:
            raise ValueError(
                f"Indexer Q/K last axis {width} is not divisible by "
                f"block_size {MX_BLOCK_SIZE_32}; no cross-row padding is allowed"
            )
        if x.numel() == 0:
            return x
        npu = import_module("torch_npu")
        packed, scale = npu.npu_dynamic_mx_quant(
            x.reshape(-1, width), dst_type=npu.float4_e2m1fn_x2,
            block_size=MX_BLOCK_SIZE_32, round_mode="rint", scale_alg=MX_SCALE_ALG_OCP,
        )
        values = npu.npu_anti_mx_quant(
            packed, scale, axis=-1, dst_type=_ANTI_QUANT_DST_TYPES[x.dtype],
            src_type=npu.float4_e2m1fn_x2,
        )
        return values.reshape(x.shape)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tensor:
        """Pass gradients through the quantization error with an identity STE."""
        del ctx
        return grad_output


def indexer_qk_quantize_dequantize(query: Tensor) -> Tensor:
    """Apply MXFP4 QDQ per query head with identity STE gradients."""
    return _MXFP4QDQFunction.apply(query)


__all__ = ["indexer_qk_quantize_dequantize", "quantize_indexer_k", "dequantize_indexer_k"]
