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
"""Stateless learned non-overlapping compression, before normalization and RoPE."""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

import torch
from torch.nn import functional as F

from .._dependency import require_package, require_symbol
from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec


class CSA2CompressorFn(Protocol):
    """Project and pool complete non-overlapping groups without persistent cache state."""

    def __call__(self, x: torch.Tensor, wkv: torch.Tensor, wgate: torch.Tensor, ratio: int) -> torch.Tensor:
        """Return [batch, sequence / ratio, dimension] pooled values."""


CSA2_COMPRESSOR = OpSpec[CSA2CompressorFn](config_key="csa2_compressor")


def csa2_compressor(x: torch.Tensor, wkv: torch.Tensor, wgate: torch.Tensor, ratio: int) -> torch.Tensor:
    """Project and pool complete non-overlapping groups with the selected backend.

    Args:
        x: Input hidden states with shape [batch, sequence, hidden].
        wkv: Value projection weights with shape [dimension, hidden].
        wgate: Gate projection weights with the same shape as wkv.
        ratio: Number of tokens per complete compression group.

    Returns:
        Compressed states with shape [batch, sequence / ratio, dimension].
    """
    return _select_for_call(CSA2_COMPRESSOR, device=x.device)(x, wkv, wgate, ratio)


def _validate(x, wkv, wgate, ratio):
    if x.ndim != 3 or ratio < 2 or x.shape[1] % ratio:
        raise ValueError("CSA2 Compressor requires [B, S, H] and complete groups with ratio >= 2")
    if wkv.ndim != 2 or wgate.shape != wkv.shape or wkv.shape[1] != x.shape[-1]:
        raise ValueError("CSA2 Compressor requires matching [D, H] projection weights")
    if any(weight.device != x.device or weight.dtype != x.dtype for weight in (wkv, wgate)):
        raise ValueError("CSA2 Compressor inputs and weights must share device and dtype")


def _native(x, wkv, wgate, ratio):
    _validate(x, wkv, wgate, ratio)
    shape = (x.shape[0], x.shape[1] // ratio, ratio, wkv.shape[0])
    values = F.linear(x, wkv).reshape(shape)
    gates = F.linear(x, wgate).reshape(shape)
    return (values * gates.float().softmax(dim=2).to(values.dtype)).sum(dim=2)


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def _state_inputs(batch, length, dim, device):
    # Complete stateless groups do not read or update this cache; table entries stay zero.
    return (torch.zeros(1, 16, dim * 2, device=device, dtype=torch.float32),
            torch.zeros(batch, (length + 15) // 16, device=device, dtype=torch.int32))


def _load_cann() -> CSA2CompressorFn:
    package = require_package("cann_ops_transformer")
    require_symbol(package, "compressor_v2")
    kernel = package.compressor_v2

    def _compress(x, wkv, wgate, ratio):
        reason = _cann_compatibility(x)
        if reason is not None:
            raise ValueError(reason)
        _validate(x, wkv, wgate, ratio)
        if x.shape[1] == 0:
            # No native work exists, but all three differentiable inputs still need zero gradients.
            return _native(x, wkv, wgate, ratio)
        cache, table = _state_inputs(x.shape[0], x.shape[1], wkv.shape[0], x.device)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return kernel(x.contiguous(), wkv.contiguous(), wgate.contiguous(), cache, ratio,
                          coff=1, cache_mode=1, state_block_table=table)

    return _compress


def _cann_compatibility(x: torch.Tensor) -> str | None:
    if x.dtype not in (torch.bfloat16, torch.float16):
        return "CANN Compressor requires BF16 or FP16 inputs"
    return None


def _load_native() -> CSA2CompressorFn:
    return _native


def register_csa2_compressor(registry: OpRegistry) -> None:
    """Register explicit CANN selection while retaining the measured native default.

    Args:
        registry: Operator catalog receiving the family and its implementations.
    """
    registry.register_family("csa2_compressor", specs=(CSA2_COMPRESSOR,))
    registry.register_impl(CSA2_COMPRESSOR, name="native", devices=("cpu", "cuda", "npu"), load=_load_native)
    registry.register_impl(CSA2_COMPRESSOR, name="cann", devices=("npu",), load=_load_cann)
