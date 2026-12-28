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
"""Opt-in unit RMS for X3 SWA queries between the head reshape and RoPE."""

from functools import lru_cache

import torch


@lru_cache(maxsize=2)
def _unit_gain(device: torch.device) -> torch.Tensor:
    """Reuse a constant gain on the query device without adding trainable parameters."""
    return torch.ones(512, dtype=torch.bfloat16, device=device)


def _matches_query(query: torch.Tensor, eps: float) -> bool:
    """Limit the fused kernel to the tested local token count and head layout."""
    return (query.ndim == 4 and query.shape[-2:] == (96, 512)
            and query.shape[0] * query.shape[1] == 8192 and query.is_contiguous()
            and query.dtype == torch.bfloat16 and eps == 1e-5)


def _npu_rms(query: torch.Tensor, eps: float) -> torch.Tensor:
    """Import the optional Ascend backend only for an eligible NPU query."""
    import torch_npu  # pylint: disable=import-outside-toplevel

    return torch_npu.npu_rms_norm(query, _unit_gain(query.device), epsilon=eps)[0]


def swa_query_unit_rms(query: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Replace an existing weightless unit RMS, preserving the FP32 reference fallback."""
    if query.device.type == "npu" and _matches_query(query, eps):
        return _npu_rms(query, eps)
    value = query.float()
    return (value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps)).to(query.dtype)
