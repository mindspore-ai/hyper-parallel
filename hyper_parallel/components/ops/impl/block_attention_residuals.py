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
"""Depth attention over completed blocks and the current residual."""

from math import isfinite
from typing import Protocol

import torch

from .._dependency import require_package, require_symbol
from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec


class BlockAttentionResidualsFn(Protocol):
    """Score RMS-normalized blocks and mix their unnormalized values."""

    def __call__(self, prefix: torch.Tensor, history: torch.Tensor, projection: torch.Tensor,
                 norm_weight: torch.Tensor, norm_eps: float) -> torch.Tensor:
        """Return one mixed residual per token with gradients to all four tensors."""


BLOCK_ATTENTION_RESIDUALS = OpSpec[BlockAttentionResidualsFn](config_key="block_attention_residuals")


def block_attention_residuals(
    prefix: torch.Tensor, history: torch.Tensor, projection: torch.Tensor, norm_weight: torch.Tensor, *,
    norm_eps: float,
) -> torch.Tensor:
    """Mix previous blocks and the current residual through depth attention.

    Args:
        prefix: Current residual of shape [T, H].
        history: Previous blocks of shape [T, N, H].
        projection: Learned pseudo-query of shape [H] or [1, H].
        norm_weight: Learned RMS normalization scale of shape [H].
        norm_eps: Positive RMSNorm epsilon.

    Returns:
        Mixed states of shape [T, H] with the promoted prefix/history dtype.

    Notes:
        The native implementation scores and mixes blocks in FP32. AscendC
        promotes inputs to a common dtype for differentiable first-order execution.
    """
    if prefix.ndim != 2 or history.ndim != 3 or history.shape[::2] != prefix.shape:
        raise ValueError("Block attention residuals require prefix [T,H] and history [T,N,H]")
    width = prefix.shape[-1]
    if projection.shape not in ((width,), (1, width)) or norm_weight.shape != (width,):
        raise ValueError("Block attention residuals require projection [H] or [1,H] and norm_weight [H]")
    if not isfinite(norm_eps) or norm_eps <= 0:
        raise ValueError("Block attention residuals norm_eps must be finite and positive")
    operation = _select_for_call(BLOCK_ATTENTION_RESIDUALS, device=prefix.device)
    if not prefix.numel() or not history.shape[1]:
        # Empty history is the identity. Keep zero gradients even for unused parameters.
        zero = sum(tensor.reshape(-1)[:0].sum() for tensor in (history, projection, norm_weight))
        dtype = torch.promote_types(prefix.dtype, history.dtype)
        return prefix.to(dtype) + zero.to(dtype)
    return operation(prefix, history, projection, norm_weight, norm_eps)


def _native(prefix: torch.Tensor, history: torch.Tensor,
            projection: torch.Tensor, norm_weight: torch.Tensor,
            norm_eps: float) -> torch.Tensor:
    values = torch.cat((history, prefix.unsqueeze(1)), dim=1)
    values_fp32 = values.float()
    normalized = values_fp32 * torch.rsqrt(values_fp32.square().mean(-1, keepdim=True) + norm_eps)
    query = projection.float().reshape(-1) * norm_weight.float()
    probabilities = (normalized * query).sum(-1).softmax(-1)
    return (probabilities.unsqueeze(-1) * values_fp32).sum(1).to(values.dtype)


def _load_ascendc() -> BlockAttentionResidualsFn:
    """Load the AscendC block attention residual kernel and verify backward support."""
    extension = require_package("cann_ops_transformer")
    require_symbol(extension, "block_attention_residuals")
    require_symbol(extension, "block_attention_residuals_backward")
    kernel = extension.block_attention_residuals

    def run(prefix: torch.Tensor, history: torch.Tensor, projection: torch.Tensor,
            norm_weight: torch.Tensor, norm_eps: float) -> torch.Tensor:
        # Only backward requires a row-shaped projection. Cast before invoking the kernel
        # so gradients return to the original dtypes and parameter shapes.
        inputs = (prefix, history, projection.reshape(1, -1), norm_weight)
        output_dtype = torch.promote_types(prefix.dtype, history.dtype)
        common_dtype = torch.promote_types(output_dtype, torch.promote_types(projection.dtype, norm_weight.dtype))
        prepared = tuple(tensor.to(common_dtype).contiguous() for tensor in inputs)
        return kernel(*prepared, valid_block_num=-1, norm_eps=norm_eps).to(output_dtype)

    return run


def register_block_attention_residuals(registry: OpRegistry) -> None:
    """Register the native reference and differentiable ops-transformer kernel."""
    registry.register_family("block_attention_residuals", specs=(BLOCK_ATTENTION_RESIDUALS,))
    registry.register_impl(
        BLOCK_ATTENTION_RESIDUALS, name="native", devices=("cpu", "cuda", "npu"), load=lambda: _native,
    )
    registry.register_impl(BLOCK_ATTENTION_RESIDUALS, name="ascendc", devices=("npu",), load=_load_ascendc)
