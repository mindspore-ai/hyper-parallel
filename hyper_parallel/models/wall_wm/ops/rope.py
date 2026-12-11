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
"""Adapt WALL-WM compact frequencies to the public rotary operator."""

import torch

from hyper_parallel.components.ops import rope as rotary_embedding


def _rotate(
    states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleave: bool,
) -> torch.Tensor:
    """Rotate in FP32 while preserving the original dtype, layout and tail."""
    rotary_dim = cos.shape[-1]
    prefix, tail = states.split((rotary_dim, states.shape[-1] - rotary_dim), dim=-1)
    if interleave:
        prefix = prefix.unflatten(-1, (-1, 2)).transpose(-1, -2).flatten(-2)
    rotated = rotary_embedding(prefix.float(), cos, sin)
    if not rotary_dim:
        # Preserve empty frequency gradients from the original expression.
        rotated = rotated + cos + sin
    if interleave:
        rotated = rotated.unflatten(-1, (2, -1)).transpose(-1, -2).flatten(-2)
    rotated = rotated.to(states.dtype)
    return torch.cat((rotated, tail), dim=-1) if tail.shape[-1] else rotated


def rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleave: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the original WALL-WM rotation through the selected public backend.

    Args:
        q: Query states shaped [..., query_heads, head_dim].
        k: Key states shaped [..., key_heads, head_dim].
        cos: Compact cosine frequencies shaped [..., rotary_dim / 2].
        sin: Matching compact sine frequencies, broadcast over heads.
        interleave: Rotate adjacent pairs and retain their adjacent layout;
            otherwise rotate the split halves.

    Returns:
        Rotated query and key with their original shapes and dtypes. A suffix
        beyond ``rotary_dim`` is unchanged. Rotation products and sums
        retain the original FP32 calculation before the output
        cast. Backend selection follows the process-wide ``ops.rope`` setting.

    Raises:
        ValueError: Frequency widths differ or exceed either head width.
    """
    rotary_dim = cos.shape[-1] * 2
    if cos.shape != sin.shape or rotary_dim > min(q.shape[-1], k.shape[-1]):
        raise ValueError("RoPE requires matching compact frequencies within both input head dimensions")
    cos = torch.cat((cos.float(), cos.float()), dim=-1).unsqueeze(-2)
    sin = torch.cat((sin.float(), sin.float()), dim=-1).unsqueeze(-2)
    return _rotate(q, cos, sin, interleave), _rotate(k, cos, sin, interleave)
