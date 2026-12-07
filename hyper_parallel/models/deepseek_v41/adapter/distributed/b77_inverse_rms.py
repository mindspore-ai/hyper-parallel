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
"""Bound the FP32 temporary storage of the folded B77 RMS scale."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sum_squares(x, sums, rows, width: tl.constexpr, tiles: tl.constexpr,
                 BR: tl.constexpr, BC: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1) * BR + tl.arange(0, BR)
    column = tile * BC + tl.arange(0, BC)
    mask = (row[:, None] < rows) & (column[None, :] < width)
    values = tl.load(x + row[:, None] * width + column[None, :], mask, other=0)
    parts = tl.sum(values * values, axis=-1)
    tl.store(sums + row * tiles + tile, parts, row < rows)


@triton.jit
def _rms_backward(x, scale, grad, rows, width: tl.constexpr,
                  BR: tl.constexpr, BC: tl.constexpr):
    row = tl.program_id(1) * BR + tl.arange(0, BR)
    column = tl.program_id(0) * BC + tl.arange(0, BC)
    mask = (row[:, None] < rows) & (column[None, :] < width)
    offsets = row[:, None] * width + column[None, :]
    values = tl.load(x + offsets, mask, other=0)
    weights = tl.load(scale + row, row < rows, other=0)
    tl.store(grad + offsets, values * weights[:, None], mask)


class _InverseRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, epsilon):
        width = x.shape[-1]
        rows = x.numel() // width
        tiles = triton.cdiv(width, 2048)
        partials = x.new_empty((rows, tiles))
        _sum_squares[(tiles, triton.cdiv(rows, 4))](x, partials, rows, width, tiles, 4, 2048)
        result = torch.rsqrt(partials.sum(dim=-1) / width + epsilon).view(*x.shape[:-1], 1)
        ctx.save_for_backward(x, result)
        return result

    @staticmethod
    def backward(ctx, grad):
        x, inverse = ctx.saved_tensors
        width = x.shape[-1]
        rows = x.numel() // width
        coefficients = (-grad * inverse.square() * inverse / width).contiguous()
        result = torch.empty_like(x)
        _rms_backward[(triton.cdiv(width, 2048), triton.cdiv(rows, 4))](
            x, coefficients, result, rows, width, 4, 2048,
        )
        return result, None


def inverse_rms(x: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Compute the last-dimension RMS scale of a contiguous FP32 activation."""
    return _InverseRMS.apply(x, epsilon)
