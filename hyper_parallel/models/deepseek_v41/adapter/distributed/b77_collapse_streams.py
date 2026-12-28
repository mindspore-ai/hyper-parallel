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
"""Fused four-stream input mixing for the B77 hyper-connection."""

import torch
import triton
import triton.language as tl


@triton.jit
def _collapse(
    streams, weights, output, rows, width: tl.constexpr,
    BR: tl.constexpr, BC: tl.constexpr,
):
    row = tl.program_id(1) * BR + tl.arange(0, BR)
    column = tl.program_id(0) * BC + tl.arange(0, BC)
    stream = tl.arange(0, 4)
    mask = (row[:, None] < rows) & (column[None, :] < width)
    offsets = (4 * row[:, None, None] + stream[None, :, None]) * width + column[None, None, :]
    values = tl.load(streams + offsets, mask[:, None, :], other=0).to(tl.float32)
    coeff = tl.load(weights + 4 * row[:, None] + stream[None, :], row[:, None] < rows, other=0)
    result = tl.sum(values * coeff[:, :, None], axis=1)
    tl.store(output + row[:, None] * width + column[None, :], result, mask)


@triton.jit
def _collapse_grad(
    grad, streams, weights, dstreams, partial, rows, width: tl.constexpr,
    NTILES: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1) * BR + tl.arange(0, BR)
    column = tile * BC + tl.arange(0, BC)
    stream = tl.arange(0, 4)
    mask = (row[:, None] < rows) & (column[None, :] < width)
    offsets = (4 * row[:, None, None] + stream[None, :, None]) * width + column[None, None, :]
    upstream = tl.load(grad + row[:, None] * width + column[None, :], mask, other=0).to(tl.float32)
    coeff = tl.load(weights + 4 * row[:, None] + stream[None, :], row[:, None] < rows, other=0)
    tl.store(dstreams + offsets, upstream[:, None, :] * coeff[:, :, None], mask[:, None, :])
    values = tl.load(streams + offsets, mask[:, None, :], other=0).to(tl.float32)
    contribution = tl.sum(upstream[:, None, :] * values, axis=2)
    partial_offset = (row[:, None] * NTILES + tile) * 4 + stream[None, :]
    tl.store(partial + partial_offset, contribution, row[:, None] < rows)


class _CollapseStreams(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, weights):
        streams, weights = streams.contiguous(), weights.contiguous()
        width = streams.shape[-1]
        rows = weights.numel() // 4
        output = streams.new_empty((*streams.shape[:-2], width))
        _collapse[(triton.cdiv(width, 512), triton.cdiv(rows, 8))](
            streams, weights, output, rows, width, 8, 512,
        )
        ctx.save_for_backward(streams, weights)
        return output

    @staticmethod
    def backward(ctx, grad):
        streams, weights = ctx.saved_tensors
        width = streams.shape[-1]
        rows = weights.numel() // 4
        tiles = triton.cdiv(width, 512)
        dstreams = torch.empty_like(streams)
        partial = weights.new_empty((rows, tiles, 4))
        _collapse_grad[(tiles, triton.cdiv(rows, 8))](
            grad.contiguous(), streams, weights, dstreams, partial, rows, width, tiles, 8, 512,
        )
        return dstreams, partial.sum(dim=1).view_as(weights)


def collapse_streams(streams: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Sum four BF16 streams using FP32 mixing coefficients."""
    return _CollapseStreams.apply(streams, weights)
