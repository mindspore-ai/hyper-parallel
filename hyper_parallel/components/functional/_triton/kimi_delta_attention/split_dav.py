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
# Portions copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li.
# Uses the Ascend FLA dA/dV tiling policy. See FLA_LICENSE in this directory.
"""KDA partial gradients used to start the reverse state exchange before reconstruction."""

import torch
import triton
import triton.language as tl

from fla.utils.ascend_ub_manager import ASCEND_MAX_GRID_DIM, compute_row_tile_block_size, max_grid_axis_chunks


@triton.jit(do_not_specialize=['T'])
def _split_kernel(src, do, result, cu, indices, scale, T, H: tl.constexpr, V: tl.constexpr,
                  BT: tl.constexpr, BV: tl.constexpr, PACKED: tl.constexpr, DA: tl.constexpr,
                  OFFSET_T: tl.constexpr, OFFSET_H: tl.constexpr):
    """Compute one partial gradient for one batch, head and chunk."""
    tile = tl.program_id(0) + OFFSET_T
    bh = tl.program_id(1) + OFFSET_H
    head = bh % H
    if PACKED:
        doc = tl.load(indices + 2 * tile).to(tl.int32)
        tile = tl.load(indices + 2 * tile + 1).to(tl.int32)
        start = tl.load(cu + doc).to(tl.int64)
        T = (tl.load(cu + doc + 1).to(tl.int64) - start).to(tl.int32)
    else:
        start = (bh // H).to(tl.int64) * T

    t = tile * BT + tl.arange(0, BT)
    token = (start + t) * H + head
    valid = t < T
    if DA:
        acc = tl.zeros((BT, BT), tl.float32)
    else:
        mask = (t[:, None] <= t[None, :]) & valid[:, None] & valid[None, :]
        weights = tl.load(src + token[None, :] * BT + tl.arange(0, BT)[:, None], mask, other=0.)
    for j in range(tl.cdiv(V, BV)):
        col = j * BV + tl.arange(0, BV)
        idx = token[:, None] * V + col[None, :]
        grad = tl.load(do + idx, valid[:, None], other=0.)
        if DA:
            values = tl.load(src + token[None, :] * V + col[:, None], valid[None, :], other=0.)
            acc = tl.dot(grad, values, acc, allow_tf32=False)
        else:
            dv = tl.dot(weights.to(grad.dtype), grad, allow_tf32=False)
            tl.store(result + idx, dv.to(grad.dtype), valid[:, None])
    if DA:
        value = tl.where(t[:, None] >= t[None, :], acc * scale, 0.)
        tl.store(result + token[:, None] * BT + tl.arange(0, BT)[None, :], value, valid[:, None])


def _run(src, do, scale, da, cu_seqlens=None, chunk_indices=None):
    """Launch 64-token tiles, respecting the Ascend grid limits."""
    batch, length, heads, dim = do.shape
    # Match the value reduction tiles used by the joint FLA kernel.
    tile_v = compute_row_tile_block_size(64, dim, 8.0, tiling_row=False, safety_margin=0.75,
                                         fallback=8, min_block=8, max_block=64)
    if (cu_seqlens is None) != (chunk_indices is None):
        raise ValueError("Both packed sequence metadata tensors are required")
    packed = cu_seqlens is not None
    tiles = len(chunk_indices) if packed else triton.cdiv(length, 64)
    out = do.new_empty((batch, length, heads, 64), dtype=torch.float32) if da else torch.zeros_like(do)
    max_t = max_grid_axis_chunks(tiles, batch * heads, max_grid=ASCEND_MAX_GRID_DIM)
    for i in range(0, tiles, max_t):
        n = min(max_t, tiles - i)
        max_h = max_grid_axis_chunks(batch * heads, n, max_grid=ASCEND_MAX_GRID_DIM)
        for j in range(0, batch * heads, max_h):
            _split_kernel[(n, min(max_h, batch * heads - j))](
                src, do, out, cu_seqlens, chunk_indices, scale, length, heads, dim, 64, tile_v,
                packed, da, i, j, num_warps=2)
    return out


def chunk_kda_bwd_dv(matrix: torch.Tensor, do: torch.Tensor, **metadata: torch.Tensor) -> torch.Tensor:
    """Compute the local value gradient independently of the state.

    Args:
        matrix: Saved lower triangular attention weights.
        do: Contiguous output gradient.
        **metadata: Optional packed offsets and chunk indices.
    """
    return _run(matrix, do, 1., False, **metadata)


def chunk_kda_bwd_da(values: torch.Tensor, do: torch.Tensor, scale: float, **metadata: torch.Tensor) -> torch.Tensor:
    """Compute the scaled lower-triangular gradient after state reconstruction.

    Args:
        values: Reconstructed values.
        do: Contiguous output gradient.
        scale: Query scale applied after FP32 accumulation.
        **metadata: Optional packed offsets and chunk indices.
    """
    return _run(values.contiguous(), do, scale, True, **metadata)
