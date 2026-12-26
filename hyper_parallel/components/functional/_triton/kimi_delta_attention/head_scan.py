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
"""FP32 exclusive scan over sequence ranks for a shard of KDA heads."""
import torch
import triton
import triton.language as tl


@triton.jit
def _scan(maps, output, size: tl.constexpr, heads: tl.constexpr, forward: tl.constexpr, tile: tl.constexpr):
    col = tl.program_id(0) * tile + tl.arange(0, tile)
    h = tl.program_id(1)
    row = tl.arange(0, 128)
    off = row[:, None] * 128 + col[None, :]
    start = 0 if forward else size - 1
    direction = 1 if forward else -1
    tl.store(output + (start * heads + h) * 16384 + off, tl.zeros((128, tile), tl.float32))
    state = tl.load(maps + (start * heads + h) * 32768 + row[:, None] * 256 + col[None, :])
    tl.store(output + ((start + direction) * heads + h) * 16384 + off, state)
    for i in range(1, size - 1):
        src = start + direction * i
        base = maps + (src * heads + h) * 32768
        matrix = tl.load(base + row[:, None] * 256 + 128 + row[None, :])
        add = tl.load(base + row[:, None] * 256 + col[None, :])
        state = tl.dot(matrix, state, input_precision="ieee") + add
        tl.store(output + ((src + direction) * heads + h) * 16384 + off, state)


def scan(maps: torch.Tensor, forward: bool, tile: int) -> torch.Tensor:
    """Fuse all prefix updates and stores into one launch."""
    size, batch, heads = maps.shape[:3]
    if size < 2 or tile not in (32, 64) or not maps.is_contiguous():
        raise ValueError("Expected contiguous maps from at least two ranks and tile 32 or 64")
    output = maps.new_empty((size, batch, heads, 128, 128))
    _scan[(128 // tile, batch * heads)](maps, output, size, batch * heads, forward, tile, num_warps=4, num_stages=1)
    return output
