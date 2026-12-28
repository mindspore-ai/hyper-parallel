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
"""Four-stream Sinkhorn with saved normalization states for a stable backward."""

import torch
import triton
import triton.language as tl


@triton.jit
def _forward(x, history, denominator, tokens: tl.constexpr, steps: tl.constexpr,
             eps: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    lane = tl.arange(0, 4)
    matrix = row[:, None, None] * 16 + lane[None, :, None] * 4 + lane[None, None, :]
    slot = row[:, None] * 4 + lane[None, :]
    keep_row = row[:, None] < tokens
    keep_matrix = row[:, None, None] < tokens
    logits = tl.load(x + matrix, mask=keep_matrix, other=0.0)
    value = tl.exp(logits - tl.max(logits, 2)[:, :, None])
    softmax = value / tl.sum(value, 2)[:, :, None]
    tl.store(history + matrix, softmax, keep_matrix)
    value = softmax + eps
    col = tl.sum(value, 1) + eps
    tl.store(denominator + slot, col, keep_row)
    value = value / col[:, None, :]
    tl.store(history + tokens * 16 + matrix, value, keep_matrix)
    for iteration in range(1, steps):
        row_sum = tl.sum(value, 2) + eps
        tl.store(denominator + (2 * iteration - 1) * tokens * 4 + slot, row_sum, keep_row)
        value = value / row_sum[:, :, None]
        tl.store(history + 2 * iteration * tokens * 16 + matrix, value, keep_matrix)
        col = tl.sum(value, 1) + eps
        tl.store(denominator + 2 * iteration * tokens * 4 + slot, col, keep_row)
        value = value / col[:, None, :]
        tl.store(history + (2 * iteration + 1) * tokens * 16 + matrix, value, keep_matrix)


@triton.jit
def _backward(history, denominator, grad, dx, tokens: tl.constexpr, steps: tl.constexpr,
              TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    lane = tl.arange(0, 4)
    matrix = row[:, None, None] * 16 + lane[None, :, None] * 4 + lane[None, None, :]
    slot = row[:, None] * 4 + lane[None, :]
    keep_row = row[:, None] < tokens
    keep_matrix = row[:, None, None] < tokens
    g = tl.load(grad + matrix, mask=keep_matrix, other=0.0)
    for reverse in range(steps - 1):
        iteration = steps - 1 - reverse
        col = tl.load(denominator + 2 * iteration * tokens * 4 + slot, keep_row, other=1.0)
        y = tl.load(history + (2 * iteration + 1) * tokens * 16 + matrix, keep_matrix, other=0.0)
        g = (g - tl.sum(g * y, 1)[:, None, :]) / col[:, None, :]
        row_sum = tl.load(denominator + (2 * iteration - 1) * tokens * 4 + slot, keep_row, other=1.0)
        y = tl.load(history + 2 * iteration * tokens * 16 + matrix, keep_matrix, other=0.0)
        g = (g - tl.sum(g * y, 2)[:, :, None]) / row_sum[:, :, None]
    col = tl.load(denominator + slot, keep_row, other=1.0)
    y = tl.load(history + tokens * 16 + matrix, keep_matrix, other=0.0)
    g = (g - tl.sum(g * y, 1)[:, None, :]) / col[:, None, :]
    softmax = tl.load(history + matrix, keep_matrix, other=0.0)
    result = softmax * (g - tl.sum(softmax * g, 2)[:, :, None])
    tl.store(dx + matrix, result, keep_matrix)


class _StableSinkhorn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, iterations, epsilon):
        x = logits.contiguous()
        tokens = x.numel() // 16
        history = x.new_empty((2 * iterations, *x.shape))
        denominator = x.new_empty((2 * iterations - 1, tokens, 4))
        if tokens:
            _forward[(triton.cdiv(tokens, 32),)](x, history, denominator, tokens, iterations, epsilon, 32)
        ctx.save_for_backward(history, denominator)
        ctx.tokens = tokens
        ctx.iterations = iterations
        return history[-1]

    @staticmethod
    def backward(ctx, grad):
        history, denominator = ctx.saved_tensors
        dx = torch.empty_like(grad, memory_format=torch.contiguous_format)
        if ctx.tokens:
            _backward[(triton.cdiv(ctx.tokens, 32),)](
                history, denominator, grad.contiguous(), dx, ctx.tokens, ctx.iterations, 32,
            )
        return dx, None, None


def stable_sinkhorn(logits: torch.Tensor, sinkhorn_iters: int = 20, eps: float = 1e-6) -> torch.Tensor:
    """Normalize four streams without reconstructing earlier values in backward."""
    return _StableSinkhorn.apply(logits, sinkhorn_iters, eps)
