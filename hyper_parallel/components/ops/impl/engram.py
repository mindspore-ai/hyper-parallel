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
"""Engram's discrete hash and differentiable RMS/signed-root gate."""

from __future__ import annotations

from typing import Any, Protocol

import torch
from torch.autograd.function import once_differentiable

from .._dependency import require_package, require_symbol
from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec


class EngramHashFn(Protocol):
    """Return int32 global embedding rows for all supplied layers."""

    def __call__(self, tokens: torch.Tensor, multipliers: torch.Tensor, vocab_sizes: torch.Tensor,
                 offsets: torch.Tensor, image_token_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Hash [tokens, ngram] histories; masked image rows return -1."""


class EngramGateFn(Protocol):
    """Fuse packed key/value features into residual streams."""

    def __call__(self, hidden: torch.Tensor, kv: torch.Tensor, weight_hidden: torch.Tensor,
                 weight_embed: torch.Tensor, clamp_value: float, eps: float,
                 image_token_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Preserve masked rows and return the activation dtype with first-order gradients."""


ENGRAM_HASH = OpSpec[EngramHashFn](config_key="engram", variant="hash")
ENGRAM_GATE = OpSpec[EngramGateFn](config_key="engram", variant="gate")


def _native_hash(tokens, multipliers, vocab_sizes, offsets, image_token_mask=None):
    """Original rolling-XOR eager hash, batched over layers."""
    products = tokens.long().unsqueeze(0) * multipliers.unsqueeze(1)
    rolling = products[..., 0]
    columns = []
    layer_offsets = offsets.unflatten(-1, vocab_sizes.shape[-2:])
    for index in range(1, tokens.shape[-1]):
        rolling = rolling.bitwise_xor(products[..., index])
        row = rolling.unsqueeze(-1) % vocab_sizes[:, None, index - 1].long()
        columns.append(row + layer_offsets[:, None, index - 1])
    result = torch.cat(columns, dim=-1).to(offsets.dtype)
    if image_token_mask is not None:
        result = result.masked_fill(image_token_mask.reshape(1, -1, 1), -1)
    return result


def _gate_forward(hidden, kv, weight, clamp_value, eps, image_token_mask):
    """Original eager WKV gate, including its FP32 evaluation order."""
    streams, width = hidden.shape[-2:]
    key, value = kv.split((streams * width, width), dim=-1)
    key = key.float().unflatten(-1, (streams, width))
    x = hidden.float()
    inverse_x = torch.rsqrt(x.square().mean(-1) + eps)
    inverse_key = torch.rsqrt(key.square().mean(-1) + eps)
    raw_dot = (x * weight * key).sum(-1)
    dot = raw_dot * (inverse_x * inverse_key) * width**-0.5
    root = dot.abs().clamp_min(clamp_value).sqrt()
    # Ascend uses the positive branch at zero, matching the existing Engram module.
    gate = torch.where(dot < 0, -root, root).sigmoid()
    output = (x + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden.dtype)
    if image_token_mask is not None:
        output = torch.where(image_token_mask.reshape(hidden.shape[:-2])[..., None, None], hidden, output)
    return output, raw_dot, gate, inverse_x, inverse_key


def _native_gate(hidden, kv, weight_hidden, weight_embed, clamp_value, eps, image_token_mask=None):
    weight = weight_hidden.float() * weight_embed.float()
    return _gate_forward(hidden, kv, weight, clamp_value, eps, image_token_mask)[0]


class _TileGate(torch.autograd.Function):
    """Keep the gate reduction in eager order and fuse the input and weight derivatives."""

    @staticmethod
    def forward(ctx: Any, hidden: Any, kv: Any, wh: Any, we: Any, clamp: Any, eps: Any,
                mask: Any, kernels: Any) -> Any:
        """Save unscaled dot products and reciprocal RMS values for the TileKernels ABI."""
        streams, width = hidden.shape[-2:]
        x = hidden.reshape(-1, streams, width)
        features = kv.reshape(-1, (streams + 1) * width)
        weight = kernels.fused_weight(wh, we)
        output, dot, gate, rx, rk = _gate_forward(x, features, weight, clamp, eps, mask)
        ctx.save_for_backward(x, features, wh, we, weight, dot, gate, rx, rk, mask)
        ctx.clamp, ctx.kernels = clamp, kernels
        return output.reshape_as(hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, gradient: Any) -> Any:
        """Accumulate FP32 partials into optional external main_grad buffers."""
        x, features, wh, we, weight, dot, gate, rx, rk, mask = ctx.saved_tensors
        dx, dkv, partials = ctx.kernels.engram_gate_bwd(
            gradient.contiguous().view_as(x), x, features.unflatten(-1, (x.shape[1] + 1, x.shape[-1])),
            weight, None, dot, gate, rx, rk, ctx.clamp, image_token_mask=mask,
        )
        buffers = [getattr(w, "main_grad", None) for w in (wh, we)]
        grads = [torch.zeros_like(w, dtype=torch.float32) if buf is None else buf
                 for w, buf in zip((wh, we), buffers)]
        ctx.kernels.grad_w_reduce(partials, wh, we, *grads)
        dwh, dwe = (g if buf is None else None for g, buf in zip(grads, buffers))
        dkv = dkv.reshape(*gradient.shape[:-2], features.shape[-1])
        return dx.reshape_as(gradient), dkv, dwh, dwe, None, None, None, None


def _load_hash() -> EngramHashFn:
    """Load the TileKernels Engram hash implementation."""
    kernels = require_package("tile_kernels.engram")
    require_symbol(kernels, "engram_hash")

    def run(
        tokens: torch.Tensor, multipliers: torch.Tensor, vocab_sizes: torch.Tensor,
        offsets: torch.Tensor, image_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dispatch the rolling hash within the upstream kernel's supported range.

        Args:
            tokens: Per-token n-gram history.
            multipliers: Per-layer hash multipliers.
            vocab_sizes: Table sizes per layer and n-gram.
            offsets: Table row offsets.
            image_token_mask: Optional mask of image rows.

        Returns:
            Global embedding indices.
        """
        if (not tokens.numel() or not multipliers.numel() or tokens.dtype != torch.int32
                or multipliers.dtype != torch.int64 or vocab_sizes.dtype != torch.int32
                or offsets.dtype != torch.int32):
            return _native_hash(tokens, multipliers, vocab_sizes, offsets, image_token_mask)

        # TileKernels uses unsigned arithmetic and requires products below 2**63.
        token_max = tokens.amax(dim=0).long().clamp_min(1)
        multiplier_limit = torch.iinfo(torch.int64).max // token_max
        invalid_factors = (multipliers < 0) | (multipliers > multiplier_limit)
        unsupported = (tokens < 0).any() | invalid_factors.any() | (vocab_sizes <= 0).any()
        if unsupported.item():
            return _native_hash(tokens, multipliers, vocab_sizes, offsets, image_token_mask)

        mask = image_token_mask.contiguous() if image_token_mask is not None else None
        return kernels.engram_hash(
            tokens.contiguous(), multipliers.contiguous(), vocab_sizes.contiguous(), offsets.contiguous(), mask,
        )

    return run


def _load_gate() -> EngramGateFn:
    """Bind the TileKernels Engram gate and its weight-gradient reduction."""
    kernels = require_package("tile_kernels.modeling.engram")
    require_symbol(kernels, "engram_gate")
    training = require_package("tile_kernels.engram")
    for name in ("fused_weight", "engram_gate_bwd", "grad_w_reduce"):
        require_symbol(training, name)

    def run(
        hidden: torch.Tensor, kv: torch.Tensor, weight_hidden: torch.Tensor, weight_embed: torch.Tensor,
        clamp_value: float, eps: float, image_token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pass the optional value-normalization slot required by upstream."""
        mask = image_token_mask.contiguous() if image_token_mask is not None else None
        if any(t.requires_grad for t in (hidden, kv, weight_hidden, weight_embed)):
            return _TileGate.apply(hidden.contiguous(), kv.contiguous(), weight_hidden, weight_embed,
                                   clamp_value, eps, None if mask is None else mask.reshape(-1), training)
        return kernels.engram_gate(
            hidden.contiguous(), kv.contiguous(), weight_hidden, weight_embed, None, clamp_value, eps, mask,
        )

    return run


def register_engram(registry: OpRegistry) -> None:
    """Register Torch references and lazy TileKernels implementations."""
    registry.register_family("engram", specs=(ENGRAM_HASH, ENGRAM_GATE))
    for spec, native, loader in ((ENGRAM_HASH, _native_hash, _load_hash), (ENGRAM_GATE, _native_gate, _load_gate)):
        registry.register_impl(spec, name="native", devices=("cpu", "cuda", "npu"), load=lambda fn=native: fn)
        registry.register_impl(spec, name="tile_kernels", devices=("npu",), load=loader)


def engram_gate(
    hidden: torch.Tensor, kv: torch.Tensor, weight_hidden: torch.Tensor, weight_embed: torch.Tensor,
    clamp_value: float, eps: float, image_token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Preserve masked rows and return the activation dtype with first-order gradients.

    Args:
        hidden: Residual stream activations.
        kv: Packed key and value projections.
        weight_hidden: Learned hidden-stream scale.
        weight_embed: Learned key-stream scale.
        clamp_value: Lower bound before the square root.
        eps: Numerical stability term.
        image_token_mask: Optional Boolean mask for image positions.

    Returns:
        Updated residual streams in the input dtype.

    Notes:
        The optional image mask preserves selected input rows.
    """
    return _select_for_call(ENGRAM_GATE, device=hidden.device)(
        hidden, kv, weight_hidden, weight_embed, clamp_value, eps, image_token_mask,
    )


def engram_hash(
    tokens: torch.Tensor, multipliers: torch.Tensor, vocab_sizes: torch.Tensor,
    offsets: torch.Tensor, image_token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hash [tokens, ngram] histories; masked image rows return -1.

    Args:
        tokens: Per-token n-gram history.
        multipliers: Per-layer hash multipliers.
        vocab_sizes: Hash table sizes per layer and n-gram.
        offsets: Row offsets of the hash tables.
        image_token_mask: Optional Boolean mask for image positions.

    Returns:
        Global embedding indices arranged by layer and token.

    Notes:
        Image-mask entries are marked with -1. The TileKernels implementation uses
        the native hash outside the upstream signed-int64 product and input dtype limits.
    """
    return _select_for_call(ENGRAM_HASH, device=tokens.device)(
        tokens, multipliers, vocab_sizes, offsets, image_token_mask,
    )
