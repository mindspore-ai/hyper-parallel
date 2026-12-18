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
"""Configurable SigLIP2 vision encoder with AnyRes 2D position interpolation and TND attention."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hyper_parallel.components.functional.npu_fusion_attention import npu_fusion_attention_forward
from hyper_parallel.components.modules.vision.config import Siglip2VisionConfig


def _apply_activation(tensor: Tensor, activation: str) -> Tensor:
    """Apply the configured elementwise activation function."""
    if activation == "gelu_pytorch_tanh":
        return F.gelu(tensor, approximate="tanh")
    if activation == "gelu":
        return F.gelu(tensor, approximate="none")
    if activation == "silu":
        return F.silu(tensor)
    raise ValueError(f"unsupported activation: {activation!r}")


def normalize_grid_hw(image_grid_hw: Tensor | Sequence[Sequence[int]]) -> tuple[tuple[int, int], ...]:
    """Normalize per-image ``(grid_h, grid_w)`` metadata into a tuple of positive int pairs.

    Args:
        image_grid_hw: 2D tensor of shape ``[num_images, 2]`` or sequence of ``(h, w)`` pairs.

    Returns:
        Normalized ``((h_0, w_0), ...)`` tuple.

    Raises:
        ValueError: If the grid layout is empty, malformed, or contains non-positive dimensions.
    """
    if isinstance(image_grid_hw, Tensor):
        if image_grid_hw.ndim != 2 or image_grid_hw.shape[1] != 2:
            raise ValueError(
                f"image_grid_hw tensor must have shape [num_images, 2], got {tuple(image_grid_hw.shape)}"
            )
        rows = image_grid_hw.detach().cpu().tolist()
    else:
        rows = list(image_grid_hw)
    if not rows:
        raise ValueError("image_grid_hw must describe at least one image")
    normalized: list[tuple[int, int]] = []
    for index, pair in enumerate(rows):
        if len(pair) != 2:
            raise ValueError(f"image_grid_hw[{index}] must have length 2, got {pair!r}")
        height, width = int(pair[0]), int(pair[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"image_grid_hw[{index}] dimensions must be positive, got ({height}, {width})")
        normalized.append((height, width))
    return tuple(normalized)


def _compute_lengths_and_cu_seqlens(
    grid_hw: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Derive per-image patch counts and cumulative boundaries for packed attention."""
    lengths = tuple(height * width for height, width in grid_hw)
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    return lengths, tuple(cu)


class Siglip2VisionEmbeddings(nn.Module):
    """HF-key-compatible SigLIP2 Conv2d patch embedding and 2D-interpolated position table."""

    def __init__(self, config: Siglip2VisionConfig) -> None:
        """Create patch and 2D position embeddings matching HF SigLIP2 names."""
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_channels = config.num_channels
        self.patch_size = config.patch_size
        self.pos_grid_hw = config.pos_grid_hw
        self.num_positions = config.num_positions
        self.pos_interp_mode = config.pos_interp_mode
        self.pos_interp_antialias = config.pos_interp_antialias

        self.patch_embedding = nn.Conv2d(
            in_channels=self.num_channels,
            out_channels=self.hidden_size,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding="valid",
            bias=config.add_patchemb_bias,
        )
        self.position_embedding = nn.Embedding(self.num_positions, self.hidden_size)

    def _build_position_embeddings(
        self,
        grid_hw: tuple[tuple[int, int], ...],
        target_dtype: torch.dtype,
    ) -> Tensor:
        """Build per-patch 2D position embeddings with exact fast-path and FP32 interpolation.

        This method intentionally reads ``self.position_embedding.weight`` inside
        ``Siglip2VisionEmbeddings.forward`` so FSDP2 unshards the complete 2D table
        before spatial interpolation and reshards it immediately after.
        """
        pos_h, pos_w = self.pos_grid_hw
        base_weight = self.position_embedding.weight
        pos_2d: Tensor | None = None
        per_shape: dict[tuple[int, int], Tensor] = {}

        for height, width in grid_hw:
            key = (height, width)
            if key in per_shape:
                continue
            if key == (pos_h, pos_w):
                # Standard patch16-512 fast path: bitwise identical to HF without interpolation.
                per_shape[key] = base_weight.to(dtype=target_dtype)
                continue
            if pos_2d is None:
                pos_2d = (
                    base_weight.float()
                    .reshape(1, pos_h, pos_w, self.hidden_size)
                    .permute(0, 3, 1, 2)
                )
            interp = F.interpolate(
                pos_2d,
                size=(height, width),
                mode=self.pos_interp_mode,
                align_corners=False,
                antialias=self.pos_interp_antialias,
            )
            per_shape[key] = (
                interp.permute(0, 2, 3, 1)
                .reshape(height * width, self.hidden_size)
                .to(dtype=target_dtype)
            )
        return torch.cat([per_shape[key] for key in grid_hw], dim=0)

    def forward(
        self,
        pixel_values: Tensor,
        grid_hw: tuple[tuple[int, int], ...],
    ) -> Tensor:
        """Embed packed RGB patches and add 2D-interpolated position embeddings.

        Args:
            pixel_values: Packed patches of shape ``[total_patches, C_in, P, P]``.
            grid_hw: Normalized ``((h_0, w_0), ...)`` patch grid for every image.

        Returns:
            Embedded patch tokens of shape ``[total_patches, hidden_size]``.
        """
        expected_patches = sum(height * width for height, width in grid_hw)
        expected_patch_shape = (expected_patches, self.num_channels, self.patch_size, self.patch_size)
        if tuple(pixel_values.shape) != expected_patch_shape:
            raise ValueError(
                f"pixel_values must have shape {expected_patch_shape}, got {tuple(pixel_values.shape)}"
            )
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype)).flatten(1)
        pos_embeds = self._build_position_embeddings(grid_hw, patch_embeds.dtype)
        return patch_embeds + pos_embeds

    def forward_nchw(self, pixel_values_4d: Tensor) -> tuple[Tensor, tuple[tuple[int, int], ...]]:
        """Embed standard 4D ``[B, C_in, H, W]`` images into packed tokens for HF parity tests.

        Args:
            pixel_values_4d: Image batch of shape ``[B, C_in, H, W]`` where ``H`` and ``W``
                are divisible by ``patch_size``.

        Returns:
            Tuple of packed embedded tokens ``[B * h * w, hidden_size]`` and ``grid_hw``.
        """
        if pixel_values_4d.ndim != 4 or pixel_values_4d.shape[1] != self.num_channels:
            raise ValueError(
                f"pixel_values_4d must have shape [B, {self.num_channels}, H, W], "
                f"got {tuple(pixel_values_4d.shape)}"
            )
        batch_size, _, img_h, img_w = pixel_values_4d.shape
        if img_h % self.patch_size != 0 or img_w % self.patch_size != 0:
            raise ValueError(
                f"image spatial shape ({img_h}, {img_w}) must be divisible by patch_size={self.patch_size}"
            )
        grid_h, grid_w = img_h // self.patch_size, img_w // self.patch_size
        grid_hw = tuple((grid_h, grid_w) for _ in range(batch_size))
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = (
            self.patch_embedding(pixel_values_4d.to(dtype=target_dtype))
            .flatten(2)
            .transpose(1, 2)
            .reshape(batch_size * grid_h * grid_w, self.hidden_size)
        )
        pos_embeds = self._build_position_embeddings(grid_hw, patch_embeds.dtype)
        return patch_embeds + pos_embeds, grid_hw


class Siglip2VisionAttention(nn.Module):
    """Bidirectional packed-image self-attention preserving HF SigLIP2 projection names."""

    def __init__(self, config: Siglip2VisionConfig) -> None:
        """Create independent Q/K/V/O linear projections matching HF SigLIP2 keys."""
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5
        self.dropout = config.attention_dropout
        self.attention_backend = config.attention_backend
        self.npu_head_dim_align = config.npu_head_dim_align

        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True)

    def _run_npu_packed_attention(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        cu_seqlens: tuple[int, ...],
    ) -> Tensor:
        """Run bidirectional image-isolated attention in one NPU TND call."""
        pad = (-self.head_dim) % self.npu_head_dim_align if self.npu_head_dim_align > 1 else 0
        if pad > 0:
            # Zero-padding preserves inner products and softmax weights with the original scaling.
            query = F.pad(query, (0, pad))
            key = F.pad(key, (0, pad))
            value = F.pad(value, (0, pad))
        output, _ = npu_fusion_attention_forward(
            self,
            query.transpose(0, 1).unsqueeze(0),
            key.transpose(0, 1).unsqueeze(0),
            value.transpose(0, 1).unsqueeze(0),
            attention_mask=None,
            dropout=self.dropout if self.training else 0.0,
            scaling=self.scale,
            is_causal=False,
            sparse_mode=0,
            pre_tokens=2147483647,
            next_tokens=2147483647,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
        )
        output = output.squeeze(0)
        if pad > 0:
            output = output[..., :self.head_dim]
        return output

    def _run_sdpa_packed_attention(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        lengths: tuple[int, ...],
    ) -> Tensor:
        """Run per-image bidirectional SDPA over packed sequences."""
        dropout_p = self.dropout if self.training else 0.0
        outputs = []
        for q_seg, k_seg, v_seg in zip(query.split(lengths), key.split(lengths), value.split(lengths)):
            attn_out = F.scaled_dot_product_attention(  # pylint: disable=not-callable
                q_seg.transpose(0, 1).unsqueeze(0),
                k_seg.transpose(0, 1).unsqueeze(0),
                v_seg.transpose(0, 1).unsqueeze(0),
                dropout_p=dropout_p,
                is_causal=False,
                scale=self.scale,
            )
            outputs.append(attn_out.squeeze(0).transpose(0, 1))
        return torch.cat(outputs, dim=0)

    def _run_eager_packed_attention(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        lengths: tuple[int, ...],
    ) -> Tensor:
        """Run explicit FP32-softmax bidirectional attention per image for parity checks."""
        dropout_p = self.dropout if self.training else 0.0
        outputs = []
        for q_seg, k_seg, v_seg in zip(query.split(lengths), key.split(lengths), value.split(lengths)):
            q_h = q_seg.transpose(0, 1)
            k_h = k_seg.transpose(0, 1)
            v_h = v_seg.transpose(0, 1)
            scores = torch.matmul(q_h, k_h.transpose(-1, -2)) * self.scale
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q_h.dtype)
            if dropout_p > 0.0:
                probs = F.dropout(probs, p=dropout_p, training=True)
            outputs.append(torch.matmul(probs, v_h).transpose(0, 1))
        return torch.cat(outputs, dim=0)

    def forward(
        self,
        hidden_states: Tensor,
        lengths: tuple[int, ...],
        cu_seqlens: tuple[int, ...],
    ) -> Tensor:
        """Compute image-isolated bidirectional attention on packed patch tokens.

        Args:
            hidden_states: Packed tokens of shape ``[T, hidden_size]``.
            lengths: Patch count per packed image.
            cu_seqlens: Cumulative patch boundaries starting with ``0`` and ending with ``T``.

        Returns:
            Attended tokens of shape ``[T, hidden_size]``.
        """
        total_tokens = hidden_states.shape[0]
        query = self.q_proj(hidden_states).view(total_tokens, self.num_heads, self.head_dim)
        key = self.k_proj(hidden_states).view(total_tokens, self.num_heads, self.head_dim)
        value = self.v_proj(hidden_states).view(total_tokens, self.num_heads, self.head_dim)

        backend = self.attention_backend
        use_npu = (
            backend == "npu_flash"
            or (backend == "auto" and query.device.type == "npu" and query.dtype in (torch.float16, torch.bfloat16))
        )
        if use_npu:
            if query.device.type != "npu":
                raise RuntimeError("attention_backend='npu_flash' requires NPU tensors")
            attn_output = self._run_npu_packed_attention(query, key, value, cu_seqlens)
        elif backend == "eager":
            attn_output = self._run_eager_packed_attention(query, key, value, lengths)
        else:
            attn_output = self._run_sdpa_packed_attention(query, key, value, lengths)
        return self.out_proj(attn_output.reshape(total_tokens, self.hidden_size))


class Siglip2VisionMLP(nn.Module):
    """Two-layer feed-forward block matching HF SigLIP2 ``fc1`` / ``fc2`` keys."""

    def __init__(self, config: Siglip2VisionConfig) -> None:
        """Create the vision MLP projections."""
        super().__init__()
        self.activation = config.hidden_act
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=True)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=True)

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Apply ``fc1 -> activation -> fc2``."""
        return self.fc2(_apply_activation(self.fc1(hidden_states), self.activation))


class Siglip2EncoderLayer(nn.Module):
    """One pre-norm Vision Transformer layer matching HF SigLIP2 parameter paths."""

    def __init__(self, config: Siglip2VisionConfig) -> None:
        """Create layer norms, self-attention, and MLP."""
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = Siglip2VisionAttention(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = Siglip2VisionMLP(config)

    def forward(
        self,
        hidden_states: Tensor,
        lengths: tuple[int, ...],
        cu_seqlens: tuple[int, ...],
    ) -> Tensor:
        """Run pre-norm attention and MLP residual updates."""
        hidden_states = hidden_states + self.self_attn(self.layer_norm1(hidden_states), lengths, cu_seqlens)
        return hidden_states + self.mlp(self.layer_norm2(hidden_states))


class Siglip2Encoder(nn.Module):
    """Stack of SigLIP2 encoder layers exposing HyperParallel's checkpoint discovery contract."""

    def __init__(self, config: Siglip2VisionConfig) -> None:
        """Create the ``layers`` ModuleList under a ``gradient_checkpointing`` owner."""
        super().__init__()
        # Structural marker consumed by hyper_parallel.distributed.activation_checkpoint.
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList([Siglip2EncoderLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(
        self,
        hidden_states: Tensor,
        lengths: tuple[int, ...],
        cu_seqlens: tuple[int, ...],
    ) -> Tensor:
        """Run every encoder layer sequentially on packed image tokens."""
        for layer in self.layers:
            hidden_states = layer(hidden_states, lengths, cu_seqlens)
        return hidden_states


class Siglip2VisionTransformer(nn.Module):
    """Complete configurable SigLIP2 vision tower compatible with HF pretrained weights."""

    def __init__(self, config: Siglip2VisionConfig) -> None:
        """Build embeddings, encoder layers, and optional final post_layernorm."""
        super().__init__()
        self.config = config
        self.embeddings = Siglip2VisionEmbeddings(config)
        self.encoder = Siglip2Encoder(config)
        self.post_layernorm: nn.Module = (
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
            if config.use_post_layernorm
            else nn.Identity()
        )
        self.init_weights()

    @torch.no_grad()
    def init_weights(self) -> None:
        """Initialize parameters in-place following SigLIP2 normal/LayerNorm conventions."""
        std = self.config.initializer_range
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.LayerNorm):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        pixel_values: Tensor,
        image_grid_hw: Tensor | Sequence[Sequence[int]],
    ) -> Tensor:
        """Encode packed AnyRes image patches into vision hidden states.

        Args:
            pixel_values: Packed RGB patches of shape ``[total_patches, C_in, P, P]``.
            image_grid_hw: Per-image ``(grid_h, grid_w)`` pairs summing to ``total_patches``.

        Returns:
            Encoded patch representations of shape ``[total_patches, hidden_size]``.
        """
        grid_hw = normalize_grid_hw(image_grid_hw)
        lengths, cu_seqlens = _compute_lengths_and_cu_seqlens(grid_hw)
        hidden_states = self.embeddings(pixel_values, grid_hw)
        hidden_states = self.encoder(hidden_states, lengths, cu_seqlens)
        return self.post_layernorm(hidden_states)

    def forward_nchw(self, pixel_values_4d: Tensor) -> Tensor:
        """Encode standard 4D ``[B, C_in, H, W]`` images into ``[B, h * w, hidden_size]``.

        Args:
            pixel_values_4d: Fixed-resolution image batch for standalone HF parity verification.

        Returns:
            Tensor of shape ``[B, (H // P) * (W // P), hidden_size]``.
        """
        hidden_states, grid_hw = self.embeddings.forward_nchw(pixel_values_4d)
        lengths, cu_seqlens = _compute_lengths_and_cu_seqlens(grid_hw)
        hidden_states = self.encoder(hidden_states, lengths, cu_seqlens)
        hidden_states = self.post_layernorm(hidden_states)
        batch_size = pixel_values_4d.shape[0]
        return hidden_states.reshape(batch_size, lengths[0], self.config.hidden_size)

    def estimate_image_flops(self, num_patches: int) -> float:
        """Estimate matrix FLOPs for one image of ``num_patches`` tokens."""
        width = self.config.hidden_size
        inter = self.config.intermediate_size
        layers = self.config.num_hidden_layers
        quadratic = 4.0 * width * (num_patches ** 2)
        linear = (8.0 * width * width + 4.0 * width * inter) * num_patches
        return float(layers * (quadratic + linear))


__all__ = [
    "Siglip2Encoder",
    "Siglip2EncoderLayer",
    "Siglip2VisionAttention",
    "Siglip2VisionEmbeddings",
    "Siglip2VisionMLP",
    "Siglip2VisionTransformer",
    "normalize_grid_hw",
]
