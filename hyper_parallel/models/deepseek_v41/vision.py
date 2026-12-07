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
"""Training-capable DeepSeek-V4.1 native vision tower and 3x3 aligner."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from torch.nn import functional

from hyper_parallel.components.modules.common.spatial_merge_projector import SpatialMergeProjectorModule
from hyper_parallel.components.modules.common.rms_norm import RMSNormModule
from hyper_parallel.components.functional.npu_fusion_attention import npu_fusion_attention_forward
from hyper_parallel.components.modules.mlp import W1W2SwiGLUMLPModule


def _vision_cos_sin(
        grid_height: int,
        grid_width: int,
        rope_dim: int,
        rope_theta: float,
        device: torch.device,
        *,
        patch_start: int = 0,
        patch_count: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build DeepSeek's flattened 2D RoPE coefficients for one image grid."""
    inverse_frequency = 1.0 / (
        rope_theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim)
    )
    count = grid_height * grid_width if patch_count is None else patch_count
    positions = torch.arange(patch_start, patch_start + count, device=device)
    frequencies = torch.stack((positions // grid_width, positions % grid_width), dim=-1).unsqueeze(-1).float()
    frequencies = (frequencies * inverse_frequency).flatten(1)
    return frequencies.cos().unsqueeze(1), frequencies.sin().unsqueeze(1)


def _apply_vision_rotary(
        tensor: torch.Tensor,
        cosine: torch.Tensor,
        sine: torch.Tensor,
) -> torch.Tensor:
    """Apply the released split-half 2D RoPE convention to vision Q or K."""
    data_type = tensor.dtype
    first_half, second_half = tensor.float().chunk(2, dim=-1)
    return torch.cat((first_half * cosine - second_half * sine, second_half * cosine + first_half * sine), dim=-1).to(
        data_type
    )


def _npu_vision_attention(
        module: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
) -> torch.Tensor:
    """Run bidirectional fused attention on canonical BNSD tensors."""
    output, _ = npu_fusion_attention_forward(
        module, query, key, value, attention_mask=None,
        dropout=0.0, scaling=query.shape[-1] ** -0.5,
        is_causal=False, sparse_mode=0,
        pre_tokens=2147483647, next_tokens=2147483647,
    )
    return output


def _vision_attention(
        module: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_length: int | None = None,
) -> torch.Tensor:
    """Attend one image without materializing its padding mask.

    Args:
        module: Owning vision attention module.
        query: Query rows in sequence/head/dimension order, including padding.
        key: Key rows in the same order.
        value: Value rows in the same order.
        key_length: Valid key/value prefix length, or None for a complete image.

    Returns:
        Attended rows in sequence/head/dimension order.
    """
    if key_length is not None:
        key = key[:key_length]
        value = value[:key_length]
    heads, head_dim = query.shape[1:]
    # Canonical singleton strides are required by native attention entry points.
    query = query.transpose(0, 1).contiguous().view(1, heads, query.shape[0], head_dim)
    key = key.transpose(0, 1).contiguous().view(1, heads, key.shape[0], head_dim)
    value = value.transpose(0, 1).contiguous().view(1, heads, value.shape[0], head_dim)
    if query.device.type == "npu":
        return _npu_vision_attention(module, query, key, value).squeeze(0)
    output = functional.scaled_dot_product_attention(  # pylint: disable=not-callable
        query, key, value, is_causal=False,
    )
    return output.squeeze(0).transpose(0, 1)


def _vision_packed_attention(module: nn.Module, query: torch.Tensor, key: torch.Tensor,
                             value: torch.Tensor, lengths: tuple[int, ...]) -> torch.Tensor:
    """Attend independent image sequences in one native TND call."""
    if query.device.type == "npu":
        ends = [0]
        for length in lengths:
            ends.append(ends[-1] + length)
        output, _ = npu_fusion_attention_forward(
            module, query.transpose(0, 1).unsqueeze(0), key.transpose(0, 1).unsqueeze(0),
            value.transpose(0, 1).unsqueeze(0), attention_mask=None,
            dropout=0.0, scaling=query.shape[-1] ** -0.5, is_causal=False,
            sparse_mode=0, pre_tokens=2147483647, next_tokens=2147483647,
            cu_seqlens_q=ends, cu_seqlens_kv=ends,
        )
        return output.squeeze(0)
    return torch.cat([_vision_attention(module, q, k, v) for q, k, v in
                      zip(query.split(lengths), key.split(lengths), value.split(lengths))], dim=0)


class DeepseekV41VisionRMSNorm(RMSNormModule):
    """Retain vision scales in FP32 and round after affine multiplication."""

    rms_norm_cast_order = "after_weight"
    fp32_weight = True
    fp32_parameter_names = ("weight",)

    def __init__(self, hidden_size: int, eps: float = 1.0e-6) -> None:
        """Initialize the vision direct scale in FP32."""
        super().__init__(hidden_size=hidden_size, eps=eps)
        self.float()

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> DeepseekV41VisionRMSNorm:
        """Preserve loaded FP32 scales and gradients during model dtype conversion."""
        protected = {id(self.weight)}
        if self.weight.grad is not None:
            protected.add(id(self.weight.grad))

        def preserve_scale(tensor: torch.Tensor) -> torch.Tensor:
            """Move protected tensors without rounding their loaded values."""
            converted = fn(tensor)
            if id(tensor) not in protected or converted.dtype == torch.float32:
                return converted
            return (converted.float() if tensor.is_meta
                    else tensor.to(device=converted.device, dtype=torch.float32))

        return super()._apply(preserve_scale, recurse=recurse)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Normalize and scale in FP32 before restoring the activation dtype.

        Args:
            hidden_states: Activations normalized over their final dimension.

        Returns:
            Scaled normalized activations in the input dtype.
        """
        values = hidden_states.float()
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(hidden_states.dtype)


class DeepseekV41VisionPatchEmbed(nn.Module):
    """Project flattened RGB patches into the vision hidden space."""

    def __init__(self, patch_size: int, hidden_size: int) -> None:
        """Create the released linear patch projection."""
        super().__init__()
        self.proj = nn.Linear(3 * patch_size ** 2, hidden_size)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Embed ``[patches, 3, patch, patch]`` RGB patches."""
        if patches.ndim != 4 or patches.shape[1] != 3:
            raise ValueError(f"pixel patches must have shape [N, 3, P, P], got {tuple(patches.shape)}")
        return self.proj(patches.flatten(1).to(self.proj.weight.dtype))


class DeepseekV41VisionAttention(nn.Module):
    """Bidirectional full-image attention with DeepSeek 2D RoPE."""

    def __init__(self, hidden_size: int, num_attention_heads: int) -> None:
        """Create fused QKV and output projections.

        Args:
            hidden_size: Vision hidden dimension.
            num_attention_heads: Number of equal-size attention heads.
        """
        super().__init__()
        if hidden_size % num_attention_heads:
            raise ValueError("vision hidden_size must divide evenly into num_attention_heads")
        self.num_attention_heads = num_attention_heads
        self.head_dim = hidden_size // num_attention_heads
        # Keep the released checkpoint names (wqkv / wo) stable for future
        # full-checkpoint loading.
        self.wqkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.wo = nn.Linear(hidden_size, hidden_size)

    def forward(
            self,
            hidden_states: torch.Tensor,
            cosine: torch.Tensor,
            sine: torch.Tensor,
    ) -> torch.Tensor:
        """Run full bidirectional attention for one image's patch sequence."""
        token_count = hidden_states.shape[0]
        query, key, value = (
            value.view(token_count, self.num_attention_heads, self.head_dim)
            for value in self.wqkv(hidden_states).chunk(3, dim=-1)
        )
        query = _apply_vision_rotary(query, cosine, sine)
        key = _apply_vision_rotary(key, cosine, sine)
        attention_output = _vision_attention(self, query, key, value)
        return self.wo(attention_output.reshape(token_count, -1))


class DeepseekV41VisionBlock(nn.Module):
    """One pre-normalized full-attention vision Transformer block."""

    def __init__(self, hidden_size: int, num_attention_heads: int, intermediate_size: int) -> None:
        """Create a released V4.1 vision block."""
        super().__init__()
        self.norm1 = DeepseekV41VisionRMSNorm(hidden_size=hidden_size, eps=1e-6)
        self.attn = DeepseekV41VisionAttention(hidden_size, num_attention_heads)
        self.norm2 = DeepseekV41VisionRMSNorm(hidden_size=hidden_size, eps=1e-6)
        self.mlp = W1W2SwiGLUMLPModule(config=SimpleNamespace(
            hidden_size=hidden_size, intermediate_size=intermediate_size, bias=False))

    def forward(
            self,
            hidden_states: torch.Tensor,
            cosine: torch.Tensor,
            sine: torch.Tensor,
    ) -> torch.Tensor:
        """Apply attention then MLP residual updates."""
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cosine, sine)
        return hidden_states + self.mlp(self.norm2(hidden_states))


class DeepseekV41VisionTower(nn.Module):
    """DeepSeek V4.1 ViT over one independently processed image grid."""

    def __init__(self, config: Any) -> None:
        """Create the configured vision tower from V4.1 extension fields."""
        super().__init__()
        # Let the model-owned checkpoint policy discover every vision block.
        self.gradient_checkpointing = False
        self.hidden_size = int(config.v41_vision_hidden_size)
        self.patch_size = int(config.v41_vision_patch_size)
        self.num_attention_heads = int(config.v41_vision_num_attention_heads)
        self.rope_theta = float(config.v41_vision_rope_theta)
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("V4.1 vision hidden_size must be divisible by its attention head count")
        self.rope_dim = self.hidden_size // self.num_attention_heads // 2
        if self.rope_dim <= 0 or self.rope_dim % 2:
            raise ValueError("V4.1 vision RoPE dimension must be a positive even number")
        self.patch_embed = DeepseekV41VisionPatchEmbed(self.patch_size, self.hidden_size)
        self.blocks = nn.ModuleList([
            DeepseekV41VisionBlock(
                self.hidden_size,
                self.num_attention_heads,
                int(config.v41_vision_intermediate_size),
            )
            for _ in range(int(config.v41_vision_num_hidden_layers))
        ])
        self.norm = DeepseekV41VisionRMSNorm(hidden_size=self.hidden_size, eps=1e-6)

    def forward(self, patches: torch.Tensor, grid_height: int, grid_width: int) -> torch.Tensor:
        """Encode one image's raster-order ViT patches.

        Args:
            patches: Normalized RGB patches in raster order.
            grid_height: Number of ViT patch rows.
            grid_width: Number of ViT patch columns.

        Returns:
            Vision features with one row per input patch.
        """
        expected_patches = grid_height * grid_width
        if expected_patches <= 0 or patches.shape[0] != expected_patches:
            raise ValueError(
                "vision patch count must equal grid_height * grid_width; "
                f"got patches={patches.shape[0]}, grid=({grid_height}, {grid_width})"
            )
        hidden_states = self.patch_embed(patches)
        cosine, sine = _vision_cos_sin(grid_height, grid_width, self.rope_dim, self.rope_theta, hidden_states.device)
        for block in self.blocks:
            hidden_states = block(hidden_states, cosine, sine)
        return self.norm(hidden_states)


class DeepseekV41VisionAligner(SpatialMergeProjectorModule):
    """Pixel-unshuffle 3x3 (or configured) ViT features into LLM hidden rows."""

    def __init__(self, config: Any) -> None:
        """Create the released two-layer aligner."""
        super().__init__(config=SimpleNamespace(
            input_size=int(config.v41_vision_hidden_size), hidden_size=int(config.hidden_size),
            output_size=int(config.hidden_size), downsample_ratio=int(config.v41_vision_downsample_ratio), bias=True,
        ))


__all__ = [
    "DeepseekV41VisionAligner",
    "DeepseekV41VisionTower",
    "DeepseekV41VisionRMSNorm",
]
