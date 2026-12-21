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
"""Qwen4 vision blocks using HyperParallel rotary and vision attention operators."""

from typing import Any

import torch
from torch import nn
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoePreTrainedModel,
    Qwen4MoeVisionModel as HFVisionModel,
)

from hyper_parallel.components.ops import rope, vision_attention
from hyper_parallel.models.materialization import register_rebuildable_buffer


class _PatchEmbedding(nn.Module):
    """Project the flattened video patches in their original order."""

    def __init__(self, config: Qwen4MoeVisionConfig) -> None:
        super().__init__()
        kernel = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nn.Conv3d(config.in_channels, config.hidden_size, kernel, stride=kernel)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Project independent patches.

        Args:
            pixels: Flattened temporal and spatial patches.
        """
        patches = pixels.reshape(-1, self.proj.in_channels, *self.proj.kernel_size)
        return self.proj(patches.to(self.proj.weight.dtype)).flatten(1)


class _AxialPositions(nn.Module):
    """Build split-half rotation tables for the two spatial axes."""

    def __init__(self, config: Qwen4MoeVisionConfig) -> None:
        super().__init__()
        width = config.hidden_size // config.num_heads // 2
        base = config.rope_parameters["rope_theta"]
        freq = 1.0 / (base ** (torch.arange(0, width, 2, device="cpu").float() / width))
        register_rebuildable_buffer(self, "inv_freq", value=freq, persistent=False)

    def forward(self, hidden: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return axial RoPE tables.

        Args:
            hidden: Patch features.
            positions: Height and width indices for each patch.
        """
        angles = positions.float().unsqueeze(-1) * self.inv_freq.to(hidden.device).float()
        angles = angles.flatten(1).repeat(1, 2)
        return angles.cos(), angles.sin()


class _VisionAttention(nn.Module):
    """Keep each frame isolated while running HP bidirectional attention."""

    def __init__(self, config: Qwen4MoeVisionConfig) -> None:
        super().__init__()
        width = config.hidden_size
        self.heads = config.num_heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, positions: tuple, lengths: list[int]) -> torch.Tensor:
        """Run independent noncausal attention blocks.

        Args:
            x: Concatenated patches.
            positions: Axial cosine and sine tables.
            lengths: Patch counts per frame.
        """
        q, k, v = self.qkv(x).reshape(x.shape[0], 3, self.heads, -1).unbind(1)
        cos, sin = (table.unsqueeze(1) for table in positions)
        q = rope(q.float(), cos, sin).to(v.dtype)
        k = rope(k.float(), cos, sin).to(v.dtype)
        streams = [tensor.transpose(0, 1).unsqueeze(0).split(lengths, dim=2) for tensor in (q, k, v)]
        outputs = [vision_attention(*frame).squeeze(0) for frame in zip(*streams)]
        return self.proj(torch.cat(outputs).flatten(1))


class _VisionMLP(nn.Module):
    """Project patch features before or after spatial merging."""

    def __init__(self, config: Qwen4MoeVisionConfig, *, merge: bool = False) -> None:
        super().__init__()
        width = config.hidden_size
        self.norm = nn.LayerNorm(width, eps=1e-6) if merge else nn.Identity()
        if merge:
            width *= config.spatial_merge_size ** 2
        inner = width if merge else config.intermediate_size
        self.linear_fc1 = nn.Linear(width, inner)
        self.linear_fc2 = nn.Linear(inner, config.out_hidden_size if merge else width)
        self.activation = nn.GELU(approximate="none" if merge or config.hidden_act == "gelu" else "tanh")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Merge adjacent patches when configured.

        Args:
            x: Patch features in spatial merge order.
        """
        features = self.norm(x).reshape(-1, self.linear_fc1.in_features)
        return self.linear_fc2(self.activation(self.linear_fc1(features)))


class _VisionBlock(nn.Module):
    """Pre-normalized image encoder block."""

    def __init__(self, config: Qwen4MoeVisionConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = _VisionAttention(config)
        self.mlp = _VisionMLP(config)

    def forward(self, x: torch.Tensor, frame_lengths: list[int], position_embeddings: tuple,
                **kwargs: Any) -> torch.Tensor:
        """Attend within frame boundaries and update patch embeddings.

        Args:
            x: Patch features.
            frame_lengths: Number of patches in each frame.
            position_embeddings: Vision rotary tables.
            **kwargs: Additional encoder metadata.
        """
        del kwargs
        x = x + self.attn(self.norm1(x), position_embeddings, frame_lengths)
        return x + self.mlp(self.norm2(x))


class Qwen4VisionModel(HFVisionModel):
    """Reuse HF grid preprocessing and output conventions with local compute blocks."""

    _can_record_outputs = {"hidden_states": _VisionBlock}

    def __init__(self, config: Qwen4MoeVisionConfig) -> None:
        """Construct projections, axial positions and attention blocks once."""
        Qwen4MoePreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.spatial_merge_size = config.spatial_merge_size
        self.spatial_merge_unit = config.spatial_merge_size ** 2
        self.patch_size = config.patch_size
        self.patch_embed = _PatchEmbedding(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings ** 0.5)
        self.interpolation_align_corners = True
        self.interpolation_mode = "bilinear"
        self.rotary_emb = _AxialPositions(config)
        self.blocks = nn.ModuleList(_VisionBlock(config) for _ in range(config.depth))
        self.merger = _VisionMLP(config, merge=True)
        self.gradient_checkpointing = False
        self.post_init()

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs: Any) -> Any:
        """Compute attention split sizes once for the whole encoder.

        Args:
            hidden_states: Flattened input patches.
            grid_thw: Frame counts and spatial dimensions per image or video.
            **kwargs: Additional vision metadata.
        """
        lengths = [h * w for t, h, w in grid_thw.tolist() for _ in range(t)]
        return super().forward(hidden_states, grid_thw, frame_lengths=lengths, **kwargs)
