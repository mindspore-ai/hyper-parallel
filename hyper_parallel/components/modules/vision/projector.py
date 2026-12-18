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
"""HY4-Flash Perception-style spatial-merge Conv2d projector."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hyper_parallel.components.modules.vision.config import PerceptionProjectorConfig
from hyper_parallel.components.modules.vision.siglip2_encoder import normalize_grid_hw


def compute_merged_grid_hw(
    height: int,
    width: int,
    spatial_merge_size: int,
    *,
    allow_spatial_pad: bool = False,
) -> tuple[int, int]:
    """Compute post-merge ``(out_h, out_w)`` grid size for one image.

    Args:
        height: Input ViT patch rows.
        width: Input ViT patch columns.
        spatial_merge_size: Spatial downsampling factor ``s``.
        allow_spatial_pad: Whether non-divisible grids are right/bottom zero-padded.

    Returns:
        Merged ``(out_h, out_w)`` tuple.

    Raises:
        ValueError: If dimensions are non-positive or not divisible when padding is disallowed.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"image grid must be positive, got ({height}, {width})")
    if spatial_merge_size <= 0:
        raise ValueError(f"spatial_merge_size must be positive, got {spatial_merge_size}")
    if not allow_spatial_pad and (height % spatial_merge_size != 0 or width % spatial_merge_size != 0):
        raise ValueError(
            f"image grid ({height}, {width}) must be divisible by spatial_merge_size={spatial_merge_size} "
            "when allow_spatial_pad=False"
        )
    return (
        (height + spatial_merge_size - 1) // spatial_merge_size,
        (width + spatial_merge_size - 1) // spatial_merge_size,
    )


def compute_image_token_count(
    height: int,
    width: int,
    spatial_merge_size: int,
    *,
    use_image_newline: bool = True,
    allow_spatial_pad: bool = False,
) -> int:
    """Return the exact number of LLM tokens produced for one image grid.

    Args:
        height: Input ViT patch rows.
        width: Input ViT patch columns.
        spatial_merge_size: Spatial downsampling factor ``s``.
        use_image_newline: Whether one ``image_newline`` token is appended to each merged row.
        allow_spatial_pad: Whether non-divisible grids are zero-padded on right/bottom.

    Returns:
        Exact number of visual embeddings emitted into the language model sequence.
    """
    out_h, out_w = compute_merged_grid_hw(
        height, width, spatial_merge_size, allow_spatial_pad=allow_spatial_pad
    )
    return out_h * (out_w + int(use_image_newline))


class VisionRMSNorm(nn.Module):
    """Self-contained FP32-variance RMSNorm with zero external package dependencies."""

    def __init__(self, hidden_size: int, eps: float = 1.0e-6) -> None:
        """Initialize the direct-scale RMSNorm weight."""
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden_states: Tensor) -> Tensor:
        """Normalize along the last dimension in FP32 and scale in input dtype."""
        values = hidden_states.float()
        normalized = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return normalized.to(dtype=hidden_states.dtype) * self.weight.to(dtype=hidden_states.dtype)


def _build_projector_norm(norm_type: str, hidden_size: int, eps: float) -> nn.Module:
    """Construct the configured pre-projection normalization layer."""
    if norm_type == "rms_norm":
        return VisionRMSNorm(hidden_size, eps=eps)
    if norm_type == "layer_norm":
        return nn.LayerNorm(hidden_size, eps=eps)
    if norm_type == "none":
        return nn.Identity()
    raise ValueError(f"unsupported projector norm_type: {norm_type!r}")


def _build_projector_activation(activation: str) -> nn.Module:
    """Construct the configured activation module between ``conv1`` and ``conv2``."""
    if activation == "gelu":
        return nn.GELU(approximate="none")
    if activation == "gelu_pytorch_tanh":
        return nn.GELU(approximate="tanh")
    if activation == "silu":
        return nn.SiLU()
    raise ValueError(f"unsupported projector activation: {activation!r}")


class PerceptionConvProjector(nn.Module):
    """HY4-Flash Perception-style spatial-merge projector with configurable intermediate width ``D``.

    Applies ``norm -> Conv2d(k=s, stride=s, C -> D) -> act -> Conv2d(k=1, stride=1, D -> H_llm)``
    and optionally appends a learnable ``image_newline`` token at the end of each merged row.
    The entire projector must be wrapped as a single FSDP child unit so grouping multiple image
    resolutions inside ``forward`` executes exactly one FSDP unshard/reshard per forward call.
    """

    def __init__(self, input_hidden_size: int, config: PerceptionProjectorConfig) -> None:
        """Create the normalization, 2D convolutions, and optional row-newline parameter."""
        super().__init__()
        if config.output_hidden_size is None:
            raise ValueError("projector.output_hidden_size must be specified or inferred from text_config.hidden_size")
        self.config = config
        self.input_hidden_size = input_hidden_size
        self.hidden_size = config.mlp_hidden_size
        self.output_hidden_size = config.output_hidden_size
        self.spatial_merge_size = config.spatial_merge_size
        self.allow_spatial_pad = config.allow_spatial_pad
        self.use_image_newline = config.use_image_newline

        self.norm = _build_projector_norm(config.norm_type, input_hidden_size, config.norm_eps)
        self.conv1 = nn.Conv2d(
            in_channels=input_hidden_size,
            out_channels=config.mlp_hidden_size,
            kernel_size=config.spatial_merge_size,
            stride=config.spatial_merge_size,
            padding=0,
            bias=config.bias,
        )
        self.act = _build_projector_activation(config.activation)
        self.conv2 = nn.Conv2d(
            in_channels=config.mlp_hidden_size,
            out_channels=config.output_hidden_size,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=config.bias,
        )
        if config.use_image_newline:
            self.image_newline: nn.Parameter | None = nn.Parameter(torch.empty(config.output_hidden_size))
        else:
            self.register_parameter("image_newline", None)
        self.init_weights()

    @torch.no_grad()
    def init_weights(self) -> None:
        """Initialize projector convolutions, norm scales, and optional ``image_newline``."""
        std = self.config.initializer_range
        for conv in (self.conv1, self.conv2):
            nn.init.normal_(conv.weight, mean=0.0, std=std)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)
        if isinstance(self.norm, VisionRMSNorm):
            nn.init.ones_(self.norm.weight)
        elif isinstance(self.norm, nn.LayerNorm):
            if self.norm.weight is not None:
                nn.init.ones_(self.norm.weight)
            if self.norm.bias is not None:
                nn.init.zeros_(self.norm.bias)
        if self.image_newline is not None:
            nn.init.normal_(self.image_newline, mean=0.0, std=std)

    def output_token_count(self, height: int, width: int) -> int:
        """Return projected token count for one image of shape ``(height, width)``."""
        return compute_image_token_count(
            height,
            width,
            self.spatial_merge_size,
            use_image_newline=self.use_image_newline,
            allow_spatial_pad=self.allow_spatial_pad,
        )

    def forward(
        self,
        hidden_states: Tensor,
        image_grid_hw: Tensor | Sequence[Sequence[int]],
    ) -> tuple[Tensor, tuple[tuple[int, int], ...]]:
        """Project packed vision patch features into LLM hidden representations.

        Args:
            hidden_states: Packed ViT features of shape ``[total_patches, C]``.
            image_grid_hw: Per-image ``(grid_h, grid_w)`` pairs summing to ``total_patches``.

        Returns:
            Tuple of projected features ``[total_out_tokens, H_llm]`` and per-image merged
            ``((out_h, out_w), ...)`` grid shapes.
        """
        grid_hw = normalize_grid_hw(image_grid_hw)
        lengths = tuple(height * width for height, width in grid_hw)
        if hidden_states.ndim != 2 or hidden_states.shape != (sum(lengths), self.input_hidden_size):
            raise ValueError(
                f"projector input must have shape ({sum(lengths)}, {self.input_hidden_size}), "
                f"got {tuple(hidden_states.shape)}"
            )

        conv_dtype = self.conv1.weight.dtype
        normalized = self.norm(hidden_states).to(dtype=conv_dtype)
        slices = normalized.split(lengths, dim=0)

        # Group identically sized images so Conv2d executes one batched kernel per unique resolution.
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        merged_grids: list[tuple[int, int]] = []
        for idx, (height, width) in enumerate(grid_hw):
            merged_grids.append(
                compute_merged_grid_hw(
                    height, width, self.spatial_merge_size, allow_spatial_pad=self.allow_spatial_pad
                )
            )
            buckets[(height, width)].append(idx)

        projected_per_image: list[Tensor | None] = [None] * len(grid_hw)
        merge_s = self.spatial_merge_size
        for (height, width), indices in buckets.items():
            batch_grids = [
                slices[idx].reshape(height, width, self.input_hidden_size).permute(2, 0, 1)
                for idx in indices
            ]
            batch_4d = torch.stack(batch_grids, dim=0)
            pad_h = (-height) % merge_s
            pad_w = (-width) % merge_s
            if pad_h > 0 or pad_w > 0:
                batch_4d = F.pad(batch_4d, (0, pad_w, 0, pad_h))
            out_4d = self.conv2(self.act(self.conv1(batch_4d)))
            out_hwc = out_4d.permute(0, 2, 3, 1)  # [B_g, out_h, out_w, H_llm]
            if self.image_newline is not None:
                newline = self.image_newline.to(dtype=out_hwc.dtype).view(1, 1, 1, self.output_hidden_size)
                newline = newline.expand(out_hwc.shape[0], out_hwc.shape[1], 1, self.output_hidden_size)
                out_hwc = torch.cat((out_hwc, newline), dim=2)
            out_rows = out_hwc.reshape(out_hwc.shape[0], -1, self.output_hidden_size)
            for local_pos, idx in enumerate(indices):
                projected_per_image[idx] = out_rows[local_pos]

        return torch.cat(projected_per_image, dim=0), tuple(merged_grids)


__all__ = [
    "PerceptionConvProjector",
    "VisionRMSNorm",
    "compute_image_token_count",
    "compute_merged_grid_hw",
]
