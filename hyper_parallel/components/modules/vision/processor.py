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
"""AnyRes and fixed-resolution SigLIP2 image preprocessing and micro-batch collation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from hyper_parallel.components.modules.vision.config import Siglip2VisionConfig
from hyper_parallel.components.modules.vision.projector import compute_image_token_count


class AnyResSiglip2ImageProcessor:
    """Resize, normalize, and patchify RGB images for :class:`PluggableVisionModule`.

    Uses standard SigLIP2 normalization (``mean=0.5, std=0.5`` after scaling ``[0, 255]``
    pixels to ``[0, 1]``) and aligns resized dimensions to positive multiples of
    ``patch_size * spatial_merge_size``.
    """

    def __init__(
        self,
        config: Siglip2VisionConfig,
        *,
        anyres_enabled: bool = True,
        image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        image_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    ) -> None:
        """Configure fixed-resolution or AnyRes dynamic-resolution preprocessing."""
        self.config = config
        self.anyres_enabled = bool(anyres_enabled)
        self.patch_size = config.patch_size
        self.spatial_merge_size = config.projector.spatial_merge_size
        self.use_image_newline = config.projector.use_image_newline
        self.allow_spatial_pad = config.projector.allow_spatial_pad
        self.max_image_size = config.anyres_max_image_size
        self.image_mean = image_mean
        self.image_std = image_std

    def _compute_target_hw(self, height: int, width: int) -> tuple[int, int]:
        """Compute aligned ``(target_h, target_w)`` in pixels."""
        if height <= 0 or width <= 0:
            raise ValueError(f"input image dimensions must be positive, got ({height}, {width})")
        if not self.anyres_enabled:
            pos_h, pos_w = self.config.pos_grid_hw
            return pos_h * self.patch_size, pos_w * self.patch_size

        stride = self.patch_size * self.spatial_merge_size
        max_aligned = max(stride, (self.max_image_size // stride) * stride)
        longest = max(height, width)
        scale = min(1.0, max_aligned / float(longest))
        scaled_h = height * scale
        scaled_w = width * scale
        target_h = max(stride, min(max_aligned, int(round(scaled_h / stride)) * stride))
        target_w = max(stride, min(max_aligned, int(round(scaled_w / stride)) * stride))
        return target_h, target_w

    @staticmethod
    def _to_chw_float(image: Any) -> Tensor:
        """Convert a ``[C, H, W]``/``[H, W, C]`` tensor or array-like image to float32 ``[3, H, W]``."""
        if isinstance(image, Tensor):
            tensor = image
        else:
            tensor = torch.as_tensor(image)
        if tensor.ndim != 3:
            raise ValueError(f"image must be 3D (CHW or HWC), got shape {tuple(tensor.shape)}")
        if tensor.shape[0] == 3:
            chw = tensor
        elif tensor.shape[-1] == 3:
            chw = tensor.permute(2, 0, 1)
        else:
            raise ValueError(f"expected 3 RGB channels in CHW or HWC order, got shape {tuple(tensor.shape)}")
        chw = chw.to(dtype=torch.float32)
        if tensor.dtype == torch.uint8 or float(chw.max().item()) > 1.0:
            chw = chw / 255.0
        return chw

    def preprocess_one(self, image: Any) -> tuple[Tensor, tuple[int, int], int]:
        """Preprocess a single RGB image into raster-order patches.

        Returns:
            Tuple ``(patches [h*w, 3, P, P], (h, w), llm_token_count)``.
        """
        chw = self._to_chw_float(image)
        _, height, width = chw.shape
        target_h, target_w = self._compute_target_hw(height, width)
        if (height, width) != (target_h, target_w):
            chw = F.interpolate(
                chw.unsqueeze(0),
                size=(target_h, target_w),
                mode="bicubic",
                align_corners=False,
            ).squeeze(0).clamp(0.0, 1.0)
        mean = torch.tensor(self.image_mean, dtype=chw.dtype, device=chw.device).view(3, 1, 1)
        std = torch.tensor(self.image_std, dtype=chw.dtype, device=chw.device).view(3, 1, 1)
        chw = (chw - mean) / std

        patch_size = self.patch_size
        grid_h = target_h // patch_size
        grid_w = target_w // patch_size
        patches = (
            chw.reshape(3, grid_h, patch_size, grid_w, patch_size)
            .permute(1, 3, 0, 2, 4)
            .reshape(grid_h * grid_w, 3, patch_size, patch_size)
            .contiguous()
        )
        token_count = compute_image_token_count(
            grid_h,
            grid_w,
            self.spatial_merge_size,
            use_image_newline=self.use_image_newline,
            allow_spatial_pad=self.allow_spatial_pad,
        )
        return patches, (grid_h, grid_w), token_count

    def __call__(self, images: Sequence[Any]) -> dict[str, Any]:
        """Preprocess a sequence of images into packed ``pixel_values`` and ``image_grid_hw``."""
        if not images:
            return {"pixel_values": None, "image_grid_hw": None, "image_token_counts": ()}
        patch_list: list[Tensor] = []
        grid_list: list[tuple[int, int]] = []
        token_counts: list[int] = []
        for image in images:
            patches, grid_hw, count = self.preprocess_one(image)
            patch_list.append(patches)
            grid_list.append(grid_hw)
            token_counts.append(count)
        return {
            "pixel_values": torch.cat(patch_list, dim=0),
            "image_grid_hw": torch.tensor(grid_list, dtype=torch.long),
            "image_token_counts": tuple(token_counts),
        }


def collate_vision_fields(samples: Sequence[Mapping[str, Any]]) -> dict[str, Tensor | None]:
    """Concatenate variable-image ``pixel_values`` and ``image_grid_hw`` across a micro-batch.

    Args:
        samples: Sample mappings optionally containing ``pixel_values`` and ``image_grid_hw``.

    Returns:
        Dict with concatenated ``pixel_values`` and ``image_grid_hw``, or ``None`` values
        when every sample in the micro-batch is text-only.
    """
    pixel_chunks: list[Tensor] = []
    grid_chunks: list[Tensor] = []
    for sample in samples:
        pixels = sample.get("pixel_values")
        grids = sample.get("image_grid_hw")
        has_pixels = pixels is not None and pixels.numel() > 0
        has_grids = grids is not None and grids.numel() > 0
        if has_pixels != has_grids:
            raise ValueError("sample has inconsistent pixel_values and image_grid_hw presence")
        if has_pixels:
            pixel_chunks.append(pixels)
            grid_chunks.append(grids.to(dtype=torch.long))
    if not pixel_chunks:
        return {"pixel_values": None, "image_grid_hw": None}
    return {
        "pixel_values": torch.cat(pixel_chunks, dim=0),
        "image_grid_hw": torch.cat(grid_chunks, dim=0),
    }


__all__ = [
    "AnyResSiglip2ImageProcessor",
    "collate_vision_fields",
]
