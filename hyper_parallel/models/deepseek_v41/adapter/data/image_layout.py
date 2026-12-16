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
"""Prepare image geometry and local row indices for V4.1 embeddings."""

from dataclasses import dataclass

import torch
from torch.utils import _pytree

from hyper_parallel.models.deepseek_v41.adapter.data.image_processor import image_token_types


IMAGE_FIELDS = ("image_patch_offsets", "image_vit_grid_hw", "image_llm_grid_hw",
                "image_batch_indices", "image_token_starts")
ImageGrid = tuple[int, int, int, int]


@dataclass(frozen=True)
class ImageLayout:
    """Ordered ViT and projected grids with live destination rows."""

    grids: tuple[ImageGrid, ...]
    positions: torch.Tensor


# Equal patch counts can still have different aspect ratios. The input tree
# guards grid geometry while allowing the token destinations to move on replay.
_pytree.register_pytree_node(
    ImageLayout,
    lambda layout: ([layout.positions], layout.grids),
    lambda values, grids: ImageLayout(grids, *values),
)


def image_geometry(
        pixels: torch.Tensor, offsets: torch.Tensor, vit: torch.Tensor, llm: torch.Tensor,
        rows: torch.Tensor, starts: torch.Tensor,
) -> tuple[tuple[ImageGrid, ...], list[tuple[int, int]]]:
    """Validate patch coverage and read the small image metadata bundle once."""
    if any(value is None for value in (pixels, offsets, vit, llm, rows, starts)):
        raise ValueError("all V4.1 image metadata fields are required with pixel_values")
    count = rows.numel()
    if (rows.shape != (count,) or starts.shape != (count,) or offsets.shape != (count + 1,)
            or vit.shape != (count, 2) or llm.shape != (count, 2)):
        raise ValueError("Inconsistent V4.1 image metadata shapes")
    if any(value.dtype not in (torch.int32, torch.int64) for value in (offsets, vit, llm, rows, starts)):
        raise ValueError("Image coordinates must be integer tensors")
    if pixels.ndim != 4:
        raise ValueError("pixel_values must have shape [total_patches, 3, patch, patch]")
    boundaries = offsets.tolist()
    if boundaries[0] != 0 or boundaries[-1] != pixels.shape[0]:
        raise ValueError("Image patch offsets must cover pixel_values exactly")
    metadata = torch.cat((vit, llm, rows[:, None], starts[:, None]), dim=1).tolist()
    grids = tuple(tuple(item[:4]) for item in metadata)
    for index, grid in enumerate(grids):
        if min(grid) <= 0 or boundaries[index + 1] - boundaries[index] != grid[0] * grid[1]:
            raise ValueError(f"Invalid patch grid for image {index}")
    return grids, [(item[4], item[5]) for item in metadata]


def build_image_layout(
        token_types: torch.Tensor, pixels: torch.Tensor, offsets: torch.Tensor, vit: torch.Tensor,
        llm: torch.Tensor, rows: torch.Tensor, starts: torch.Tensor,
) -> ImageLayout:
    """Validate complete image spans and keep destinations in image order."""
    grids, coordinates = image_geometry(pixels, offsets, vit, llm, rows, starts)
    types = token_types.cpu()
    batch, length = types.shape
    positions = []
    for (row, start), (_, _, height, width) in zip(coordinates, grids, strict=True):
        stop = start + height * (width + 1) + 2
        if not 0 <= row < batch or start < 0 or stop > length:
            raise ValueError("Image span outside decoder sequence")
        if not torch.equal(types[row, start:stop], image_token_types(height, width)):
            raise ValueError("Image token_types do not match V4.1 grid layout")
        positions.append(torch.arange(start, stop) + row * length)
    destinations = torch.cat(positions) if positions else torch.empty(0, dtype=torch.long)
    if destinations.unique().numel() != destinations.numel():
        raise ValueError("Image spans must not overlap")
    if destinations.numel() != int((types >= 0).sum()):
        raise ValueError("Image spans must cover all image tokens exactly once")
    return ImageLayout(grids, destinations.to(token_types.device))
