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
"""Derive global decoder image spans for Encoder Parallel from packed tokens."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


def _image_runs(mask: torch.Tensor) -> list[tuple[int, int]]:
    """Group contiguous image-token positions into (start, length) runs."""
    flags = mask.reshape(-1).tolist()
    runs: list[tuple[int, int]] = []
    start = None
    length = 0
    for position, flag in enumerate(flags):
        if flag:
            if start is None:
                start = position
            length += 1
        elif start is not None:
            runs.append((start, length))
            start, length = None, 0
    if start is not None:
        runs.append((start, length))
    return runs


def derive_image_token_starts(
        batch: Mapping[str, Any],
        data_config: Mapping[str, Any] | None,
) -> torch.Tensor | None:
    """Return one global decoder start per image, or ``None`` when not opted in.

    The bridge reads the global sequence before the text decoder slices it for CP.
    Image runs follow the same order as the packed patch payload.

    Args:
        batch: Packed source batch with ``input_ids`` and image metadata.
        data_config: Dataset options; ``image_token_id`` opts in and
            ``spatial_merge_size`` overrides the connector merge factor.

    Returns:
        Long tensor of image starts, or ``None`` when the batch has no images
        or the dataset did not request this field.
    """
    #lizard forgive(cyclomatic_complexity)
    config = data_config or {}
    if "image_token_starts" in batch:
        return None

    token_id = config.get("image_token_id")
    if token_id is None:
        return None

    pixels = batch.get("pixel_values")
    grid = batch.get("image_grid_thw")
    input_ids = batch.get("vlm_global_input_ids", batch.get("input_ids"))

    if pixels is None and grid is None:
        return None
    if grid is None or input_ids is None:
        raise ValueError(
            "image_token_starts derivation requires image_grid_thw and input_ids; "
            f"has_pixel_values={pixels is not None}; has_grid={grid is not None}; "
            f"has_input_ids={input_ids is not None}"
        )

    if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
        raise ValueError("image_token_starts derivation requires input_ids with shape [batch, sequence]")
    if input_ids.shape[0] != 1:
        raise NotImplementedError(
            "Encoder Parallel reconstructs a single packed row; "
            f"actual batch_size={int(input_ids.shape[0])}; config_path=training.micro_batch_size"
        )

    merge = int(config.get("spatial_merge_size", 2))
    if merge < 1:
        raise ValueError(f"spatial_merge_size must be positive; actual={merge}")

    return _validated_starts(input_ids, grid, int(token_id), merge)


def _validated_starts(input_ids: torch.Tensor, grid: Any, token_id: int, merge: int) -> torch.Tensor:
    """Match each contiguous placeholder run with one grid row."""
    grid = torch.as_tensor(grid, dtype=torch.long)
    if grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError(f"expected image_grid_thw of shape [images, 3], got {grid.shape}")
    runs = _image_runs(input_ids.reshape(-1) == int(token_id))
    expected = [int(g[0] * g[1] * g[2]) // (merge * merge) for g in grid.tolist()]

    if len(runs) != len(expected):
        raise ValueError(
            "image token runs do not match image_grid_thw rows; "
            f"runs={len(runs)}; grid_rows={len(expected)}; image_token_id={token_id}; "
            "config_path=model.image_token_id"
        )

    for index, ((_, run_length), expected_length) in enumerate(zip(runs, expected)):
        if run_length != expected_length:
            raise ValueError(
                "image token run length does not match its grid row; "
                f"item_id={index}; run_length={run_length}; expected={expected_length}; "
                f"grid={grid[index].tolist()}; spatial_merge_size={merge}"
            )

    return torch.tensor([start for start, _ in runs], dtype=torch.long, device=input_ids.device)
