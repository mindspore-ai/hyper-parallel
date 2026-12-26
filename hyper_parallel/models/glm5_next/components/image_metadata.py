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

# Batch normalization runs before the CP sharder, which means it also runs before
# the batch transport. The transport is the only place that agrees on CPU-side
# failures across Encoder-DP buckets, so a raise here would strand peers from
# other buckets inside its collectives. A rejection is therefore recorded on the
# batch and re-raised from ``parse_images``, which the transport calls inside
# that agreement.
SOURCE_ERROR_FIELD = "source_batch_error"


def defer_source_batch_error(batch: dict[str, Any], message: str) -> None:
    """Attach a pre-sharding rejection for the transport to report."""
    batch.setdefault(SOURCE_ERROR_FIELD, message)


def take_source_batch_error(batch: Mapping[str, Any]) -> str | None:
    """Return the deferred pre-sharding rejection, if this shard carries one."""
    message = batch.get(SOURCE_ERROR_FIELD)
    return None if message is None else str(message)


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

    The encoder transport routes by global decoder coordinates. The GLM batch
    preserves the intact CPU token row for this check alongside the CP-local
    model inputs.

    Args:
        batch: Packed source batch with ``input_ids`` and image metadata.
        data_config: Dataset options; ``image_token_id`` opts in and
            ``spatial_merge_size`` overrides the connector merge factor.

    Returns:
        Row-relative starts [N] for one row or (batch index, start) pairs [N, 2] for multiple rows.
        Return ``None`` when the batch has no images
        or the dataset did not request this field.
    """
    config = data_config or {}
    token_id = config.get("image_token_id")
    if token_id is None:
        return None
    if batch.get("pixel_values_videos") is not None or batch.get("video_grid_thw") is not None:
        # Let the transport report unsupported media before distributing payloads.
        return None

    pixels = batch.get("pixel_values")
    grid = batch.get("image_grid_thw")
    input_ids = batch.get("input_ids")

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
    if not input_ids.numel():
        raise ValueError("image metadata requires nonempty token rows")

    merge = int(config.get("spatial_merge_size", 2))
    if merge < 1:
        raise ValueError(f"spatial_merge_size must be positive; actual={merge}")

    grid = torch.as_tensor(grid, dtype=torch.long)
    if grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError(f"image_token_starts requires image_grid_thw with shape [images, 3]; actual={grid.shape}")
    return _validated_image_starts(batch, input_ids, grid, int(token_id), merge)


def _validated_image_starts(batch: Mapping[str, Any], input_ids: torch.Tensor, grid: torch.Tensor,
                            token_id: int, merge: int) -> torch.Tensor | None:
    """Match each row's image runs to the payload in collator order."""
    runs = [(index, start, length) for index, row in enumerate(input_ids == int(token_id))
            for start, length in _image_runs(row)]
    expected = [int(g[0] * g[1] * g[2]) // (merge * merge) for g in grid.tolist()]

    if len(runs) != len(expected):
        raise ValueError(
            "image token runs do not match image_grid_thw rows; "
            f"runs={len(runs)}; grid_rows={len(expected)}; image_token_id={token_id}; "
            "config_path=dataset.data_config.image_token_id"
        )

    for index, ((_, _, run_length), expected_length) in enumerate(zip(runs, expected)):
        if run_length != expected_length:
            raise ValueError(
                "image token run length does not match its grid row; "
                f"item_id={index}; run_length={run_length}; expected={expected_length}; "
                f"grid={grid[index].tolist()}; spatial_merge_size={merge}"
            )

    coordinates = torch.tensor([(row, start) for row, start, _ in runs],
                               dtype=torch.long, device=input_ids.device).reshape(-1, 2)
    starts = coordinates[:, 1].contiguous() if input_ids.shape[0] == 1 else coordinates
    if "image_token_starts" in batch:
        supplied = batch["image_token_starts"]
        if not torch.is_tensor(supplied) or supplied.dtype != torch.long:
            raise ValueError("image_token_starts does not match the packed image placeholders")
        if torch.equal(supplied, starts):
            return None
        # Collators concatenate per-sample starts without row indices.
        if not torch.equal(supplied.reshape(-1), coordinates[:, 1]):
            raise ValueError("image_token_starts does not match the packed image placeholders")
    return starts
