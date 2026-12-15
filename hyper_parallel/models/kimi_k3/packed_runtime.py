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
"""Build packed sequence metadata for Kimi K3's linear and full attention."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch.nn import functional as F

from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import (
    local_sequence_offsets,
    resolve_packed_sequence,
)
from hyper_parallel.data.batching.runtime_input import RuntimeInputAdapter, RuntimeInputContext
from hyper_parallel.data.constants import IGNORE_INDEX


def align_targets(values: torch.Tensor, offsets: tuple[int, ...] = (), *, fill: int = IGNORE_INDEX) -> torch.Tensor:
    """Align labels or weights to predicting tokens while complete samples are available."""
    targets = F.pad(values[..., 1:], (0, 1), value=fill)
    if len(offsets) > 2:
        # Padding above already handles the last token in each row.
        ends = [end - 1 for end in offsets[1:-1]]
        targets.view(-1)[ends] = fill
    return targets


def pooled_image_lengths(grid: torch.Tensor, merge: int | tuple[int, int]) -> torch.Tensor:
    """Count spatial output rows after the vision tower averages over time."""
    height, width = (merge, merge) if isinstance(merge, int) else merge
    if height < 1 or width < 1 or grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError("K3 expects [N, 3] THW grids and a positive spatial merge kernel")
    if (grid <= 0).any() or (grid[:, 1] % height).any() or (grid[:, 2] % width).any():
        raise ValueError("K3 image grids must be positive and divisible by the spatial merge kernel")
    return (grid[:, 1] // height) * (grid[:, 2] // width)


class KimiK3PackedRuntime(RuntimeInputAdapter):
    """Describe one contiguous CP interval without allocating a dense attention mask.

    Encoded samples already supply aligned targets. Raw packed records need
    their full document boundaries before CP splits a document across ranks.
    """

    requires_flattened_packed_batch = True

    def prepare_packed_batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Normalize raw supervision and image starts before CP sharding."""
        prepared = dict(batch)
        if "labels" in batch and "shift_labels" not in batch:
            if batch.get("cu_seq_lens") is None:
                raise ValueError("Raw packed labels require global cu_seq_lens before CP sharding")
            offsets = local_sequence_offsets(batch["cu_seq_lens"], batch["input_ids"].numel())
            prepared["shift_labels"] = align_targets(batch["labels"], offsets)
            for field in ("loss_mask", "stream_loss_mask"):
                if field in batch:
                    prepared[field] = align_targets(batch[field], offsets, fill=0)
        if "image_token_starts" in batch and batch["input_ids"].shape[0] > 1:
            starts = batch["image_token_starts"]
            rows = prepared.pop("image_batch_indices")
            if starts.shape != rows.shape:
                raise ValueError("K3 needs one row index per image")
            prepared["image_token_starts"] = starts + rows * batch["input_ids"].shape[1]
        return prepared

    def __init__(self, merge_kernel_size: tuple[int, int] = (2, 2)) -> None:
        """Match the source vision projector's spatial merge dimensions."""
        self.merge_kernel_size = merge_kernel_size

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Declare the metadata shared by the model's linear and full attention."""
        return ("packed_sequence_info", "cu_seq_lens_q", "cu_seq_lens_k", "image_feature_indices",
                "router_padding_mask")

    def build_runtime_inputs(self, *, batch: Mapping[str, Any], context: RuntimeInputContext) -> Mapping[str, Any]:
        """Snapshot global boundaries once, then reuse their immutable local plan."""
        shape = context.local_input_shape
        if len(shape) != 2 or shape[0] != 1:
            raise ValueError("Packed linear attention requires flattened input_ids [1,T].")
        # input_ids retain the full CP interval on every TP rank. The common
        # SP boundary restores that same interval before attention consumes it.
        if batch.get("cu_seq_lens") is None:
            raise ValueError("Packed linear attention requires global cu_seq_lens.")
        info = resolve_packed_sequence(
            batch, shape[1], cp_rank=context.parallel_ranks.get("cp", 0), cp_size=context.parallel_sizes.get("cp", 1)
        )
        # Tuples avoid device-to-host conversion in downstream full-attention adapters.
        fields = {
            "packed_sequence_info": info,
            "cu_seq_lens_q": info.global_offsets,
            "cu_seq_lens_k": info.global_offsets,
        }

        valid = batch.get("token_valid_mask")
        if valid is not None:
            fields["router_padding_mask"] = ~valid.bool()
        if "sequence_parallel" in context.options:
            fields["image_feature_indices"] = self._image_feature_indices(batch, context, info.start, info.end)
        return fields

    def _image_feature_indices(
        self, batch: Mapping[str, Any], context: RuntimeInputContext, start: int, end: int,
    ) -> torch.Tensor:
        """Select this token shard's rows from the replicated packed image features."""
        if context.options["sequence_parallel"]:
            width = (end - start) // context.parallel_sizes["tp"]
            start += width * context.parallel_ranks["tp"]
            end = start + width
        indices = torch.full((end - start,), -1, dtype=torch.long)
        grid = batch.get("image_grid_thw")
        if grid is None:
            return indices
        starts = batch["image_token_starts"].tolist()
        lengths = pooled_image_lengths(grid.cpu(), self.merge_kernel_size).tolist()
        if len(starts) != len(lengths):
            raise ValueError("K3 packed image starts must match the image grids")
        feature_start = 0
        previous_end = 0
        total = context.local_input_shape[1] * context.parallel_sizes.get("cp", 1)
        for token_start, length in zip(starts, lengths):
            if token_start < previous_end or token_start + length > total:
                raise ValueError("K3 image spans must be ordered, non-overlapping and inside the packed sequence")
            previous_end = token_start + length
            overlap_start = max(start, token_start)
            overlap_end = min(end, token_start + length)
            if overlap_start < overlap_end:
                row_start = feature_start + overlap_start - token_start
                indices[overlap_start - start:overlap_end - start] = torch.arange(
                    row_start, row_start + overlap_end - overlap_start,
                )
            feature_start += length
        return indices
