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
"""Build dense and packed inputs for Kimi K3's linear and full attention."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch.nn import functional as F

from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import resolve_packed_sequence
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


def supervised_targets(
    labels: torch.Tensor | None, shifted: torch.Tensor | None, attention: Mapping[str, Any],
    supervision_mask: torch.Tensor | None, *, cp_sharded: bool = False,
) -> torch.Tensor | None:
    """Align raw targets once and use the same supervised positions as Trainer token counting."""
    if shifted is None:
        if labels is None:
            return None
        info = attention["packed_sequence_info"]
        if cp_sharded or (info is not None and (info.start or info.end != info.global_offsets[-1])):
            raise ValueError("CP requires shift_labels aligned before sequence sharding")
        if supervision_mask is not None:
            labels = labels.masked_fill(~supervision_mask.bool(), IGNORE_INDEX)
        padding = attention["router_padding_mask"]
        if padding is not None:
            labels = labels.masked_fill(padding, IGNORE_INDEX)
        shifted = align_targets(labels, info.global_offsets if info is not None else ())
        return shifted if padding is None else shifted.masked_fill(padding, IGNORE_INDEX)
    if supervision_mask is not None:
        if supervision_mask.shape != shifted.shape:
            raise ValueError("K3 supervision mask must match shift_labels")
        shifted = shifted.masked_fill(~supervision_mask.bool(), IGNORE_INDEX)
    return shifted


def decoder_attention_inputs(
    targets: torch.Tensor | None, attention_mask: torch.Tensor | None, router_padding_mask: torch.Tensor | None,
    packed_sequence_info: Any, cu_seq_lens_q: tuple[int, ...] | None, cu_seq_lens_k: tuple[int, ...] | None,
) -> dict[str, Any]:
    """Use the same document boundaries for the decoder and its training labels."""
    if router_padding_mask is None and attention_mask is not None and attention_mask.ndim == 2:
        router_padding_mask = ~attention_mask.bool()
    has_lengths = cu_seq_lens_q is not None or cu_seq_lens_k is not None
    if packed_sequence_info is None and targets is not None and has_lengths:
        packed_sequence_info = resolve_packed_sequence(
            {"cu_seq_lens_q": cu_seq_lens_q, "cu_seq_lens_k": cu_seq_lens_k}, targets.numel(),
        )
    offsets = packed_sequence_info.global_offsets if packed_sequence_info is not None else None
    return {
        "packed_sequence_info": packed_sequence_info,
        "router_padding_mask": router_padding_mask,
        "attention_mask": attention_mask if offsets is None else None,
        "cu_seq_lens_q": offsets if cu_seq_lens_q is None else cu_seq_lens_q,
        "cu_seq_lens_k": offsets if cu_seq_lens_k is None else cu_seq_lens_k,
    }


def pooled_image_lengths(grid: torch.Tensor, merge: int | tuple[int, int]) -> torch.Tensor:
    """Count spatial output rows after the vision tower averages over time."""
    height, width = (merge, merge) if isinstance(merge, int) else merge
    if height < 1 or width < 1 or grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError("K3 expects [N, 3] THW grids and a positive spatial merge kernel")
    if (grid <= 0).any() or (grid[:, 1] % height).any() or (grid[:, 2] % width).any():
        raise ValueError("K3 image grids must be positive and divisible by the spatial merge kernel")
    return (grid[:, 1] // height) * (grid[:, 2] // width)


def validate_patches(
    pixels: torch.Tensor, grid: torch.Tensor, patch_size: tuple[int, int],
) -> None:
    """Validate RGB patches against the vision tower and the declared media grid."""
    if (not isinstance(pixels, torch.Tensor) or not pixels.is_floating_point() or pixels.ndim != 4
            or pixels.size(1) != 3 or min(pixels.shape[2:]) < 1):
        raise ValueError("K3 requires pixel_values to be floating point RGB patches [patches, 3, height, width]")
    if pixels.shape[2:] != tuple(patch_size):
        raise ValueError(f"K3 expects patch size {patch_size}, got {tuple(pixels.shape[2:])}")
    if not isinstance(grid, torch.Tensor) or not grid.numel() or grid.dtype not in (torch.int32, torch.int64):
        raise ValueError("K3 vision geometry requires nonempty integer time/height/width")
    if int(grid.prod(-1).sum()) != pixels.size(0):
        raise ValueError("K3 vision patch count differs from the declared media geometry")


def expand_media_placeholders(
    input_ids: torch.Tensor, grid: torch.Tensor, config: Any, attention_mask: torch.Tensor | None,
    labels: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Expand HF processor placeholders to the same coordinates used by the Omni pipeline."""
    media = input_ids.eq(config.media_placeholder_token_id)
    lengths = pooled_image_lengths(grid.cpu(), config.vision_config.merge_kernel_size)
    if lengths.numel() != int(media.sum()):
        raise ValueError("K3 requires one grid_thws row per media placeholder")
    repeats = torch.ones_like(input_ids, dtype=torch.long)
    repeats[media] = lengths.to(repeats)
    sizes = repeats.sum(1)
    width = int(sizes.max())
    left = not bool(input_ids[:, -1].eq(config.pad_token_id).any())
    columns = torch.arange(width, device=input_ids.device).expand(input_ids.size(0), -1)
    if left:
        columns = columns - (width - sizes[:, None])
    inside = (columns >= 0) & (columns < sizes[:, None])
    sources = torch.searchsorted(repeats.cumsum(1), columns.contiguous(), right=True).clamp_max(input_ids.size(1) - 1)
    tokens = input_ids.gather(1, sources).masked_fill(~inside, config.pad_token_id)
    visible = input_ids.ne(config.pad_token_id) if attention_mask is None else attention_mask.bool()
    visible = visible.gather(1, sources) & inside
    images = media.gather(1, sources) & inside
    indices = images.flatten().long().cumsum(0).sub(1).masked_fill(~images.flatten(), -1)
    if labels is not None:
        labels = labels.gather(1, sources).masked_fill(images | ~visible, IGNORE_INDEX)
    return tokens, visible, labels, indices


def global_image_starts(batch: dict[str, Any]) -> None:
    """Convert row-local image starts to offsets in the original padded batch."""
    rows = batch.pop("image_batch_indices", None)
    starts = batch.get("image_token_starts")
    if starts is not None and batch["input_ids"].shape[0] > 1:
        if rows is None or starts.shape != rows.shape:
            raise ValueError("K3 needs one row index per image")
        batch["image_token_starts"] = starts + rows * batch["input_ids"].shape[1]


class KimiK3DenseRuntime(RuntimeInputAdapter):
    """Keep one conversation per row and use native causal attention."""

    def __init__(self, merge_kernel_size: tuple[int, int] = (2, 2)) -> None:
        """Match the source vision projector's spatial merge dimensions."""
        self.merge_kernel_size = merge_kernel_size

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Declare the fields shared by dense and packed K3 inputs."""
        return ("image_feature_indices", "router_padding_mask", "supervision_mask")

    def build_runtime_inputs(self, *, batch: Mapping[str, Any], context: RuntimeInputContext) -> Mapping[str, Any]:
        """Keep padding out of routing and use the Trainer's supervision for both objectives."""
        fields = {}
        valid = batch.get("token_valid_mask")
        if valid is not None:
            fields["router_padding_mask"] = ~valid.bool()
        if batch.get("loss_mask") is not None:
            fields["supervision_mask"] = batch["loss_mask"]
        if "sequence_parallel" in context.options:
            fields["image_feature_indices"] = self._image_feature_indices(batch, context)
        return fields

    def _image_feature_indices(self, batch: Mapping[str, Any], context: RuntimeInputContext) -> torch.Tensor:
        """Select each row's CP/SP interval while retaining global projector feature order."""
        rows, cp_width = context.local_input_shape
        width = cp_width * context.parallel_sizes.get("cp", 1)
        start = cp_width * context.parallel_ranks.get("cp", 0)
        local_width = cp_width
        if context.options["sequence_parallel"]:
            local_width //= context.parallel_sizes["tp"]
            start += local_width * context.parallel_ranks["tp"]
        grid = batch.get("image_grid_thw")
        if grid is None:
            return torch.full((rows * local_width,), -1, dtype=torch.long)
        starts = batch["image_token_starts"].tolist()
        lengths = pooled_image_lengths(grid.cpu(), self.merge_kernel_size).tolist()
        if len(starts) != len(lengths):
            raise ValueError("K3 image starts must match the image grids")
        indices = torch.full((rows, local_width), -1, dtype=torch.long)
        feature_start = previous_end = 0
        for offset, length in zip(starts, lengths):
            row, column = divmod(offset, width)
            if offset < previous_end or row >= rows or column + length > width:
                raise ValueError("K3 image spans must be ordered, non-overlapping and inside one row")
            previous_end = offset + length
            left = max(start, column)
            right = min(start + local_width, column + length)
            if left < right:
                first = feature_start + left - column
                indices[row, left - start:right - start] = torch.arange(first, first + right - left)
            feature_start += length
        return indices.flatten()


class KimiK3PackedRuntime(KimiK3DenseRuntime):
    """Add document boundaries for KDA and MLA on a flattened token stream."""

    requires_flattened_packed_batch = True

    def prepare_packed_batch(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        """Translate row-local image starts before flattening and CP sharding."""
        prepared = dict(batch)
        global_image_starts(prepared)
        return prepared

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Declare both linear and full attention metadata."""
        return ("packed_sequence_info", "cu_seq_lens_q", "cu_seq_lens_k", *super().runtime_input_fields())

    def build_runtime_inputs(self, *, batch: Mapping[str, Any], context: RuntimeInputContext) -> Mapping[str, Any]:
        """Snapshot global boundaries once, then reuse their immutable local plan."""
        shape = context.local_input_shape
        if len(shape) != 2 or shape[0] != 1:
            raise ValueError("Packed linear attention requires flattened input_ids [1,T].")
        if batch.get("cu_seq_lens") is None:
            raise ValueError("Packed linear attention requires global cu_seq_lens.")
        info = resolve_packed_sequence(
            batch, shape[1], cp_rank=context.parallel_ranks.get("cp", 0), cp_size=context.parallel_sizes.get("cp", 1)
        )
        return {
            **super().build_runtime_inputs(batch=batch, context=context),
            "packed_sequence_info": info,
            "cu_seq_lens_q": info.global_offsets,
            "cu_seq_lens_k": info.global_offsets,
        }
