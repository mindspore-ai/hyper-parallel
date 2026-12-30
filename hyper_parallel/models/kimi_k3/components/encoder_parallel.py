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
"""K3 temporal vision boundaries and CPU metadata for Encoder Parallel."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

from hyper_parallel.core.activation_memory.wrapper import CheckpointWrapper
from hyper_parallel.distributed.encoder_parallel.contracts import (
    EncoderFeature, EncoderLocalInputs, EncoderParallelAdapterSpec, EncoderSegment, EncoderWorkItem,
)
from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelPlan
from hyper_parallel.models.kimi_k3.components.vision import tpool_patch_merger
from hyper_parallel.models.kimi_k3.components.vision_attention import KimiK3VisionAttention
from hyper_parallel.models.kimi_k3.data.packed_runtime import pooled_image_lengths, validate_patches


def _local_span(item: EncoderWorkItem, start: int, stop: int) -> tuple[int, int]:
    first = item.decoder_token_start + item.feature_row_start
    return max(start, first), min(stop, first + item.output_rows)


def pack_mpipe_features(plan: EncoderParallelPlan, patches: torch.Tensor, width: int) -> torch.Tensor:
    """Send only the projected rows consumed at this CP coordinate, in token order."""
    records, anchor = plan.encode_and_route(EncoderLocalInputs(patches))
    layout = plan.decoder_layout
    rows = []
    # The encoder exchange already returns records in decoder token order.
    for item, features in records:
        left, right = _local_span(item, layout.global_start, layout.global_stop)
        first = item.decoder_token_start + item.feature_row_start
        rows.append(features[left - first:right - first])
    # A send-only rank still participates in the encoder collectives during backward.
    if not rows:
        return anchor.expand(1, width).contiguous()
    packed = torch.cat(rows)
    return packed + anchor.to(packed.dtype)


def merge_mpipe_features(embeds: torch.Tensor, plan: EncoderParallelPlan, features: torch.Tensor) -> torch.Tensor:
    """Recover local decoder positions from the same plan without transferring indices."""
    if embeds.size(0) != 1:
        raise ValueError("K3 encoder requires flattened decoder embeddings")
    layout = plan.decoder_layout
    layout.validate_hidden(embeds)
    start = layout.global_start
    spans = sorted(_local_span(item, start, layout.global_stop) for bucket in plan.buckets for item in bucket)
    positions = [torch.arange(left - start, right - start, device=embeds.device)
                 for left, right in spans if left < right]
    if not positions:
        return embeds + features[0, 0].to(embeds.dtype) * 0.0
    return embeds.index_copy(1, torch.cat(positions), features.to(embeds.dtype).unsqueeze(0))


def merge_encoder_features(
    embeds: torch.Tensor, records: list[EncoderFeature], start: int, anchor: torch.Tensor,
) -> torch.Tensor:
    """Intersect routed feature spans with this rank's post-embedding CP/SP interval."""
    if embeds.size(0) != 1:
        raise ValueError("K3 encoder requires flattened decoder embeddings")
    stop = start + embeds.size(1)
    positions = []
    values = []
    for item, features in records:
        first = item.decoder_token_start + item.feature_row_start
        left = max(start, first)
        right = min(stop, first + features.size(0))
        if left < right:
            positions.append(torch.arange(left - start, right - start, device=embeds.device))
            values.append(features[left - first:right - first])
    if values:
        rows = torch.cat(values).to(embeds.dtype)
        embeds = embeds.index_copy(1, torch.cat(positions), rows.unsqueeze(0))
    # Even a send-only rank needs to replay the feature exchange in backward.
    return embeds + anchor.to(embeds.dtype)


class KimiK3VisionBridge:
    """Bind the existing MoonViT and post-normalized projector to a batch plan."""

    input_fields = ("pixel_values", "image_grid_thw", "image_token_starts")
    payload_field = "pixel_values"

    def __init__(self, model: nn.Module) -> None:
        """Bind the already materialized visual modules without registering parameters."""
        self.tower = model.vision_tower
        self.projector = model.mm_projector
        if self.tower is None or self.projector is None or self.tower.merge_type != "sd2_tpool":
            raise ValueError("K3 encoder parallel requires a complete sd2_tpool vision stack")
        self.empty_payload_shape = (3, *self.tower.patch_embed.patch_size)
        self.merge = tuple(self.tower.merge_kernel_size)
        heads = {block.num_heads for block in self.tower.encoder.blocks}
        if len(heads) != 1:
            raise ValueError("K3 encoder parallel requires a common vision head count")
        self.head_counts = dict.fromkeys(("query", "key", "value"), heads.pop())

    def validate_training(self, options: Mapping[str, Any]) -> None:
        """Reject layouts or replay scopes that cannot preserve the visual context."""
        if options.get("loss_parallel"):
            raise NotImplementedError("K3 encoder parallel requires loss_parallel=false")
        if any(isinstance(m, CheckpointWrapper) for root in (self.tower, self.projector) for m in root.modules()):
            raise NotImplementedError("K3 encoder parallel requires vision activation checkpointing off")

    def parse_images(self, batch: Mapping[str, Any]) -> tuple[EncoderWorkItem, ...]:
        """Compute clip-relative patch and global decoder spans before device transport.

        Args:
            batch: Flattened K3 batch. Text tokens may already be CP-local.
        """
        pixels, grid, starts = (batch.get(name) for name in self.input_fields)
        if pixels is None and grid is None and starts is None:
            return ()
        validate_patches(pixels, grid, self.tower.patch_embed.patch_size)
        lengths = pooled_image_lengths(grid, self.merge).tolist()
        if (not isinstance(starts, torch.Tensor) or starts.dtype not in (torch.int32, torch.int64)
                or starts.shape != (len(lengths),)):
            raise ValueError("K3 needs one integer image_token_starts entry per image grid")
        rope = self.tower.encoder.rope_2d
        limit = self.tower.patch_embed.pos_emb.num_frames
        items = []
        offset = previous_end = 0
        for idx, (thw, start, rows) in enumerate(zip(grid.tolist(), starts.tolist(), lengths)):
            t, h, w = thw
            if t > limit or h > rope.max_height or w > rope.max_width:
                raise ValueError("K3 media geometry exceeds the position table bounds")
            if start < previous_end:
                raise ValueError("K3 media spans must be non-negative, ordered and non-overlapping")
            length = t * h * w
            items.append(EncoderWorkItem(
                item_id=idx, batch_index=0, sequence_length=length, output_rows=rows,
                decoder_token_start=start, decoder_token_length=rows, payload_start=offset,
                payload_stop=offset + length, metadata={"thw": tuple(thw)},
            ))
            offset += length
            previous_end = start + rows
        return tuple(items)

    def pack_payload(self, batch: Mapping[str, Any], segments: Sequence[EncoderSegment],
                     *, device: torch.device | str = "cpu") -> torch.Tensor:
        """Copy only local clip rows, leaving unused tail positions zero."""
        pixels = batch.get(self.payload_field)
        count = sum(part.local_padded_length for part in segments)
        dtype = torch.float32 if pixels is None else pixels.dtype
        packed = torch.zeros((count, *self.empty_payload_shape), device=device, dtype=dtype)
        for part in segments:
            if part.is_dummy or not part.local_valid_length:
                continue
            start = part.item.payload_start + part.local_start
            packed.narrow(0, part.packed_offset, part.local_valid_length).copy_(
                pixels.narrow(0, start, part.local_valid_length)
            )
        return packed

    def encode_local(self, inputs: EncoderLocalInputs | Mapping[str, Any],
                     segments: Sequence[EncoderSegment]) -> torch.Tensor:
        """Execute one ViT call for this bucket, stopping before time pooling."""
        if isinstance(inputs, EncoderLocalInputs):
            patches = inputs.patches
        else:
            patches = self.pack_payload(inputs, segments, device=self.tower.patch_embed.proj.weight.device)
        grids = [part.item.metadata["thw"] for part in segments if not part.is_dummy]
        grid = torch.tensor(grids, dtype=torch.long, device="cpu").reshape(-1, 3)
        return self.tower(patches, grid, segments=segments)

    def project(self, hidden: torch.Tensor, item: EncoderWorkItem | None) -> torch.Tensor:
        """Pool full clips on their leader and preserve FSDP calls on every rank."""
        if item is None:
            height, width = self.merge
            grouped = [hidden[:1].expand(height * width, -1).unsqueeze(0) * 0.0]
        else:
            grid = torch.tensor([item.metadata["thw"]], dtype=torch.long, device="cpu")
            grouped = tpool_patch_merger(hidden, grid, self.merge)
        return self.projector(grouped)[0]


def get_kimi_k3_encoder_parallel_spec() -> EncoderParallelAdapterSpec:
    """Declare the independently managed vision roots and attention audit boundary."""
    return EncoderParallelAdapterSpec(
        isolated_subtrees=("vision_tower", "mm_projector"),
        attention_pattern="vision_tower.encoder.blocks.*.attn",
        replacement_attention_type=KimiK3VisionAttention,
        bind=KimiK3VisionBridge,
        supports_pipeline=True,
        supports_mpipe=True,
    )
