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
"""Parallel execution for towers that merge patches and project inside their forward.

One transport row holds all patches for one projected token. CP therefore never
splits a spatial merge. These decoders splice features before sequence slicing,
so each parent rank needs all projected rows in original media order.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from torch.nn import functional as F

from hyper_parallel.core.utils.communication import differentiable_variable_all_gather
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderFeature, EncoderLocalInputs, EncoderSegment
from hyper_parallel.distributed.encoder_parallel.planning import build_segments

if TYPE_CHECKING:
    from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelPlan


def _row_indices(items, segments):
    """Map transport rows to positions within one bucket. Padding has no owner."""
    starts = {}
    offset = 0
    for item in items:
        starts[item.item_id] = offset
        offset += item.output_rows
    for segment in segments:
        if segment.is_dummy:
            yield from [-1] * segment.local_padded_length
            continue
        if segment.local_valid_length:
            start = starts[segment.item.item_id] + segment.local_start
            yield from range(start, start + segment.local_valid_length)
        yield from [-1] * (segment.local_padded_length - segment.local_valid_length)


class VisionPartition:
    """Index full positional metadata and exchange K/V for local patch queries."""

    def __init__(self, plans: Sequence[EncoderParallelPlan], device: torch.device, merge_size: int) -> None:
        """Build one shared row order for all attention layers in a grouped forward."""
        runtime = plans[0].runtime
        self.mesh = runtime.encoder_cp_mesh
        rows_by_rank = [[] for _ in range(self.mesh.size())]
        self.items = []
        offset = 0
        for plan in plans:
            items = plan.buckets[runtime.encoder_dp_rank]
            for rank, rows in enumerate(rows_by_rank):
                segments = build_segments(items, rank, self.mesh.size(), packed=runtime.config.packed_attention)
                rows.extend(offset + row if row >= 0 else -1 for row in _row_indices(items, segments))
            self.items.extend(items)
            offset += sum(item.output_rows for item in items)

        rows = torch.tensor(rows_by_rank, device=device)
        patches = rows.unsqueeze(-1) * merge_size + torch.arange(merge_size, device=device)
        self.patch_indices = patches.flatten(1)
        # Padded rows expand to negative patch indices. Clamp only for metadata lookup.
        # The attention mask excludes padded keys and the gather drops padded query outputs.
        self.local_indices = self.patch_indices[runtime.encoder_cp_rank].clamp_min(0)

    def attention_mask(self, media_ids: Tensor) -> Tensor:
        """Allow queries to see only real patches of their image or video frame."""
        keys = self.patch_indices.flatten()
        key_media = media_ids[keys.clamp_min(0)].masked_fill(keys < 0, -1)
        return media_ids[self.local_indices, None] == key_media[None, :]

    def attention(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor) -> Tensor:
        """Compute local queries against all keys in the same CP bucket, in [T,H,D] layout."""
        if self.mesh.size() > 1:
            pairs = differentiable_variable_all_gather(
                torch.stack((key, value), dim=1), [key.size(0)] * self.mesh.size(), self.mesh.get_group(),
            )
            key, value = pairs.unbind(1)
        output = F.scaled_dot_product_attention(
            query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1), attn_mask=mask,
        )
        return output.transpose(0, 1).flatten(1)


def pack_patches(pixels: Tensor, segments: Sequence[EncoderSegment], merge_size: int) -> Tensor:
    """Pack owned whole merge groups, padding each shard to its planned length."""
    grouped = pixels.reshape(-1, merge_size, pixels.shape[-1])
    size = sum(segment.local_padded_length for segment in segments)
    packed = pixels.new_zeros(size, merge_size, pixels.shape[-1])
    for segment in segments:
        if segment.is_dummy:
            continue
        start = segment.item.payload_start + segment.local_start
        length = segment.local_valid_length
        packed[segment.packed_offset:segment.packed_offset + length] = grouped[start:start + length]
    return packed


def _local_patches(plan, inputs):
    if isinstance(inputs, EncoderLocalInputs):
        return inputs.patches
    return plan.runtime.bridge.pack_payload(inputs, plan.local_segments)


def encode_local_group(
    plans: Sequence[EncoderParallelPlan],
    inputs: Sequence[EncoderLocalInputs | Mapping[str, Any]],
) -> list[tuple[list[EncoderFeature], Tensor]]:
    """Invoke the integrated tower once and route each plan's slice separately.

    Two active plans produce two (records, anchor) pairs in input order,
    even when the local rank receives no feature records for one plan.
    """
    if not plans:
        return []
    runtime = plans[0].runtime
    if any(plan.runtime is not runtime for plan in plans):
        raise ValueError("A vision group must share one encoder parallel runtime")
    shards = [_local_patches(plan, batch) for plan, batch in zip(plans, inputs, strict=True)]
    if getattr(runtime.bridge, "whole_media", False):
        return runtime.bridge.encode_group(plans, shards)
    patches = torch.cat(shards)
    partition = VisionPartition(plans, patches.device, patches.size(1))
    projected = runtime.bridge.encode_vision(patches.flatten(0, 1), partition)
    slices = projected.split([len(shard) for shard in shards])
    return [plan.route_projected(rows) for plan, rows in zip(plans, slices, strict=True)]


def has_vision_plan(batches: Sequence[Mapping[str, Any]]) -> bool:
    """Reject partially transported groups before any rank enters the tower."""
    planned = [batch.get("encoder_parallel_plan") is not None for batch in batches]
    if any("encoder_parallel_inputs" in batch and not ready for batch, ready in zip(batches, planned)):
        raise ValueError("Transported vision patches require an encoder_parallel_plan")
    if any(planned) and not all(planned):
        raise ValueError("All microbatches in a vision group must use the same transport mode")
    return any(planned)


def encode_vision_group(batches: Sequence[Mapping[str, Any]]) -> list[dict[str, Tensor]]:
    """Batch transported shards into one tower call, then restore each decoder's named tensors.

    Args:
        batches: Prepared inputs in decoder order, including inactive text batches.

    A globally inactive text batch followed by a video batch yields
    [{}, {"video": features}] on the rank receiving the video records.
    """
    outputs = [{} for _ in batches]
    active = [index for index, batch in enumerate(batches) if batch["encoder_parallel_plan"].active]
    if not active:
        return outputs
    plans = [batches[index]["encoder_parallel_plan"] for index in active]
    inputs = [batches[index].get("encoder_parallel_inputs", batches[index]) for index in active]
    routed = encode_local_group(plans, inputs)
    for index, (records, anchor) in zip(active, routed, strict=True):
        if records:
            outputs[index] = plans[0].runtime.bridge.restore_features(records, anchor)
        else:
            # An empty peer must still enter the collective backward, even without placeholders.
            outputs[index] = {"empty": anchor.reshape(1)[:0]}
    return outputs
