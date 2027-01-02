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
"""Encoder DP for native towers that encode complete images and video clips."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from functools import wraps
from math import prod
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from hyper_parallel.core.utils.communication import differentiable_variable_all_gather
from hyper_parallel.distributed.encoder_parallel.contracts import (
    EncoderFeature, EncoderParallelAdapterSpec, EncoderSegment, EncoderWorkItem,
)
from hyper_parallel.distributed.encoder_parallel.integrated_vision import encode_vision_group, has_vision_plan
from hyper_parallel.lego.lego_stage import LegoAdapter, LegoStage, Microbatch, StageOutputs
from hyper_parallel.lego.routed_vision import install_stage_forward

if TYPE_CHECKING:
    from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelPlan


_FIELDS = (("image", "pixel_values", "image_grid_thw"), ("video", "pixel_values_videos", "video_grid_thw"))


def _flatten(value):
    return torch.cat(value) if isinstance(value, (tuple, list)) else value


class WholeMediaBridge:
    """Transport raw patches by item, preserving temporal pooling and DeepStack levels."""

    input_fields = ("pixel_values", "pixel_values_videos")
    payload_field = "pixel_values"
    independent_inputs = True
    whole_media = True

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.core = model.model
        self.temporal_pool = hasattr(self.core, "vision_tower")
        if self.temporal_pool:
            tower = self.core.vision_tower
            self.merge = tuple(tower.merge_kernel_size)
            patch = tower.config.patch_size
            self.empty_payload_shape = (3, patch, patch) if isinstance(patch, int) else (3, *patch)
        else:
            tower = self.core.visual
            config = tower.config
            self.merge = (tower.spatial_merge_size,) * 2
            width = config.in_channels * config.temporal_patch_size * config.patch_size ** 2
            self.empty_payload_shape = (width,)
        self.levels = 1 + len(getattr(tower, "deepstack_visual_indexes", ()) or ())
        self.native_outputs = "mm_encoder_outputs" in inspect.signature(self.core.forward).parameters
        self.install_forward()

    @staticmethod
    def validate_training(options: Mapping[str, Any]) -> None:
        """HF inserts visual rows before slicing the decoder sequence."""
        if options.get("decoder_cp_size", 1) != 1 or options.get("sequence_parallel"):
            raise ValueError("Whole-media insertion requires decoder CP=1 and sequence_parallel=false")

    def parse_images(self, batch: Microbatch) -> tuple[EncoderWorkItem, ...]:
        """An image and a two-frame clip become two indivisible DP work items."""
        items = []
        offset = 0
        dtypes = set()
        for kind, pixel_key, grid_key in _FIELDS:
            pixels, grid = batch.get(pixel_key), batch.get(grid_key)
            if pixels is None and grid is None:
                continue
            if pixels is None or grid is None or grid.ndim != 2 or grid.size(1) != 3:
                raise ValueError(f"Missing or invalid {kind} input and THW grid")
            start = offset
            dtypes.add(pixels.dtype)
            for t, h, w in grid.tolist():
                if min(t, h, w) < 1 or h % self.merge[0] or w % self.merge[1]:
                    raise ValueError("Grid must contain whole spatial merge groups")
                count = t * h * w
                rows = (h * w if self.temporal_pool else count) // prod(self.merge)
                items.append(EncoderWorkItem(len(items), 0, count, rows, 0, rows, offset, offset + count,
                                             {"kind": kind, "grid": (t, h, w)}))
                offset += count
            if pixels.shape != (offset - start, *self.empty_payload_shape) or len(dtypes) != 1:
                raise ValueError("Patches must match grids and share a dtype")
        return tuple(items)

    def pack_payload(self, batch: Microbatch, segments: Sequence[EncoderSegment]) -> torch.Tensor:
        """Pack only complete images assigned to the current DP worker."""
        streams = [batch[k] for k in self.input_fields if batch.get(k) is not None]
        if not streams:
            return torch.zeros((1, *self.empty_payload_shape), device=batch["input_ids"].device)
        pixels = torch.cat(streams)
        chunks = [pixels[s.item.payload_start:s.item.payload_stop] for s in segments if not s.is_dummy]
        return torch.cat(chunks) if chunks else pixels.new_zeros((1, *self.empty_payload_shape))

    def encode_media(self, pixels: torch.Tensor, items: Sequence[EncoderWorkItem]) -> torch.Tensor:
        """One native tower invocation per group. Concatenate levels for a single collective."""
        if not items:
            pixels = pixels.new_zeros((prod(self.merge), *self.empty_payload_shape))
        grids = [item.metadata["grid"] for item in items] or [(1, *self.merge)]
        grid = torch.tensor(grids, device=pixels.device)
        if self.temporal_pool:
            tower = self.core.vision_tower
            pooled = tower(pixels.to(next(tower.parameters()).dtype), grid_thw=grid).pooler_output
            features = self.core.mm_projector(pooled).squeeze(1)
        else:
            output = self.core.get_image_features(pixels, grid, return_dict=True)
            main = _flatten(output.pooler_output)
            deep = getattr(output, "deepstack_features", ()) or ()
            features = torch.cat([main, *map(_flatten, deep)], dim=-1)
        if not items:
            return features[:0]
        if features.size(0) != sum(item.output_rows for item in items):
            raise ValueError("Native vision output does not match planned rows")
        return features

    def encode_group(
        self, plans: Sequence[EncoderParallelPlan], shards: Sequence[torch.Tensor],
    ) -> list[tuple[list[EncoderFeature], torch.Tensor]]:
        """Gather one variable-sized buffer, then restore each original plan's item order."""
        runtime = plans[0].runtime
        buckets = [plan.buckets[runtime.encoder_dp_rank] for plan in plans]
        items = [item for bucket in buckets for item in bucket]
        pixels = torch.cat([patches for patches, bucket in zip(shards, buckets) if bucket]) if items else shards[0]
        local = self.encode_media(pixels, items)
        by_rank = [[(index, item) for index, plan in enumerate(plans) for item in plan.buckets[rank]]
                   for rank in range(runtime.encoder_dp_size)]
        splits = [sum(item.output_rows for _, item in jobs) for jobs in by_rank]
        rows = (differentiable_variable_all_gather(local, splits, runtime.parent_mesh.get_group())
                if len(splits) > 1 else local)
        records = [[] for _ in plans]
        offset = 0
        for jobs in by_rank:
            for index, item in jobs:
                records[index].append((item, rows[offset:offset + item.output_rows]))
                offset += item.output_rows
        return [(sorted(group, key=lambda pair: pair[0].item_id), rows[:0].sum()) for group in records]

    def restore_features(self, records: Sequence[EncoderFeature], anchor: torch.Tensor) -> StageOutputs:
        """Recover an ordered feature tensor per media kind, keeping DeepStack levels separate."""
        result = {}
        for kind, _, _ in _FIELDS:
            chunks = [rows for item, rows in records if item.metadata["kind"] == kind]
            if chunks:
                result[kind] = (torch.cat(chunks) + anchor).unflatten(-1, (self.levels, -1))
        return result

    def local_group(self, batches: Sequence[Microbatch]) -> list[StageOutputs]:
        """Run the same tower with no transport for single-device LEGO."""
        pixels, owners = [], []
        for index, batch in enumerate(batches):
            owners.extend((index, item) for item in self.parse_images(batch))
            pixels.extend(batch[k] for k in self.input_fields if batch.get(k) is not None)
        outputs = [{} for _ in batches]
        if owners:
            rows = self.encode_media(torch.cat(pixels), [item for _, item in owners])
            records = [[] for _ in batches]
            offset = 0
            for index, item in owners:
                records[index].append((item, rows[offset:offset + item.output_rows]))
                offset += item.output_rows
            outputs = [self.restore_features(group, rows[:0].sum()) for group in records]
        return outputs

    def decoder_inputs(self, batch: Microbatch, features: StageOutputs) -> dict[str, Any]:
        """Reuse native positional logic and placeholder insertion, including DeepStack."""
        from hyper_parallel.models._transformers.media_output import MediaOutput  # pylint: disable=C0415

        inputs = dict(batch)
        inputs.pop("encoder_parallel_plan", None)
        inputs.pop("encoder_parallel_inputs", None)
        outputs = {}
        for kind, key, grid in _FIELDS:
            inputs.pop(key, None)
            if kind not in features:
                continue
            main, *deep = features[kind].unbind(1)
            sizes = [h * w * (1 if self.temporal_pool else t) // prod(self.merge)
                     for t, h, w in inputs[grid].tolist()]
            outputs[kind] = MediaOutput(
                pooler_output=main.split(sizes),
                deepstack_features=[level.split(sizes) for level in deep],
            )
        if outputs:
            inputs["mm_encoder_outputs"] = outputs
        if "empty" in features:
            inputs["lego_empty_anchor"] = features["empty"]
        return inputs

    def install_forward(self) -> None:
        """Consume a transport plan even when LEGO scheduling is disabled."""
        if getattr(self.model, "_hp_whole_media_installed", False):
            return
        original = self.model.forward

        @wraps(original)
        def _forward(*args, **kwargs):
            if "encoder_parallel_plan" in kwargs:
                kwargs = self.decoder_inputs(kwargs, encode_vision_group([kwargs])[0])
            empty = kwargs.pop("lego_empty_anchor", None)
            if not self.native_outputs and "mm_encoder_outputs" in kwargs:
                kwargs = self._legacy_inputs(kwargs)
            output = original(*args, **kwargs)
            if empty is not None:
                if getattr(output, "loss", None) is not None:
                    output.loss = output.loss + empty.sum()
                else:
                    output.logits = output.logits + empty.sum()
            return output

        self.model.forward = _forward
        self.model._hp_whole_media_installed = True

    def _legacy_inputs(self, inputs):
        """Generated Kimi models take premerged embeddings instead of mm_encoder_outputs."""
        ids = inputs.pop("input_ids")
        outputs = inputs.pop("mm_encoder_outputs")
        masks = {kind: ids.eq(getattr(self.core.config, kind + "_token_id")) for kind in outputs}
        hidden = self.core.get_input_embeddings()(ids.masked_fill(torch.stack(list(masks.values())).any(0), 0))
        for kind, mask in masks.items():
            rows = torch.cat(outputs[kind].pooler_output)
            if mask.sum() != len(rows):
                raise ValueError("Visual placeholder and feature counts differ")
            hidden = hidden.masked_scatter(mask.unsqueeze(-1), rows.to(hidden))
        inputs["inputs_embeds"] = hidden
        return inputs


def bind_whole_media(model: nn.Module) -> LegoAdapter:
    """Bind one complete-media stage for grid-based image and video towers."""
    bridge = WholeMediaBridge(model)

    def _encode(batches):
        return encode_vision_group(batches) if has_vision_plan(batches) else bridge.local_group(batches)

    install_stage_forward(model, _encode)

    def _vision(batches, _inputs):
        return model(lego_vision_batches=batches)

    def _decoder(batch, features):
        return bridge.decoder_inputs(batch, features["vision"])

    paths = ("model.vision_tower", "model.mm_projector") if bridge.temporal_pool else ("model.visual",)
    stage = LegoStage("vision", _vision, module_paths=paths)
    return LegoAdapter((stage,), _decoder, supports_encoder_parallel=True)


def qwen_media_spec() -> EncoderParallelAdapterSpec:
    """Native Qwen vision and merger are replicated on the encoder DP domain."""
    return EncoderParallelAdapterSpec(("model.visual",), "model.visual.blocks.*.attn", nn.Module,
                                      WholeMediaBridge, integrated_projection=True)


def kimi_media_spec() -> EncoderParallelAdapterSpec:
    """Kimi pools over time before the spatial projector."""
    return EncoderParallelAdapterSpec(("model.vision_tower", "model.mm_projector"),
                                      "model.vision_tower.encoder.blocks.*.attn", nn.Module,
                                      WholeMediaBridge, integrated_projection=True)
