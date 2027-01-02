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
"""Translate Qwen3-Omni media layouts to grouped stages and back to Thinker inputs."""

from collections.abc import Sequence
from functools import partial

import torch
from torch import nn

from hyper_parallel.distributed.encoder_parallel.audio import encode_audio_group, pack_audio
from hyper_parallel.distributed.encoder_parallel.integrated_vision import has_vision_plan
from hyper_parallel.lego.lego_stage import LegoAdapter, LegoStage, Microbatch, StageInputs, StageOutputs
from hyper_parallel.models.qwen3_omni.encoder_parallel import MEDIA_FIELDS, decoder_fields, decoder_vision_inputs
from hyper_parallel.models.qwen3_omni.qwen3_omni_modeling import _get_feat_extract_output_lengths


def _encode_vision(model, batches: Sequence[Microbatch], _inputs) -> list[StageOutputs]:
    """Encode a mixed group and return one feature mapping per microbatch.

    An image with 8 patches and a video with 12 patches, merging 4 at a time,
    give [{"image": x}, {"video": y}]. With one DeepStack level, x and y have
    shapes [2, 2, hidden] and [3, 2, hidden].
    """
    if has_vision_plan(batches):
        return model(vision_batches=batches)

    batch_outputs = [{} for _ in batches]
    patches, grids, media_owners, rows_per_media = [], [], [], []
    for index, batch in enumerate(batches):
        for kind, pixel_key, grid_key in MEDIA_FIELDS:
            pixels = batch.get(pixel_key)
            if pixels is None:
                continue
            grid = batch[grid_key]
            if pixels.size(0) != grid.prod(-1).sum():
                raise ValueError(f"{kind} patches do not match the grid")
            patches.append(pixels)
            grids.append(grid)
            media_owners.append((index, kind))
            rows_per_media.append(pixels.size(0) // model.thinker.visual.spatial_merge_unit)
    if patches:
        main, deepstack = model(lego_encoder="vision", pixel_values=torch.cat(patches), image_grid_thw=torch.cat(grids))
        stacked_features = torch.stack([main, *deepstack], dim=1)
        media_features = stacked_features.split(rows_per_media)
        for (index, kind), features in zip(media_owners, media_features, strict=True):
            batch_outputs[index][kind] = features
    return batch_outputs


def _encode_audio(model, batches: Sequence[Microbatch], _inputs) -> list[StageOutputs]:
    """Encode valid frames together and split by output token counts.

    For 8 and 16 valid frames in separate microbatches, return
    [{"audio": x}, {"audio": y}] with shapes [1, hidden] and [2, hidden].
    """
    batch_outputs = [{} for _ in batches]
    if any("encoder_audio" in batch for batch in batches):
        if any(batch.get("input_features") is not None for batch in batches):
            raise ValueError("Cannot mix local and distributed audio in one group")
        return encode_audio_group(batches, lambda frames, lengths: model(
            lego_encoder="audio", input_features=frames, audio_feature_lengths=lengths,
        ))
    frames, batch_frame_counts, audio_batch_indices = [], [], []
    for index, batch in enumerate(batches):
        if batch.get("input_features") is None:
            continue
        valid_frames, frame_counts = pack_audio(batch)
        frames.append(valid_frames)
        batch_frame_counts.append(frame_counts)
        audio_batch_indices.append(index)
    if frames:
        features = model(lego_encoder="audio", input_features=torch.cat(frames),
                         audio_feature_lengths=torch.cat(batch_frame_counts))
        token_counts = torch.stack([
            _get_feat_extract_output_lengths(frame_counts).sum() for frame_counts in batch_frame_counts
        ])
        for index, tokens in zip(audio_batch_indices, features.split(token_counts.tolist()), strict=True):
            batch_outputs[index]["audio"] = tokens
    return batch_outputs


def _build_decoder_inputs(batch: Microbatch, features: StageInputs) -> dict:
    """Combine a microbatch with computed features for the existing Thinker.

    For video and audio, the returned kwargs include
    lego_features={"video": (main, deepstack), "audio": tokens}.
    The original pixels and raw audio frames are no longer needed.
    """
    decoder_inputs = decoder_fields(batch)
    decoder_inputs.pop("input_features", None)
    decoder_inputs["lego_features"] = {**decoder_vision_inputs(features["vision"]), **features["audio"]}
    if "empty" in features["vision"]:
        decoder_inputs["vision_anchor"] = features["vision"]["empty"].sum()
    return decoder_inputs


def bind_lego(model: nn.Module) -> LegoAdapter:
    """Share the existing Thinker towers between standard and staged training.

    Given a built model, the adapter exposes vision and audio as separate calls.
    For instance, adapter.stages[0].forward([image_batch], [{}]) returns
    [{"image": features}]. Both functions capture the same model. Its forward
    selects the requested tower, so binding itself runs no model computation.
    """
    return LegoAdapter(
        stages=(
            LegoStage("vision", partial(_encode_vision, model), module_paths=("thinker.visual",)),
            LegoStage("audio", partial(_encode_audio, model), module_paths=("thinker.audio_tower",)),
        ),
        build_decoder_inputs=_build_decoder_inputs,
        supports_encoder_parallel=True,
    )
