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
"""Image and video rows for Qwen3-Omni's integrated ViT and DeepStack mergers."""

from collections.abc import Mapping, Sequence
from math import prod

import torch
from torch import Tensor, nn

from hyper_parallel.distributed.encoder_parallel.audio import AudioLayout
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderFeature, EncoderSegment, EncoderWorkItem
from hyper_parallel.distributed.encoder_parallel.integrated_vision import VisionPartition, pack_patches


MEDIA_FIELDS = (("image", "pixel_values", "image_grid_thw"), ("video", "pixel_values_videos", "video_grid_thw"))


def decoder_fields(batch: Mapping) -> dict:
    """Keep grid and sequence metadata while dropping consumed visual inputs."""
    consumed = {"pixel_values", "pixel_values_videos", "encoder_parallel_plan",
                "encoder_parallel_inputs", "encoder_audio"}
    return {key: value for key, value in batch.items() if key not in consumed}


def decoder_vision_inputs(features: Mapping[str, Tensor]) -> dict:
    """Convert [tokens, levels, hidden] into Thinker's main and ordered DeepStack tensors.

    For {"video": x} of shape [3, 2, 32], return {"video": (main, [deep])}
    where both main and deep have shape [3, 32].
    """
    payload = {}
    for kind in ("image", "video"):
        if kind in features:
            main, *deepstack = features[kind].unbind(dim=1)
            payload[kind] = (main, deepstack)
    return payload


def bind_audio(model: nn.Module) -> AudioLayout:
    """Split only at full attention windows aligned to the 100-frame CNN length formula."""
    from .qwen3_omni_modeling import _get_feat_extract_output_lengths

    audio = model.thinker.audio_tower
    block = 2 * audio.n_window
    window = block * (audio.n_window_infer // block) if block == 100 else 0
    return AudioLayout(audio.num_mel_bins, _get_feat_extract_output_lengths, window)


class OmniVisionBridge:
    """Assign images or videos independently while preserving all temporal grids."""

    input_fields = ("pixel_values", "pixel_values_videos")
    independent_inputs = True
    payload_field = "pixel_values"

    def __init__(self, model: nn.Module) -> None:
        """Bind the existing visual tower and its spatial merge geometry."""
        self.model = model
        tower = model.thinker.visual
        self.merge = tower.spatial_merge_unit
        self.side = tower.spatial_merge_size
        self.levels = 1 + len(tower.deepstack_visual_indexes)
        patch = tower.patch_embed
        width = patch.in_channels * patch.temporal_patch_size * patch.patch_size ** 2
        self.empty_payload_shape = (self.merge, width)

    @staticmethod
    def validate_training(options: Mapping) -> None:
        """The model fuses features before any decoder sequence split."""
        if options.get("sequence_parallel") or options.get("decoder_cp_size", 1) != 1:
            raise ValueError("Qwen3-Omni requires decoder cp_size=1 and sequence_parallel=false")

    def parse_images(self, batch: Mapping) -> tuple[EncoderWorkItem, ...]:
        """Use one job per grid and concatenate image rows before video rows."""
        dtypes = {batch[key].dtype for key in self.input_fields if batch.get(key) is not None}
        if len(dtypes) > 1:
            raise ValueError("Image and video patches must share a dtype for parallel transport")
        jobs = []
        offset = 0
        for kind, pixel_key, grid_key in MEDIA_FIELDS:
            pixels, grids = batch.get(pixel_key), batch.get(grid_key)
            if pixels is None and grids is None:
                continue
            if pixels is None or grids is None or grids.ndim != 2 or grids.size(1) != 3:
                raise ValueError(f"Expected paired {pixel_key} and {grid_key} with THW grids")
            start = offset
            for grid in grids.tolist():
                if min(grid) <= 0 or grid[1] % self.side or grid[2] % self.side:
                    raise ValueError(f"Invalid {kind} grid for spatial merge: {grid}")
                rows = prod(grid) // self.merge
                jobs.append(EncoderWorkItem(
                    item_id=len(jobs), batch_index=0, sequence_length=rows, output_rows=rows,
                    decoder_token_start=offset, decoder_token_length=rows, payload_start=offset,
                    payload_stop=offset + rows, metadata={"kind": kind, "grid": tuple(grid)},
                ))
                offset += rows
            if pixels.shape != ((offset - start) * self.merge, self.empty_payload_shape[-1]):
                raise ValueError(f"{kind} patches do not match the grid")
        return tuple(jobs)

    def pack_payload(self, batch: Mapping, segments: Sequence[EncoderSegment]) -> Tensor:
        """Select this rank's complete spatial groups from the two input streams."""
        streams = [batch[key] for key in self.input_fields if batch.get(key) is not None]
        if not streams:
            return batch["input_ids"].new_zeros((1, *self.empty_payload_shape), dtype=torch.float32)
        return pack_patches(torch.cat(streams), segments, self.merge)

    def encode_vision(self, patches: Tensor, partition: VisionPartition) -> Tensor:
        """Run the shared tower and route all levels in the same communication."""
        grids = [item.metadata["grid"] for item in partition.items] or [(1, self.side, self.side)]
        main, deepstack = self.model.thinker.get_image_features(
            pixel_values=patches,
            image_grid_thw=torch.tensor(grids, device=patches.device), partition=partition,
        )
        return torch.cat([main, *deepstack], dim=-1)

    def restore_features(self, records: Sequence[EncoderFeature], anchor: Tensor) -> dict[str, Tensor]:
        """Restore the modality and the explicit level dimension after routing.

        For three routed video rows of width 64 and two levels, return
        {"video": x} with shape [3, 2, 32].
        """
        features = {}
        for kind in ("image", "video"):
            rows = [value for item, value in records if item.metadata["kind"] == kind]
            if rows:
                features[kind] = (torch.cat(rows) + anchor).unflatten(-1, (self.levels, -1))
        return features
