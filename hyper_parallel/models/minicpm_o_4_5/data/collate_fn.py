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
"""MiniCPM-o 4.5 family collator: OmniCollator plus the model's nested fields.

The shared ``OmniCollator`` pads token fields and concatenates tensor media.
MiniCPM-o's upstream forward consumes per-sample Python lists for
``pixel_values``/``tgt_sizes``/``image_bound``/``audio_*`` because each image
has a variable number of slices and each sample a variable number of audio
segments. Those fields are therefore kept as per-sample lists here, and the
ragged audio-feature tensors are zero-padded to a shared mel length and
concatenated along their audio-segment axis.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from hyper_parallel.data.batching.build_collate_fn import build_omni_collate_fn

_LIST_FIELDS = (
    "pixel_values", "tgt_sizes", "image_bound", "audio_bounds", "audio_feature_lens",
)


class MiniCPMO45Collator:
    """Collate MiniCPM-o samples through ``OmniCollator`` with per-sample media."""

    def __init__(self, omni_collator: Any) -> None:
        """Store the shared collator that handles the generic Omni token fields."""
        self.omni_collator = omni_collator

    @staticmethod
    def _take_bounds(sample: dict[str, Any], key: str) -> torch.Tensor:
        """Pop one bounds field and normalize it to a cloned ``[N, 2]`` long tensor."""
        value = sample.pop(key, None)
        if value is None:
            return torch.empty((0, 2), dtype=torch.long)
        if not torch.is_tensor(value):
            value = torch.as_tensor(value, dtype=torch.long)
        return value.clone().long().reshape(-1, 2)

    @staticmethod
    def _take_vector(sample: dict[str, Any], key: str) -> torch.Tensor:
        """Pop one vector field and normalize it to a cloned 1-D long tensor."""
        value = sample.pop(key, None)
        if value is None:
            return torch.empty((0,), dtype=torch.long)
        if not torch.is_tensor(value):
            value = torch.as_tensor(value, dtype=torch.long)
        return value.clone().long().reshape(-1)

    @classmethod
    def _take_sample(
            cls, model_sample: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], torch.Tensor | None]:
        """Split one sample into Omni token fields, per-sample media, and audio features."""
        sample = {name: value for name, value in model_sample.items() if value is not None}
        pixel_values = sample.pop("pixel_values", None)
        if isinstance(pixel_values, torch.Tensor):
            pixel_values = list(pixel_values)
        media = {
            "pixel_values": [] if pixel_values is None else list(pixel_values),
            "tgt_sizes": None,  # filled below
            "image_bound": cls._take_bounds(sample, "image_bound"),
            "audio_bounds": cls._take_bounds(sample, "audio_bounds"),
            "audio_feature_lens": cls._take_vector(sample, "audio_feature_lens"),
        }
        tgt_sizes = sample.pop("tgt_sizes", None)
        if tgt_sizes is None:
            tgt_sizes = torch.empty((0, 2), dtype=torch.long)
        elif not torch.is_tensor(tgt_sizes):
            tgt_sizes = torch.as_tensor(tgt_sizes, dtype=torch.long).reshape(-1, 2)
        media["tgt_sizes"] = tgt_sizes.clone().long()
        features = sample.pop("audio_features", None)
        if features is not None:
            features = torch.as_tensor(features, dtype=torch.float32)
            features = None if features.numel() == 0 else features
        return sample, media, features

    @staticmethod
    def _pad_audio_features(audio_features: Sequence[torch.Tensor | None]) -> torch.Tensor | None:
        """Zero-pad ragged audio features to the batch's longest mel length and concatenate."""
        valid = [features for features in audio_features if features is not None]
        if not valid:
            return None
        max_frames = max(features.shape[-1] for features in valid)
        padded = [
            F.pad(features, (0, max_frames - features.shape[-1])) if features is not None else None
            for features in audio_features
        ]
        return torch.cat([features for features in padded if features is not None], dim=0)

    def __call__(self, model_samples: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
        """Collate one micro-batch of MiniCPM-o samples."""
        if not model_samples:
            raise ValueError("model_samples must contain at least one MiniCPM-o sample")
        family: dict[str, list[Any]] = {name: [] for name in _LIST_FIELDS}
        audio_features: list[torch.Tensor | None] = []
        omni_samples: list[dict[str, Any]] = []
        for model_sample in model_samples:
            sample, media, features = self._take_sample(model_sample)
            for name in _LIST_FIELDS:
                family[name].append(media[name])
            audio_features.append(features)
            omni_samples.append(sample)

        batch = dict(self.omni_collator(omni_samples))
        for name in _LIST_FIELDS:
            batch[name] = family[name]
        padded_features = self._pad_audio_features(audio_features)
        if padded_features is not None:
            batch["audio_features"] = padded_features
        return batch


def build_minicpm_o_collate_fn(
        mesh_context: Any | None = None,
        pad_to_length: bool = True,
        max_seq_len: int | None = None,
) -> MiniCPMO45Collator:
    """Build the MiniCPM-o 4.5 collator over the shared OmniCollator."""
    omni_collator = build_omni_collate_fn(
        mesh_context=mesh_context, pad_to_length=pad_to_length, max_seq_len=max_seq_len,
    )
    return MiniCPMO45Collator(omni_collator)


__all__ = ["MiniCPMO45Collator", "build_minicpm_o_collate_fn"]
