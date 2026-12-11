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
"""Qwen3-Omni family collator: OmniCollator plus Qwen3-Omni batch fields.

The shared :class:`~hyper_parallel.data.batching.OmniCollator` handles the
generic Omni contract (union-of-fields collation, media concatenation, token
padding). Qwen3-Omni samples additionally carry fields whose collation
semantics are family-specific — the packed-mel ``input_features`` with its
``audio_feature_lengths``, the ``video_second_per_grid`` M-RoPE step, and the
batch-global ``use_audio_in_video`` flag — so they are collated here instead
of widening the shared field tables.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch.utils.data import default_collate

from hyper_parallel.data.batching.build_collate_fn import build_omni_collate_fn

# Qwen3-Omni per-sample fields that must concatenate along dim 0: each
# sample contributes a variable number of rows (one per audio clip / video),
# so stacking into [batch, ...] is not defined. This parallels the shared
# OMNI_CONCAT_FIELDS packed-mel precedent (``audio_values``).
_CONCAT_FIELDS = frozenset({"input_features", "audio_feature_lengths", "video_second_per_grid"})

# Batch-global scalar flag: HF 4.57.1 consumes one bool per forward call, so
# samples are OR-ed together rather than stacked.
_OR_FIELDS = frozenset({"use_audio_in_video"})


class Qwen3OmniCollator:
    """Collate Qwen3-Omni samples through OmniCollator with family fields.

    Family fields (``_CONCAT_FIELDS``) concatenate along dim 0, the batch
    flag (``use_audio_in_video``) ORs across samples, and everything else
    defers to the shared OmniCollator.
    """

    def __init__(self, omni_collator: Any) -> None:
        """Store the shared collator that handles the generic Omni fields."""
        self.omni_collator = omni_collator

    def __call__(self, model_samples: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
        """Collate one micro-batch of Qwen3-Omni samples."""
        if not model_samples:
            raise ValueError("model_samples must contain at least one Qwen3-Omni sample")

        family_values: dict[str, list[Any]] = {}
        omni_samples = []
        for model_sample in model_samples:
            family_sample = {field: value for field, value in model_sample.items() if value is not None}
            for field in (*_CONCAT_FIELDS, *_OR_FIELDS):
                value = family_sample.pop(field, None)
                if value is not None:
                    family_values.setdefault(field, []).append(value)
            omni_samples.append(family_sample)

        batch = dict(self.omni_collator(omni_samples))
        for field, values in family_values.items():
            if field in _OR_FIELDS:
                batch[field] = any(bool(value) for value in values)
            elif isinstance(values[0], torch.Tensor):
                batch[field] = torch.cat(values, dim=0)
            else:
                batch[field] = default_collate(values)
        return batch


def build_qwen3_omni_collate_fn(
    mesh_context: Any | None = None,
    pad_to_length: bool = True,
    max_seq_len: int | None = None,
) -> Qwen3OmniCollator:
    """Build the Qwen3-Omni collator over the shared OmniCollator.

    Args:
        mesh_context: Runtime TP/CP topology injected by the Trainer; the
            shared collator derives its token alignment from it.
        pad_to_length: True pads every packed row to ``max_seq_len``; False
            pads to the aligned maximum actual row length. Defaults to True.
        max_seq_len: Maximum packed row length supplied by the Trainer;
            required when ``pad_to_length`` is True.

    Returns:
        The configured :class:`Qwen3OmniCollator`.
    """
    omni_collator = build_omni_collate_fn(
        mesh_context=mesh_context, pad_to_length=pad_to_length, max_seq_len=max_seq_len
    )
    return Qwen3OmniCollator(omni_collator)


__all__ = ["Qwen3OmniCollator", "build_qwen3_omni_collate_fn"]
