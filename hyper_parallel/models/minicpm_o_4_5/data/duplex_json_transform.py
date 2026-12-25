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
"""MiniCPM-o 4.5 duplex JSON transform for the submit-side flat format.

Consumes one record from ``prepare_emilia_duplex_stream_minicpmo_data.py``::

    {"session_id": ..., "language": ..., "audio_path": "audio/<sid>.wav",
     "prefix_input_ids": [...], "num_frames": N,
     "frames": [{"tokens": [...], "labels": [...], "weights": [...],
                 "yield_label": 0.0|1.0}, ...]}

The JSON frames live on the 80 ms training clock (``N = seconds / 0.08``)
while the model produces audio embeddings at 10 Hz (``T = seconds / 0.1``,
so ``N > T``). Both clocks are mapped onto the submit-side flat fields with
the duplex copy's proportional audio split (``duplex_forward.py``): frame
``f`` owns audio steps ``[(f*T)//N, ((f+1)*T)//N)``. A frame with a
non-empty chunk attaches its tokens after the chunk's last audio step and
supervises its yield label there; a frame with an empty chunk attaches its
tokens right after the previous frame's tokens (same audio step) and has
no yield readout. Because steps are non-decreasing, the flat builder
reproduces the duplex copy's interleaving exactly. One documented
deviation: frame 0 always has an empty chunk (``T < N``), and the flat
builder cannot place a token before audio step 0, so frame 0's token is
read after the first audio embedding instead of before it (an informed
listen decision; one token out of ~1000 per session).

The per-sample output feeds ``build_minicpm_o_duplex_collate_fn`` and
``MiniCPMO._forward_duplex`` unchanged:

* ``duplex_prompt_ids``   -- the record's ``prefix_input_ids``;
* ``duplex_output_ids``   -- flat concat of all frames' tokens;
* ``duplex_output_labels`` -- flat concat of all frames' labels;
* ``duplex_output_steps`` -- the audio step each token attaches after;
* ``duplex_frame_weights`` -- flat concat of all frames' weights;
* ``duplex_yield_labels`` / ``duplex_yield_mask`` -- per audio step (size
  ``T``): the owning frame's yield target and its supervision mask;
* ``audio_features`` / ``audio_feature_lens`` -- the checkpoint Whisper
  mel features of the session's user-channel waveform.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import numpy as np
import soundfile as sf
import torch

from hyper_parallel.data.constants import ONLINE_SOURCE_PATH_KEY
from hyper_parallel.data.omni.omni_transform import OmniDataTransform


def _audio_file_path(sample: Mapping[str, Any]) -> str:
    """Resolve one record's audio path relative to its source JSON file."""
    audio_path = str(sample["audio_path"])
    if os.path.isabs(audio_path):
        return audio_path
    source_path = sample.get(ONLINE_SOURCE_PATH_KEY)
    if not source_path:
        raise ValueError("duplex JSON record is missing its source path context")
    source_directory = os.path.dirname(os.path.abspath(str(source_path)))
    return os.path.join(source_directory, audio_path)


class MiniCPMODuplexJsonTransform(OmniDataTransform):
    """Encode one duplex JSON record into the flat per-sample duplex fields."""

    def is_valid_sample(self, sample: Mapping[str, Any]) -> bool:
        """Keep records with a non-empty frame timeline and prompt prefix."""
        frames = sample.get("frames")
        prefix = sample.get("prefix_input_ids")
        return (
            isinstance(frames, list)
            and bool(frames)
            and isinstance(prefix, list)
            and bool(prefix)
        )

    def _load_waveform(self, sample: Mapping[str, Any]) -> np.ndarray:
        """Decode the session's user-channel audio as mono float32."""
        waveform, sample_rate = sf.read(_audio_file_path(sample), dtype="float32", always_2d=False)
        if sample_rate != 16000:
            raise ValueError(f"duplex JSON audio must be 16 kHz, got {sample_rate}")
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim > 1:
            waveform = waveform[:, 0]
        return np.ascontiguousarray(waveform, dtype=np.float32)

    def _extract_features(self, waveform: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the checkpoint audio processor and return features plus mel lengths."""
        features, lengths, _ = self.processor.audio_feature_extract(
            [waveform], sampling_rate=16000,
        )
        features = torch.as_tensor(features, dtype=torch.float32)
        if features.ndim == 2:
            features = features.unsqueeze(0)
        if features.numel() == 0:
            raise ValueError("audio processor returned empty features")
        if isinstance(lengths, list):
            lengths = lengths[0] if lengths else []
        lengths = torch.as_tensor(lengths, dtype=torch.long).reshape(-1)
        if lengths.numel() == 0:
            raise ValueError("audio processor returned no feature lengths")
        return features, lengths

    @staticmethod
    def _audio_token_count(lengths: torch.Tensor) -> int:
        """Mirror MiniCPM-o's CNN + 5x average-pooling token count formula."""
        pool_step = 5
        total = 0
        for length in lengths.tolist():
            after_cnn = (int(length) - 1) // 2 + 1
            if after_cnn >= pool_step:
                total += (after_cnn - pool_step) // pool_step + 1
        return total

    def encode_sample(self, sample: dict[str, Any]) -> dict[str, Any] | None:
        """Encode one duplex JSON record, or return None to skip it."""
        frames = sample["frames"]
        num_frames = len(frames)

        waveform = self._load_waveform(sample)
        features, lengths = self._extract_features(waveform)
        audio_tokens = self._audio_token_count(lengths)
        if audio_tokens <= 0:
            raise ValueError("duplex JSON sample produced zero audio tokens")

        ids: list[int] = []
        labels: list[int] = []
        weights: list[float] = []
        steps: list[int] = []
        yield_labels = torch.zeros(audio_tokens, dtype=torch.float32)
        yield_mask = torch.zeros(audio_tokens, dtype=torch.bool)

        for frame_index, frame in enumerate(frames):
            frame_ids = [int(token) for token in frame["tokens"]]
            frame_labels = [int(token) for token in frame["labels"]]
            frame_weights = [float(value) for value in frame["weights"]]
            if not (len(frame_ids) == len(frame_labels) == len(frame_weights)):
                raise ValueError(
                    f"duplex JSON frame {frame_index} has mismatched "
                    "tokens/labels/weights lengths"
                )
            audio_start = (frame_index * audio_tokens) // num_frames
            audio_end = ((frame_index + 1) * audio_tokens) // num_frames
            # Tokens attach after the frame's last audio step; an empty
            # chunk (audio_end == audio_start) reuses the previous frame's
            # step, matching the duplex copy's interleaving. Frame 0 clamps
            # to step 0 (see the module docstring's deviation note).
            frame_step = max(audio_end - 1, 0)
            ids.extend(frame_ids)
            labels.extend(frame_labels)
            weights.extend(frame_weights)
            steps.extend([frame_step] * len(frame_ids))
            if audio_end > audio_start:
                yield_value = float(frame.get("yield_label", 0.0))
                yield_labels[audio_end - 1] = yield_value
                yield_mask[audio_end - 1] = yield_value >= 0.0

        return {
            "duplex_prompt_ids": torch.tensor(
                [int(token) for token in sample["prefix_input_ids"]], dtype=torch.long
            ),
            "duplex_output_ids": torch.tensor(ids, dtype=torch.long),
            "duplex_output_labels": torch.tensor(labels, dtype=torch.long),
            "duplex_output_steps": torch.tensor(steps, dtype=torch.long),
            "duplex_frame_weights": torch.tensor(weights, dtype=torch.float32),
            "duplex_yield_labels": yield_labels,
            "duplex_yield_mask": yield_mask,
            "audio_features": features,
            "audio_feature_lens": lengths,
        }


def build_minicpm_o_duplex_json_transform(
        *, processor: Any = None, max_seq_len: int = 2048,
        training_mode: str = "sft", **transform_options: Any,
) -> MiniCPMODuplexJsonTransform:
    """Build the duplex JSON transform for the flat submit-side format."""
    del transform_options
    if processor is None:
        raise ValueError("processor is required for the duplex JSON transform")
    if training_mode != "sft":
        raise ValueError("duplex JSON transform supports training_mode=\"sft\" only")
    return MiniCPMODuplexJsonTransform(
        max_seq_len=max_seq_len, processor=processor, training_mode=training_mode,
    )


__all__ = [
    "MiniCPMODuplexJsonTransform",
    "build_minicpm_o_duplex_json_transform",
]

