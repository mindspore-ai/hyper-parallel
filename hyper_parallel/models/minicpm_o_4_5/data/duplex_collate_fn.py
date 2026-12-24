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
"""Collator for the MiniCPM-o 4.5 full-duplex audio training samples."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F


def _pad_1d(values: Sequence[torch.Tensor], pad_value: int | float) -> torch.Tensor:
    """Right-pad one-dimensional tensors to the batch maximum length."""
    max_len = max(int(value.numel()) for value in values)
    output = torch.full(
        (len(values), max_len), pad_value, dtype=values[0].dtype, device=values[0].device,
    )
    for index, value in enumerate(values):
        output[index, :value.numel()] = value
    return output


def _pad_audio_features(features: Sequence[torch.Tensor]) -> torch.Tensor:
    """Zero-pad ragged mel windows and concatenate all audio chunks along dim 0."""
    max_frames = max(int(tensor.shape[-1]) for tensor in features)
    padded = [
        F.pad(tensor, (0, max_frames - tensor.shape[-1])) if tensor.shape[-1] < max_frames else tensor
        for tensor in features
    ]
    return torch.cat(padded, dim=0)


class MiniCPMODuplexCollator:
    """Collate EmiliaDuplex examples for the time-aligned duplex forward."""

    def __init__(self, max_seq_len: int | None = None, pad_to_length: bool = True) -> None:
        """Store the flat-trainer text padding budget."""
        self.max_seq_len = max_seq_len
        self.pad_to_length = pad_to_length

    def _flat_text_fields(self, model_samples: Sequence[Mapping[str, Any]]):
        """Build the flat text fields consumed by the Trainer token counter."""
        flat_ids = []
        flat_labels = []
        lengths = []
        for sample in model_samples:
            prompt_id = sample["duplex_prompt_ids"].long()
            flat_ids.append(torch.cat([prompt_id, sample["duplex_output_ids"].long()]))
            flat_labels.append(torch.cat([
                torch.full((prompt_id.numel(),), -100, dtype=torch.long),
                sample["duplex_output_labels"].long(),
            ]))
            lengths.append(int(prompt_id.numel() + sample["duplex_output_ids"].numel()))
        text_ids = _pad_1d(flat_ids, 0)
        text_labels = _pad_1d(flat_labels, -100)
        target_len = text_ids.shape[1]
        if self.pad_to_length and self.max_seq_len and target_len < self.max_seq_len:
            target_len = self.max_seq_len
        if text_ids.shape[1] < target_len:
            pad_len = target_len - text_ids.shape[1]
            text_ids = torch.nn.functional.pad(text_ids, (0, pad_len), value=0)
            text_labels = torch.nn.functional.pad(text_labels, (0, pad_len), value=-100)
        attention_mask = torch.zeros_like(text_ids)
        for index, length in enumerate(lengths):
            attention_mask[index, :length] = 1
        position_ids = torch.arange(target_len, dtype=torch.long).unsqueeze(0).expand(
            len(model_samples), -1,
        ).clone()
        position_ids = torch.where(
            attention_mask.bool(), position_ids, torch.zeros_like(position_ids),
        )
        return text_ids, text_labels, attention_mask, position_ids
 
    @staticmethod
    def _frame_labels(
            output_labels: torch.Tensor, output_steps: torch.Tensor, output_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Group the flat per-step output labels into the frame supervision matrix.

        The duplex loss family is aggregated by the Trainer through
        ``frame_tokens`` (counted from ``frame_labels != IGNORE``), matching
        the duplex-copy supervision family. Each audio-token step contributes
        one frame row holding its decision token label plus that step's text
        labels; padding uses IGNORE so it never counts.
        """
        batch_size = output_labels.shape[0]
        per_sample: list[list[list[int]]] = []
        max_frames = 1
        max_tokens = 1
        for b in range(batch_size):
            o_len = int(output_lengths[b].item())
            steps = output_steps[b, :o_len].tolist()
            labels = output_labels[b, :o_len].tolist()
            groups: list[list[int]] = []
            prev_step = None
            for step, label in zip(steps, labels):
                if step != prev_step:
                    groups.append([])
                    prev_step = step
                groups[-1].append(label)
            per_sample.append(groups)
            max_frames = max(max_frames, len(groups))
            max_tokens = max(max_tokens, max((len(g) for g in groups), default=1))
        matrix = torch.full((batch_size, max_frames, max_tokens), -100, dtype=torch.long)
        for b, groups in enumerate(per_sample):
            for f, group in enumerate(groups):
                matrix[b, f, :len(group)] = torch.tensor(group, dtype=torch.long)
        return matrix

    def __call__(self, model_samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Build one micro-batch of MiniCPM-o full-duplex inputs."""
        if not model_samples:
            raise ValueError("model_samples must contain at least one MiniCPM-o duplex sample")
        prompt_ids = _pad_1d([sample["duplex_prompt_ids"] for sample in model_samples], 0)
        output_ids = _pad_1d([sample["duplex_output_ids"] for sample in model_samples], 0)
        output_labels = _pad_1d(
            [sample["duplex_output_labels"] for sample in model_samples], -100,
        )
        output_steps = _pad_1d([sample["duplex_output_steps"] for sample in model_samples], 0)
        frame_weights = _pad_1d([
            sample.get(
                "duplex_frame_weights",
                (sample["duplex_output_labels"] != -100).float(),
            ).float()
            for sample in model_samples
        ], 0.0)
        prompt_lengths = torch.tensor(
            [int(sample["duplex_prompt_ids"].numel()) for sample in model_samples], dtype=torch.long,
        )
        output_lengths = torch.tensor(
            [int(sample["duplex_output_ids"].numel()) for sample in model_samples], dtype=torch.long,
        )
        yield_labels = _pad_1d(
            [sample["duplex_yield_labels"].float() for sample in model_samples], 0.0,
        )
        yield_mask = _pad_1d(
            [sample["duplex_yield_mask"].bool() for sample in model_samples], False,
        )
        text_ids, text_labels, attention_mask, position_ids = self._flat_text_fields(model_samples)
        audio_features = _pad_audio_features([sample["audio_features"] for sample in model_samples])
        frame_labels = self._frame_labels(output_labels, output_steps, output_lengths)
        batch: dict[str, Any] = {
            "input_ids": text_ids,
            "labels": text_labels,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "frame_labels": frame_labels,
            "duplex_prompt_ids": prompt_ids,
            "duplex_prompt_lengths": prompt_lengths,
            "duplex_output_ids": output_ids,
            "duplex_output_labels": output_labels,
            "duplex_output_steps": output_steps,
            "duplex_output_lengths": output_lengths,
            "duplex_frame_weights": frame_weights,
            "duplex_yield_labels": yield_labels,
            "duplex_yield_mask": yield_mask,
            "audio_features": audio_features,
            "audio_feature_lens": [sample["audio_feature_lens"] for sample in model_samples],
        }
        return batch


def build_minicpm_o_duplex_collate_fn(
        mesh_context: Any | None = None,
        pad_to_length: bool = True,
        max_seq_len: int | None = None,
) -> MiniCPMODuplexCollator:
    """Build the MiniCPM-o full-duplex collator (FSDP data-parallel recipe)."""
    del mesh_context
    return MiniCPMODuplexCollator(max_seq_len=max_seq_len, pad_to_length=pad_to_length)


__all__ = ["MiniCPMODuplexCollator", "build_minicpm_o_duplex_collate_fn"]
