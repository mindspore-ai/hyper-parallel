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
"""EmiliaDuplex full-duplex audio transform for MiniCPM-o 4.5.

Each EmiliaDuplex row is a stereo 16 kHz conversation on an 80 ms model clock:
the left channel is user audio and the right channel is assistant audio
(``turns[].assistant_start_sample``/``assistant_end_sample`` locate replies on
the same clock). ``timeline_slots`` / ``yield_labels`` provide per-frame text
targets and per-frame yield decisions.

MiniCPM-o produces audio tokens at 10 Hz (one per 100 ms). This transform:

* decodes the user (left) channel and runs the checkpoint Whisper audio
  processor to obtain ``[num_chunks, n_mels, frames]`` features;
* re-encodes prompt and assistant text with the MiniCPM-o tokenizer (the
  parquet token ids belong to the AmphionLive tokenizer and are intentionally
  not fed to the model);
* assigns each assistant token a timestamp inside its turn's
  ``[reply_decision_frame, assistant_start_sample, assistant_end_sample]``
  window and maps it to a 100 ms audio-token step;
* emits one duplex decision token per step (listen by default, speak at each
  ``reply_decision_frame``, turn-eos at each ``assistant_end_sample``) ahead
  of that step's text tokens, weighted 0.2 / 0.5 / 0.5;
* resamples the 80 ms ``yield_labels`` onto the 100 ms audio-token clock
  (a step is positive when any covered frame is a yield frame and masked when
  all covered frames are ``-1``).

The result is a flat, collatable per-sample mapping. The model's duplex
forward serializes it as ``prompt + (audio_token, output_tokens)*``.
"""

from __future__ import annotations

import io
import os
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from hyper_parallel.data.omni.omni_transform import OmniDataTransform
from hyper_parallel.models.minicpm_o_4_5.data.chat_transform import _resample_audio

ZH_SYSTEM_PROMPT = "你是一名乐于助人的语音助手。你通过语音与用户交谈，直接回答用户的问题。"
EN_SYSTEM_PROMPT = (
    "You are a helpful voice assistant. You talk with the user by voice "
    "and answer their questions directly."
)
DEFAULT_SYSTEM_PROMPTS = {"zh": ZH_SYSTEM_PROMPT, "en": EN_SYSTEM_PROMPT}
DEFAULT_ASSISTANT_HEADER = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
DEFAULT_EOS_SUFFIX = "<|im_end|>"
FRAME_SECONDS = 0.08
AUDIO_TOKEN_SECONDS = 0.1
LISTEN_TOKEN_ID = 151705
SPEAK_TOKEN_ID = 151706
TURN_EOS_TOKEN_ID = 151717
LISTEN_TOKEN_WEIGHT = 0.2
SPEAK_TOKEN_WEIGHT = 0.5
TURN_EOS_TOKEN_WEIGHT = 0.5


class MiniCPMODuplexTransform(OmniDataTransform):
    """Turn one EmiliaDuplex row into MiniCPM-o full-duplex sample tensors."""

    def __init__(
            self, *, max_seq_len: int, processor: Any, training_mode: str = "sft",
            audio_channel: int = 0, sample_rate: int = 16000,
            system_prompt: str | None = None,
            system_prompts: Mapping[str, str] | None = None,
            assistant_header: str = DEFAULT_ASSISTANT_HEADER,
            eos_suffix: str = DEFAULT_EOS_SUFFIX,
            listen_token_id: int = LISTEN_TOKEN_ID,
            speak_token_id: int = SPEAK_TOKEN_ID,
            turn_eos_token_id: int = TURN_EOS_TOKEN_ID,
    ) -> None:
        """Store the processor, text template, and audio channel configuration."""
        OmniDataTransform.__init__(
            self, max_seq_len=max_seq_len, processor=processor, training_mode=training_mode,
        )
        if training_mode != "sft":
            raise ValueError(f"MiniCPMODuplexTransform supports sft only, got {training_mode!r}")
        if audio_channel < 0:
            raise ValueError("audio_channel must be non-negative")
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.audio_channel = int(audio_channel)
        self.sample_rate = int(sample_rate)
        self.system_prompt = system_prompt
        self.system_prompts = dict(system_prompts) if system_prompts is not None else dict(
            DEFAULT_SYSTEM_PROMPTS
        )
        self.assistant_header = assistant_header
        self.eos_suffix = eos_suffix
        self.listen_token_id = int(listen_token_id)
        self.speak_token_id = int(speak_token_id)
        self.turn_eos_token_id = int(turn_eos_token_id)

    # ------------------------------------------------------------------
    # Validation and audio decoding
    # ------------------------------------------------------------------
    def is_valid_sample(self, sample: Mapping[str, Any]) -> bool:
        """Keep aligned training rows with audio and a non-zero sampling weight."""
        status = sample.get("timing_status")
        if status is not None and status != "training_aligned":
            return False
        weight = sample.get("sampling_weight")
        if weight is not None and float(weight) <= 0:
            return False
        if sample.get("training_clock_frames") is None:
            return False
        return sample.get("audio") is not None

    @staticmethod
    def _decode_audio_bytes(payload: bytes) -> tuple[np.ndarray, int]:
        """Decode an audio container (EmiliaDuplex uses stereo FLAC)."""
        try:
            import soundfile as sf  # pylint: disable=import-outside-toplevel
        except ImportError as exc:
            raise ImportError(
                "EmiliaDuplex audio decoding requires the optional 'soundfile' package "
                "(pip install soundfile)"
            ) from exc
        waveform, sample_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
        return np.asarray(waveform.T, dtype=np.float32), int(sample_rate)

    @staticmethod
    def _decode_audio_path(path: str) -> tuple[np.ndarray, int]:
        """Decode one local audio file into channel-first float32."""
        try:
            import soundfile as sf  # pylint: disable=import-outside-toplevel
        except ImportError as exc:
            raise ImportError(
                "EmiliaDuplex audio decoding requires the optional 'soundfile' package "
                "(pip install soundfile)"
            ) from exc
        waveform, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        return np.asarray(waveform.T, dtype=np.float32), int(sample_rate)

    def _normalise_channels(self, waveform: Any) -> np.ndarray:
        """Normalise an in-memory waveform to a ``[channels, samples]`` float32 array."""
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim == 1:
            waveform = waveform[None, :]
        if waveform.ndim != 2:
            raise ValueError(f"audio waveform must be 1-D or 2-D, got shape {waveform.shape}")
        if waveform.shape[0] > waveform.shape[1] and waveform.shape[1] <= 8:
            waveform = waveform.T
        return np.ascontiguousarray(waveform, dtype=np.float32)

    def _resample_channels(self, waveform: np.ndarray, source_rate: int) -> np.ndarray:
        """Resample each channel to the configured model sampling rate."""
        if source_rate == self.sample_rate:
            return waveform
        channels = [
            _resample_audio(np.ascontiguousarray(channel, dtype=np.float32), source_rate, self.sample_rate)
            for channel in waveform
        ]
        return np.stack(channels, axis=0)

    def _load_audio(self, sample: Mapping[str, Any]) -> np.ndarray:
        """Return the selected mono channel (default: left/user channel)."""
        audio = sample.get("audio")
        declared_rate = int(sample.get("sample_rate_hz") or self.sample_rate)
        if isinstance(audio, Mapping):
            if audio.get("bytes") is not None:
                waveform, source_rate = self._decode_audio_bytes(bytes(audio["bytes"]))
            elif audio.get("path") is not None:
                waveform, source_rate = self._decode_audio_path(str(audio["path"]))
            elif audio.get("array") is not None:
                waveform, source_rate = self._normalise_channels(audio["array"]), declared_rate
            else:
                raise ValueError("audio mapping must provide bytes, path, or array")
        elif isinstance(audio, (bytes, bytearray, memoryview)):
            waveform, source_rate = self._decode_audio_bytes(bytes(audio))
        elif isinstance(audio, str):
            waveform, source_rate = self._decode_audio_path(audio)
        elif audio is not None:
            waveform, source_rate = self._normalise_channels(audio), declared_rate
        else:
            raise ValueError("EmiliaDuplex row is missing audio")
        waveform = self._resample_channels(waveform, source_rate)
        if self.audio_channel >= waveform.shape[0]:
            raise ValueError(
                f"audio_channel={self.audio_channel} is out of range for {waveform.shape[0]} channels"
            )
        return np.ascontiguousarray(waveform[self.audio_channel], dtype=np.float32)

    def _extract_audio_features(self, waveform: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the checkpoint audio processor and return features plus mel lengths."""
        features, lengths, _ = self.processor.audio_feature_extract(
            [waveform], sampling_rate=self.sample_rate,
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

    def _audio_token_count(self, lengths: torch.Tensor) -> int:
        """Mirror MiniCPM-o's CNN + 5x average-pooling token count formula."""
        pool_step = int(getattr(self.processor, "pool_step", 5))
        total = 0
        for length in lengths.tolist():
            after_cnn = (int(length) - 1) // 2 + 1
            if after_cnn >= pool_step:
                total += (after_cnn - pool_step) // pool_step + 1
        return total

    # ------------------------------------------------------------------
    # Text timeline
    # ------------------------------------------------------------------
    def _encode_text(self, text: str) -> list[int]:
        """Encode text with the MiniCPM-o tokenizer without extra special tokens."""
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        return [int(token) for token in encoded]

    def _encode_assistant_turn(self, text: str) -> tuple[list[int], list[int], list[int]]:
        """Split one assistant turn into header, content, and closing tokens."""
        header_ids = self._encode_text(self.assistant_header)
        eos_ids = self._encode_text(self.eos_suffix) if self.eos_suffix else []
        full_ids = self._encode_text(self.assistant_header + text + self.eos_suffix)
        prefix_ok = full_ids[:len(header_ids)] == header_ids
        suffix_ok = not eos_ids or full_ids[-len(eos_ids):] == eos_ids
        if prefix_ok and suffix_ok and len(full_ids) >= len(header_ids) + len(eos_ids):
            end = len(full_ids) - len(eos_ids) if eos_ids else len(full_ids)
            return header_ids, full_ids[len(header_ids):end], eos_ids
        content_ids = self._encode_text(text)
        return header_ids, content_ids, eos_ids

    def _prompt_ids(self, language: str) -> torch.Tensor:
        """Build the MiniCPM-o system prompt token ids."""
        if self.system_prompt is not None:
            system = self.system_prompt
        else:
            system = self.system_prompts.get(str(language).lower(), ZH_SYSTEM_PROMPT)
        if isinstance(system, list):
            tokens = [int(token) for token in system]
        else:
            tokens = self._encode_text(f"<|im_start|>system\n{system}<|im_end|>")
        if not tokens:
            raise ValueError("duplex system prompt tokenized to an empty sequence")
        return torch.tensor(tokens, dtype=torch.long)

    def _collect_events(self, turns: Any, sample_rate: int) -> list[tuple[float, int, int, bool]]:
        """Collect timestamped assistant tokens from the spoken turns."""
        events: list[tuple[float, int, int, bool]] = []
        order = 0
        for turn in turns or []:
            text = turn.get("assistant_text")
            if not isinstance(text, str) or not text:
                continue
            decision_frame = turn.get("reply_decision_frame")
            if decision_frame is None:
                decision_frame = 0
            decision_time = float(decision_frame) * FRAME_SECONDS
            start_sample = turn.get("assistant_start_sample")
            end_sample = turn.get("assistant_end_sample")
            start_time = float(start_sample) / sample_rate if start_sample is not None else decision_time
            end_time = float(end_sample) / sample_rate if end_sample is not None else start_time + FRAME_SECONDS
            if end_time <= start_time:
                end_time = start_time + FRAME_SECONDS
            content_start = max(decision_time, start_time)
            if end_time <= content_start:
                end_time = content_start + FRAME_SECONDS
            header_ids, content_ids, eos_ids = self._encode_assistant_turn(text)
            supervised = bool(turn.get("supervised", True))
            count = len(content_ids)
            span = end_time - content_start
            timings = [
                (header_ids, [decision_time] * len(header_ids)),
                (content_ids, [content_start + span * index / count for index in range(count)]),
                (eos_ids, [end_time] * len(eos_ids)),
            ]
            for tokens, times in timings:
                for token_id, token_time in zip(tokens, times):
                    events.append((float(token_time), order, int(token_id), supervised))
                    order += 1
        events.sort(key=lambda item: (item[0], item[1]))
        return events

    def _decision_steps(
            self, turns: Any, sample_rate: int, audio_tokens: int,
    ) -> tuple[set[int], set[int]]:
        """Derive the speak and turn-eos audio-token steps from the turn timeline."""
        speak_steps: set[int] = set()
        eos_steps: set[int] = set()
        last_step = audio_tokens - 1
        for turn in turns or []:
            if not isinstance(turn, Mapping):
                continue
            decision_frame = turn.get("reply_decision_frame")
            if decision_frame is not None:
                step = int(float(decision_frame) * FRAME_SECONDS / AUDIO_TOKEN_SECONDS)
                speak_steps.add(min(max(step, 0), last_step))
            end_sample = turn.get("assistant_end_sample")
            if end_sample is not None:
                step = int(float(end_sample) / sample_rate / AUDIO_TOKEN_SECONDS)
                eos_steps.add(min(max(step, 0), last_step))
        return speak_steps, eos_steps

    def _output_timeline(
            self, turns: Any, sample_rate: int, audio_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Emit one decision token per step ahead of that step's assistant text tokens."""
        speak_steps, eos_steps = self._decision_steps(turns, sample_rate, audio_tokens)
        events = self._collect_events(turns, sample_rate)
        text_events: list[list[tuple[int, bool]]] = [[] for _ in range(audio_tokens)]
        for token_time, _, token_id, supervised in events:
            step = min(max(int(token_time / AUDIO_TOKEN_SECONDS), 0), audio_tokens - 1)
            text_events[step].append((int(token_id), bool(supervised)))
        ids: list[int] = []
        labels: list[int] = []
        steps: list[int] = []
        frame_weights: list[float] = []
        for step in range(audio_tokens):
            if step in speak_steps:
                decision_id, decision_weight = self.speak_token_id, SPEAK_TOKEN_WEIGHT
            elif step in eos_steps:
                decision_id, decision_weight = self.turn_eos_token_id, TURN_EOS_TOKEN_WEIGHT
            else:
                decision_id, decision_weight = self.listen_token_id, LISTEN_TOKEN_WEIGHT
            steps.append(step)
            ids.append(decision_id)
            labels.append(decision_id)
            frame_weights.append(decision_weight)
            for token_id, supervised in text_events[step]:
                steps.append(step)
                ids.append(token_id)
                labels.append(token_id if supervised else -100)
                frame_weights.append(1.0 if supervised else 0.0)
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(steps, dtype=torch.long),
            torch.tensor(frame_weights, dtype=torch.float32),
        )

    @staticmethod
    def _yield_targets(raw_yield: Any, audio_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Resample 80 ms yield labels onto the 100 ms audio-token clock."""
        if raw_yield is None:
            raw_yield = []
        values = torch.as_tensor(list(raw_yield), dtype=torch.float32)
        targets = torch.zeros(audio_tokens, dtype=torch.float32)
        mask = torch.zeros(audio_tokens, dtype=torch.bool)
        for step in range(audio_tokens):
            # floor(4 * frame / 5) == step  <=>  ceil(5*step/4) <= frame < ceil(5*(step+1)/4)
            frame_start = (5 * step + 3) // 4
            frame_end = (5 * (step + 1) + 3) // 4
            if frame_start >= values.numel():
                continue
            segment = values[frame_start:min(frame_end, values.numel())]
            valid = segment >= 0
            if bool(valid.any()):
                targets[step] = 1.0 if bool((segment[valid] >= 0.5).any()) else 0.0
                mask[step] = True
        return targets, mask

    def encode_sample(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        """Encode one EmiliaDuplex row into MiniCPM-o full-duplex fields."""
        waveform = self._load_audio(sample)
        audio_features, audio_lens = self._extract_audio_features(waveform)
        audio_tokens = self._audio_token_count(audio_lens)
        if audio_tokens <= 0:
            raise ValueError("EmiliaDuplex sample produced zero audio tokens")
        prompt_ids = self._prompt_ids(sample.get("language", "zh"))
        output_ids, output_labels, output_steps, frame_weights = self._output_timeline(
            sample.get("turns"), int(sample.get("sample_rate_hz") or self.sample_rate), audio_tokens,
        )
        yield_labels, yield_mask = self._yield_targets(
            sample.get("yield_labels"), audio_tokens,
        )
        return {
            "duplex_prompt_ids": prompt_ids,
            "duplex_output_ids": output_ids,
            "duplex_output_labels": output_labels,
            "duplex_output_steps": output_steps,
            "duplex_frame_weights": frame_weights,
            "duplex_yield_labels": yield_labels,
            "duplex_yield_mask": yield_mask,
            "audio_features": audio_features,
            "audio_feature_lens": audio_lens,
        }


def build_minicpm_o_duplex_transform(
        *, processor: Any = None, max_seq_len: int = 4096, training_mode: str = "sft",
        audio_channel: int = 0, sample_rate: int = 16000,
        system_prompt: str | None = None,
        system_prompts: Mapping[str, str] | None = None,
        assistant_header: str = DEFAULT_ASSISTANT_HEADER,
        eos_suffix: str = DEFAULT_EOS_SUFFIX,
        listen_token_id: int = LISTEN_TOKEN_ID,
        speak_token_id: int = SPEAK_TOKEN_ID,
        turn_eos_token_id: int = TURN_EOS_TOKEN_ID,
) -> MiniCPMODuplexTransform:
    """Build the EmiliaDuplex full-duplex audio transform."""
    if processor is None:
        raise ValueError("processor is required for the MiniCPM-o duplex transform")
    return MiniCPMODuplexTransform(
        max_seq_len=max_seq_len, processor=processor, training_mode=training_mode,
        audio_channel=audio_channel, sample_rate=sample_rate, system_prompt=system_prompt,
        system_prompts=system_prompts, assistant_header=assistant_header, eos_suffix=eos_suffix,
        listen_token_id=listen_token_id, speak_token_id=speak_token_id,
        turn_eos_token_id=turn_eos_token_id,
    )


__all__ = [
    "DEFAULT_ASSISTANT_HEADER", "DEFAULT_SYSTEM_PROMPTS", "LISTEN_TOKEN_ID",
    "LISTEN_TOKEN_WEIGHT", "MiniCPMODuplexTransform", "SPEAK_TOKEN_ID", "SPEAK_TOKEN_WEIGHT",
    "TURN_EOS_TOKEN_ID", "TURN_EOS_TOKEN_WEIGHT", "build_minicpm_o_duplex_transform",
]
