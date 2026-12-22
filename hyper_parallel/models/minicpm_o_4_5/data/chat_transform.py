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
"""MiniCPM-o 4.5 chat transform: encode one multimodal conversation.

The transform mirrors LlamaFactory's ``minicpm_o`` training template and its
``MiniCPMVPlugin`` expansion rules, but emits the flat sample contract used by
HyperParallel's ``OmniCollator`` / ``OmniParallelBatch`` pipeline:

* the chat text is rendered with the ChatML-style MiniCPM template and the
  ``<image>`` / ``<audio>`` placeholders are expanded by the checkpoint
  processor into the model's slice/audio token spans;
* assistant responses (including their closing ``<|im_end|>`` and newline) are
  the only supervised positions;
* ``pixel_values`` is the per-image slice list the upstream ``MiniCPMO``
  vision tower expects, while ``tgt_sizes``, ``image_bound``, ``audio_bounds``
  and ``audio_feature_lens`` stay per-sample until the family collator.
"""

from __future__ import annotations

import io
import os
import re
import wave
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from hyper_parallel.data.constants import IGNORE_INDEX

DEFAULT_SYSTEM = "You are a helpful assistant. You can accept audio and text input and output voice and text."

_MEDIA_TOKENS = {"<image>": "image", "<audio>": "audio", "<video>": "video"}
_MEDIA_PATTERN = re.compile(r"(<image>|<audio>|<video>)")
_PROCESSOR_PATTERNS = {
    "image": "(<image>./</image>)",
    "audio": "(<audio>./</audio>)",
}
_PAD_FIELDS = ("input_ids", "attention_mask", "position_ids", "labels")


def _exact_token_id(tokenizer: Any, token: str) -> int:
    """Resolve a special token id without accepting the unk id as a match."""
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or token_id == getattr(tokenizer, "unk_token_id", None):
        raise ValueError(f"Cannot find token ({token}) in tokenizer vocab.")
    return int(token_id)


def _as_list(value: Any) -> list[Any]:
    """Return an empty list for None and copy sequence inputs."""
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _resample_audio(waveform: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample mono float32 audio with scipy when available."""
    if source_rate == target_rate or waveform.size == 0:
        return waveform
    try:
        from scipy.signal import resample_poly  # pylint: disable=import-outside-toplevel
    except ImportError:
        source_positions = np.arange(waveform.shape[0], dtype=np.float64)
        target_len = max(1, int(round(waveform.shape[0] * target_rate / source_rate)))
        target_positions = np.linspace(0.0, waveform.shape[0] - 1, target_len)
        return np.interp(target_positions, source_positions, waveform).astype(np.float32)
    from fractions import Fraction  # pylint: disable=import-outside-toplevel
    ratio = Fraction(target_rate, source_rate).limit_denominator(1000)
    return np.asarray(
        resample_poly(waveform, ratio.numerator, ratio.denominator), dtype=np.float32,
    )


class MiniCPMO45ChatTransform:
    """Encode one multimodal conversation into a flat MiniCPM-o sample."""

    def __init__(
            self, processor: Any, *, max_seq_len: int = 2048, default_system: str = DEFAULT_SYSTEM,
            max_slice_nums: int | None = None, sampling_rate: int = 16000,
            image_max_pixels: int = 768 * 768, video_fps: float = 2.0, video_maxlen: int = 128,
    ) -> None:
        """Store the processor, template, and media preprocessing options."""
        if processor is None:
            raise ValueError("processor is required for the MiniCPM-o data transform")
        self.processor = processor
        self.max_seq_len = int(max_seq_len)
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.image_processor = getattr(processor, "image_processor", None)
        self.default_system = default_system
        if max_slice_nums is None:
            max_slice_nums = getattr(self.image_processor, "max_slice_nums", 9)
        self.max_slice_nums = int(max_slice_nums)
        self.sampling_rate = int(sampling_rate)
        self.image_max_pixels = int(image_max_pixels)
        self.video_fps = float(video_fps)
        self.video_maxlen = int(video_maxlen)
        self._im_start_id = _exact_token_id(self.tokenizer, "<|im_start|>")
        self._assistant_header = self.tokenizer.encode("<|im_start|>assistant\n")
        if not isinstance(self._assistant_header, Sequence) or not self._assistant_header:
            raise ValueError("tokenizer cannot encode the MiniCPM-o assistant header")

    # ------------------------------------------------------------------
    # Message normalization
    # ------------------------------------------------------------------
    @staticmethod
    def _split_text(text: str, queues: dict[str, list[Any]]) -> list[dict[str, Any]]:
        """Split a text span on media placeholders and bind queued media."""
        parts: list[dict[str, Any]] = []
        for chunk in _MEDIA_PATTERN.split(text):
            if not chunk:
                continue
            media_type = _MEDIA_TOKENS.get(chunk)
            if media_type is None:
                parts.append({"type": "text", "text": chunk})
                continue
            if not queues[media_type]:
                raise ValueError(
                    f"message content contains a {chunk} placeholder but no matching media is available"
                )
            parts.append({"type": media_type, "ref": queues[media_type].pop(0)})
        return parts

    @staticmethod
    def _block_ref(block: dict[str, Any], media_type: str) -> Any:
        """Return the first present media reference field of a content block."""
        for key in (media_type, "url", "path", "image_url"):
            value = block.get(key)
            if value is None:
                continue
            if key == "image_url" and isinstance(value, dict):
                return value.get("url")
            return value
        return None

    def _normalise_content(self, content: Any, queues: dict[str, list[Any]]) -> list[dict[str, Any]]:
        """Expand one message content string/list into ordered media/text blocks."""
        if content is None:
            return []
        if isinstance(content, str):
            return self._split_text(content, queues)
        if not isinstance(content, list):
            raise ValueError("MiniCPM-o message content must be a string or a content-part list")
        blocks: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, str):
                blocks.extend(self._split_text(part, queues))
                continue
            if not isinstance(part, Mapping):
                raise ValueError(f"unsupported content part: {type(part).__name__}")
            part_type = part.get("type")
            if part_type in (None, "text"):
                blocks.extend(self._split_text(str(part.get("text", "")), queues))
                continue
            media_type = {"image_url": "image"}.get(part_type, part_type)
            if media_type not in queues:
                raise ValueError(f"unsupported content part type: {part_type!r}")
            ref = self._block_ref(part, media_type)
            if ref is None:
                if not queues[media_type]:
                    raise ValueError(f"content contains a {media_type} block without a matching media input")
                ref = queues[media_type].pop(0)
            blocks.append({"type": media_type, "ref": ref})
        return blocks

    def _normalise_messages(
            self, messages: Any, images: Any = None, audios: Any = None, videos: Any = None,
    ) -> list[dict[str, Any]]:
        """Turn messages and top-level media lists into ordered content blocks."""
        if not isinstance(messages, list) or not messages:
            raise ValueError("MiniCPM-o sample must contain a non-empty messages list")
        queues = {
            "image": _as_list(images),
            "audio": _as_list(audios),
            "video": _as_list(videos),
        }
        normalized: list[dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, Mapping):
                raise ValueError("MiniCPM-o message must be a mapping")
            role = message.get("role")
            if not isinstance(role, str) or not role:
                raise ValueError("MiniCPM-o message requires a non-empty role")
            blocks = self._normalise_content(message.get("content"), queues)
            normalized.append({"role": role, "content": blocks})
        leftovers = {name: len(queue) for name, queue in queues.items() if queue}
        if leftovers:
            raise ValueError(f"media inputs were not consumed by placeholders: {leftovers}")
        return normalized

    # ------------------------------------------------------------------
    # Media loading
    # ------------------------------------------------------------------
    @staticmethod
    def _load_image(ref: Any) -> Any:
        """Decode one image reference into a PIL RGB image."""
        from PIL import Image  # pylint: disable=import-outside-toplevel
        if isinstance(ref, Image.Image):
            return ref.convert("RGB")
        if isinstance(ref, Mapping):
            if ref.get("bytes") is not None:
                return MiniCPMO45ChatTransform._load_image(ref["bytes"])
            if ref.get("path") is not None:
                return MiniCPMO45ChatTransform._load_image(ref["path"])
            raise ValueError("image mapping must provide bytes or path")
        if isinstance(ref, (bytes, bytearray, memoryview)):
            with Image.open(io.BytesIO(bytes(ref))) as image:
                return image.convert("RGB")
        if isinstance(ref, np.ndarray):
            return Image.fromarray(ref).convert("RGB")
        if isinstance(ref, str):
            with Image.open(ref) as image:
                return image.convert("RGB")
        raise ValueError(f"unsupported image input type: {type(ref).__name__}")

    def _regularize_image(self, image: Any, max_pixels: int, min_pixels: int) -> Any:
        """Downscale oversized images (and gently upscale tiny ones) as LlamaFactory does."""
        from PIL import Image  # pylint: disable=import-outside-toplevel
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError("image has invalid dimensions")
        pixels = width * height
        scale = 1.0
        if max_pixels > 0 and pixels > max_pixels:
            scale = (max_pixels / pixels) ** 0.5
        elif min_pixels > 0 and pixels < min_pixels:
            scale = (min_pixels / pixels) ** 0.5
        if scale == 1.0:
            return image
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        return image.resize(new_size, resample=Image.Resampling.BICUBIC)

    @staticmethod
    def _normalise_audio_array(reference: Any) -> np.ndarray:
        """Convert an array/tensor-like audio payload to mono float32."""
        waveform = np.asarray(reference, dtype=np.float32)
        if waveform.ndim == 2:
            # Accept both (channels, samples) and (samples, channels).
            if waveform.shape[0] <= 8 and waveform.shape[0] < waveform.shape[1]:
                waveform = waveform.mean(axis=0)
            else:
                waveform = waveform.mean(axis=-1)
        if waveform.ndim != 1:
            raise ValueError(f"audio must be mono or channel-first/stereo, got shape {waveform.shape}")
        return np.ascontiguousarray(waveform, dtype=np.float32)

    def _load_audio_file(self, path: str) -> np.ndarray:
        """Decode an audio file with soundfile/librosa, or the WAV stdlib fallback."""
        try:
            import soundfile as sf  # pylint: disable=import-outside-toplevel
        except ImportError:
            sf = None
        if sf is not None:
            waveform, sample_rate = sf.read(path, dtype="float32", always_2d=False)
            return self._finish_audio(waveform, int(sample_rate))
        try:
            import librosa  # pylint: disable=import-outside-toplevel
        except ImportError:
            librosa = None
        if librosa is not None:
            waveform, _ = librosa.load(path, sr=self.sampling_rate, mono=True)
            return np.asarray(waveform, dtype=np.float32)
        return self._load_wav_path(path)

    def _load_audio(self, ref: Any) -> np.ndarray:
        """Decode one audio reference into mono float32 at 16 kHz."""
        if isinstance(ref, torch.Tensor):
            return self._normalise_audio_array(ref.detach().cpu().float().numpy())
        if isinstance(ref, Mapping):
            for key, loader in (
                    ("array", self._load_audio),
                    ("bytes", lambda value: self._decode_audio_bytes(bytes(value))),
                    ("path", self._load_audio),
            ):
                if ref.get(key) is not None:
                    return loader(ref[key])
            raise ValueError("audio mapping must provide array, bytes, or path")
        if isinstance(ref, (bytes, bytearray, memoryview)):
            return self._decode_audio_bytes(bytes(ref))
        if isinstance(ref, (np.ndarray, list, tuple)):
            return self._normalise_audio_array(ref)
        if isinstance(ref, str):
            return self._load_audio_file(ref)
        raise ValueError(f"unsupported audio input type: {type(ref).__name__}")

    def _finish_audio(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        """Convert to mono float32 and resample to the model sampling rate."""
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=-1)
        return _resample_audio(np.ascontiguousarray(waveform, dtype=np.float32), sample_rate, self.sampling_rate)

    def _decode_audio_bytes(self, payload: bytes) -> np.ndarray:
        """Decode in-memory bytes with soundfile, or as a WAV container."""
        try:
            import soundfile as sf  # pylint: disable=import-outside-toplevel
        except ImportError:
            sf = None
        if sf is not None:
            waveform, sample_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=False)
            return self._finish_audio(waveform, int(sample_rate))
        with wave.open(io.BytesIO(payload), "rb") as reader:
            return self._read_wav(reader)

    def _load_wav_path(self, path: str) -> np.ndarray:
        """Decode a PCM WAV file with the standard library."""
        with wave.open(path, "rb") as reader:
            return self._read_wav(reader)

    def _read_wav(self, reader: wave.Wave_read) -> np.ndarray:
        """Read one ``wave`` reader into mono float32 at the model sampling rate."""
        channels = reader.getnchannels()
        sample_width = reader.getsampwidth()
        sample_rate = reader.getframerate()
        frames = reader.readframes(reader.getnframes())
        dtype_map = {1: np.uint8, 2: np.int16, 4: np.int32}
        if sample_width not in dtype_map:
            raise ValueError(f"unsupported WAV sample width: {sample_width} bytes")
        data = np.frombuffer(frames, dtype=dtype_map[sample_width]).astype(np.float32)
        if sample_width == 1:
            data = (data - 128.0) / 128.0
        elif sample_width == 2:
            data = data / 32768.0
        else:
            data = data / 2147483648.0
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=-1)
        return _resample_audio(np.ascontiguousarray(data, dtype=np.float32), sample_rate, self.sampling_rate)

    def _load_video(self, ref: Any) -> list[Any]:
        """Decode a video reference into a frame list sampled at ``video_fps``."""
        if isinstance(ref, Mapping):
            if ref.get("frames") is not None:
                return [self._load_image(frame) for frame in ref["frames"]]
            if ref.get("path") is not None:
                return self._load_video(ref["path"])
            if ref.get("bytes") is not None:
                return self._decode_video_bytes(bytes(ref["bytes"]))
            raise ValueError("video mapping must provide frames, path, or bytes")
        if isinstance(ref, (bytes, bytearray, memoryview)):
            return self._decode_video_bytes(bytes(ref))
        if isinstance(ref, (list, tuple)):
            return [self._load_image(frame) for frame in ref]
        if isinstance(ref, str):
            return self._decode_video_path(ref)
        raise ValueError(f"unsupported video input type: {type(ref).__name__}")

    def _sample_video_frames(self, frames: list[Any]) -> list[Any]:
        """Limit frame count to ``video_maxlen`` after fps sampling."""
        if len(frames) > self.video_maxlen > 0:
            return frames[: self.video_maxlen]
        return frames

    def _decode_video_path(self, path: str) -> list[Any]:
        """Decode a video file with OpenCV at the configured frame rate."""
        import cv2  # pylint: disable=import-outside-toplevel
        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            raise ValueError(f"cannot open video file: {path}")
        frames: list[Any] = []
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        step = max(1, int(round(fps / self.video_fps))) if fps > 0 and self.video_fps > 0 else 1
        index = 0
        try:
            while len(frames) < self.video_maxlen:
                ok, frame = capture.read()
                if not ok:
                    break
                if index % step == 0:
                    from PIL import Image  # pylint: disable=import-outside-toplevel
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                index += 1
        finally:
            capture.release()
        if not frames:
            raise ValueError(f"video file contains no decodable frames: {path}")
        return self._sample_video_frames(frames)

    def _decode_video_bytes(self, payload: bytes) -> list[Any]:
        """Decode an in-memory video container via a temporary file with OpenCV."""
        import tempfile  # pylint: disable=import-outside-toplevel
        handle = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        try:
            handle.write(payload)
            handle.close()
            return self._decode_video_path(handle.name)
        finally:
            if os.path.exists(handle.name):
                os.unlink(handle.name)

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------
    @staticmethod
    def _render_role(role: str, content: str) -> str:
        """Render one ChatML-style MiniCPM turn."""
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"unsupported role in MiniCPM-o chat template: {role!r}")
        return f"<|im_start|>{role}\n{content}<|im_end|>\n"

    def _render(self, messages: list[dict[str, Any]]) -> tuple[str, list[Any], list[Any]]:
        """Render messages to processor text and ordered image/audio inputs."""
        if messages[0]["role"] != "system":
            messages = [{"role": "system", "content": [{"type": "text", "text": self.default_system}]}, *messages]
        parts: list[str] = []
        images: list[Any] = []
        audios: list[Any] = []
        for message in messages:
            role = message["role"]
            content_parts: list[str] = []
            for block in message["content"]:
                if block["type"] == "text":
                    content_parts.append(block["text"])
                elif block["type"] == "image":
                    content_parts.append("<image>")
                    images.append(self._regularize_image(
                        self._load_image(block["ref"]), self.image_max_pixels, 32 * 32,
                    ))
                elif block["type"] == "audio":
                    content_parts.append("<audio>")
                    audios.append(self._load_audio(block["ref"]))
                elif block["type"] == "video":
                    frames = self._load_video(block["ref"])
                    content_parts.append("<image>" * len(frames))
                    images.extend(
                        self._regularize_image(image, self.image_max_pixels, 32 * 32) for image in frames
                    )
                else:
                    raise ValueError(f"unsupported content block: {block['type']!r}")
            parts.append(self._render_role(role, "".join(content_parts)))
        text = "".join(parts)
        return text, images, audios

    def _build_labels(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Supervise every assistant response plus its closing turn marker."""
        token_ids = input_ids.tolist()
        header = [int(token) for token in self._assistant_header]
        header_len = len(header)
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        length = len(token_ids)
        for position in range(length - header_len + 1):
            if token_ids[position:position + header_len] != header:
                continue
            end = length
            for next_position in range(position + header_len, length):
                if token_ids[next_position] == self._im_start_id:
                    end = next_position
                    break
            labels[position + header_len:end] = input_ids[position + header_len:end]
        return labels

    def _pad_to_budget(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Pad token fields to ``max_seq_len``; longer samples keep full length."""
        length = int(sample["input_ids"].shape[0])
        if length >= self.max_seq_len:
            return sample
        pad_len = self.max_seq_len - length
        for field in _PAD_FIELDS:
            value = sample[field]
            pad_value = IGNORE_INDEX if field == "labels" else 0
            sample[field] = torch.cat([
                value, torch.full((pad_len,), pad_value, dtype=value.dtype),
            ])
        return sample

    @staticmethod
    def _contains_media(messages: list[dict[str, Any]], media_type: str) -> bool:
        """Whether any content block in the conversation has ``media_type``."""
        return any(
            block["type"] == media_type for message in messages for block in message["content"]
        )

    def _encode_processor(self, messages: list[dict[str, Any]], *, has_video: bool) -> dict[str, Any]:
        """Render the conversation and call the checkpoint processor."""
        text, images, audios = self._render(messages)
        text = text.replace("<image>", _PROCESSOR_PATTERNS["image"])
        text = text.replace("<audio>", _PROCESSOR_PATTERNS["audio"])
        call_kwargs: dict[str, Any] = {"text": text, "return_tensors": "pt"}
        if images:
            call_kwargs["images"] = images
            call_kwargs["max_slice_nums"] = 2 if has_video else self.max_slice_nums
            call_kwargs["use_image_id"] = False if has_video else getattr(
                self.image_processor, "use_image_id", True,
            )
        if audios:
            call_kwargs["audios"] = audios
            call_kwargs["sampling_rate"] = self.sampling_rate
        return self.processor(**call_kwargs)

    @staticmethod
    def _extract_pixel_values(encoded: Mapping[str, Any]) -> list[Any]:
        """Return the per-sample list of image-slice tensors."""
        pixel_values = encoded.get("pixel_values")
        if isinstance(pixel_values, list):
            if pixel_values and isinstance(pixel_values[0], list):
                return list(pixel_values[0])
            return []
        if torch.is_tensor(pixel_values):
            return list(pixel_values)
        return []

    @staticmethod
    def _extract_tgt_sizes(encoded: Mapping[str, Any]) -> torch.Tensor:
        """Return ``tgt_sizes`` as a ``[num_slices, 2]`` long tensor."""
        tgt_sizes = encoded.get("tgt_sizes")
        if isinstance(tgt_sizes, list) and tgt_sizes:
            tgt_sizes = tgt_sizes[0]
        if torch.is_tensor(tgt_sizes):
            return tgt_sizes.clone().long()
        if isinstance(tgt_sizes, list) and tgt_sizes:
            return torch.as_tensor(np.asarray(tgt_sizes), dtype=torch.long)
        return torch.empty((0, 2), dtype=torch.long)

    @staticmethod
    def _extract_bounds(encoded: Mapping[str, Any], key: str) -> torch.Tensor:
        """Return one per-sample bounds tensor as ``[num_items, 2]`` long."""
        value = encoded.get(key)
        if value is None:
            return torch.empty((0, 2), dtype=torch.long)
        if isinstance(value, list):
            value = value[0] if value else []
        return torch.as_tensor(value, dtype=torch.long).reshape(-1, 2).clone()

    @staticmethod
    def _extract_audio_lens(encoded: Mapping[str, Any]) -> torch.Tensor:
        """Return the per-sample audio mel-length vector."""
        value = encoded.get("audio_feature_lens")
        if value is None:
            return torch.empty((0,), dtype=torch.long)
        if isinstance(value, list):
            if not value:
                return torch.empty((0,), dtype=torch.long)
            if len(value) == 1 and torch.is_tensor(value[0]):
                value = value[0]
            else:
                value = torch.cat([
                    torch.as_tensor(item, dtype=torch.long).reshape(-1) for item in value
                ])
        return torch.as_tensor(value, dtype=torch.long).reshape(-1).clone()

    @staticmethod
    def _extract_audio_features(encoded: Mapping[str, Any]) -> torch.Tensor | None:
        """Return the per-sample ``[num_segments, n_mels, frames]`` features."""
        value = encoded.get("audio_features")
        if value is None:
            return None
        if isinstance(value, list):
            if not value:
                return None
            if len(value) == 1 and torch.is_tensor(value[0]):
                value = value[0]
            else:
                value = torch.stack([
                    torch.as_tensor(item, dtype=torch.float32) for item in value
                ], dim=0)
        features = torch.as_tensor(value, dtype=torch.float32).clone()
        return None if features.numel() == 0 else features

    def __call__(self, record: dict[str, Any]) -> dict[str, Any]:
        """Encode one record into the flat MiniCPM-o per-sample contract."""
        messages = self._normalise_messages(
            record["messages"], record.get("images"), record.get("audios"), record.get("videos"),
        )
        has_video = self._contains_media(messages, "video")
        if has_video and self._contains_media(messages, "image"):
            raise ValueError("MiniCPM-o does not support input images and videos at the same time.")
        encoded = self._encode_processor(messages, has_video=has_video)
        input_ids = torch.as_tensor(encoded["input_ids"][0], dtype=torch.long).clone()
        if input_ids.numel() > self.max_seq_len:
            raise ValueError(
                f"MiniCPM-o sample length {input_ids.numel()} exceeds max_seq_len={self.max_seq_len}"
            )
        labels = self._build_labels(input_ids)
        if not bool(labels[1:].ne(IGNORE_INDEX).any()):
            raise ValueError("MiniCPM-o sample has no supervised assistant tokens")
        sample: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": torch.as_tensor(encoded["attention_mask"][0], dtype=torch.long).clone(),
            "position_ids": torch.arange(input_ids.shape[0], dtype=torch.long),
            "labels": labels,
            "pixel_values": self._extract_pixel_values(encoded),
            "tgt_sizes": self._extract_tgt_sizes(encoded),
            "image_bound": self._extract_bounds(encoded, "image_bound"),
            "audio_bounds": self._extract_bounds(encoded, "audio_bounds"),
            "audio_feature_lens": self._extract_audio_lens(encoded),
        }
        audio_features = self._extract_audio_features(encoded)
        if audio_features is not None:
            sample["audio_features"] = audio_features
        return self._pad_to_budget(sample)


def build_minicpm_o_chat_transform(
        *, processor: Any = None, max_seq_len: int = 2048, default_system: str = DEFAULT_SYSTEM,
        max_slice_nums: int | None = None, sampling_rate: int = 16000,
        image_max_pixels: int = 768 * 768, video_fps: float = 2.0, video_maxlen: int = 128,
) -> MiniCPMO45ChatTransform:
    """Build the MiniCPM-o 4.5 chat transform."""
    if processor is None:
        raise ValueError("processor is required for the MiniCPM-o chat transform")
    return MiniCPMO45ChatTransform(
        processor, max_seq_len=max_seq_len, default_system=default_system,
        max_slice_nums=max_slice_nums, sampling_rate=sampling_rate,
        image_max_pixels=image_max_pixels, video_fps=video_fps, video_maxlen=video_maxlen,
    )


__all__ = ["DEFAULT_SYSTEM", "MiniCPMO45ChatTransform", "build_minicpm_o_chat_transform"]
