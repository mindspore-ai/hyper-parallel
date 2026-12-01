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
"""Qwen3-Omni family chat transform: encode one multimodal conversation.

Family-local counterpart of the shared ``hyper_parallel.data.omni`` pipeline:
records flow through ``build_online_omni_mapping_dataset`` (source + lazy
transform) and the shared ``OmniCollator``/``OmniParallelBatch`` batching
path; only the Qwen3-Omni-specific encoding stays here.
"""

import io
import re
from typing import Any, Optional

import torch

from hyper_parallel.data.constants import IGNORE_INDEX

_SEQ_FIELDS = ("input_ids", "attention_mask", "labels", "mm_token_type_ids")

_MEDIA_REF_KEYS = ("audio", "video", "image", "url", "path")


def _get_exact_token_id(tokenizer: Any, token: str) -> int:
    """Resolve a special-token id strictly.

    Returns the vocab id of ``token`` without accepting the unk id as a match,
    so a missing special token fails loudly instead of silently matching every
    literal ``<unk>`` in the sequence.
    """
    token_id = tokenizer.convert_tokens_to_ids(token)
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    if token_id is not None and token_id != unk_token_id:
        return token_id
    raise ValueError(f"Cannot find token ({token}) in tokenizer vocab.")


class Qwen3OmniChatTransform:
    """Encode one multimodal conversation into one padded model sample.

    ``messages`` follows the Qwen3-VL content-list format
    (``{"type": "image", "url": ...}`` / ``{"type": "text", "text": ...}``),
    and ``<image>``/``<audio>`` string placeholders are also accepted. Every
    ``assistant`` turn's content plus its closing ``<|im_end|>``/newline is the
    training target; all other positions are masked with -100.

    Media loads through HF 4.57.1's native
    ``apply_chat_template(tokenize=True)`` route: audio via
    ``transformers.audio_utils.load_audio`` (librosa/soxr at the 16 kHz mono
    float32 scale the processor expects), video via the torchvision (PyAV)
    backend, and a video's embedded audio track via ``load_audio_from_video``
    with the
    processor's native video/audio token interleave on the shared M-RoPE time
    axis (``use_audio_in_video``). This transform only selects the loader mode
    per conversation by probing which videos carry audio tracks; no media is
    pre-decoded here. One native 4.57.1 limitation is enforced: a single call
    cannot mix embedded video tracks with standalone audio parts (or mix
    audio-bearing with trackless videos), so those conversations raise instead
    of silently dropping audio.

    Args:
        processor: Qwen3-VL/Qwen3-Omni processor (tokenizer + image/video/audio processors).
        max_seq_len: Padding budget; over-long samples run at full length.
    """

    def __init__(self, processor: Any, *, max_seq_len: int = 256, video_fps: float = 2.0) -> None:
        """Store the processor, target sequence length, and video sampling fps."""
        self.processor = processor
        self.max_seq_len = max_seq_len
        # DEFAULT_FPS = 2.0; frame_factor=2 matches the thinker's
        # temporal_patch_size so the HF video processor needs no padding.
        self.video_fps = video_fps
        self._image_token_id = self._resolve_token_id("image_token")
        self._video_token_id = self._resolve_token_id("video_token")
        self._audio_token_id = self._resolve_token_id("audio_token")
        # Anchor the label mask on the ``assistant`` special token instead of
        # the prompt prefix length. The ``user`` token closes each assistant
        # span.
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self._assistant_token_id = _get_exact_token_id(tokenizer, "assistant")
        self._user_token_id = _get_exact_token_id(tokenizer, "user")

    def _resolve_token_id(self, token_attr: str) -> Optional[int]:
        """Resolve a placeholder token id (e.g. the image pad token) from the processor.

        Qwen3-VL-style processors emit ``mm_token_type_ids`` directly; others
        (e.g. the Qwen3-Omni processor) do not, so we mark modality positions
        ourselves from ``input_ids``. Prefer an explicit ``*_token_id``
        attribute, then fall back to converting the ``*_token`` string via the
        tokenizer.
        """
        token_id = getattr(self.processor, f"{token_attr}_id", None)
        if isinstance(token_id, int):
            return token_id
        token = getattr(self.processor, token_attr, None)
        tokenizer = getattr(self.processor, "tokenizer", None)
        if token is not None and tokenizer is not None:
            resolved = tokenizer.convert_tokens_to_ids(token)
            if isinstance(resolved, int) and resolved >= 0:
                return resolved
        return None

    def _build_mm_token_type_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Mark modality placeholder positions: image=1, video=2 (audio=3, reserved).

        image=1 / video=2 follow the standard convention; audio=3 marks audio
        runs for downstream consumers. The Qwen3-Omni thinker selects
        modality embeddings from ``input_ids`` directly (HF
        ``get_placeholder_mask``), not from this field, so the audio value is
        informational until a consumer needs it.
        """
        mm = torch.zeros_like(input_ids)
        if self._image_token_id is not None:
            mm[input_ids == self._image_token_id] = 1
        if self._video_token_id is not None:
            mm[input_ids == self._video_token_id] = 2
        if self._audio_token_id is not None:
            mm[input_ids == self._audio_token_id] = 3
        return mm

    def _normalize_messages(
        self, messages: Any, images: Any = None, audios: Any = None, videos: Any = None
    ) -> Any:
        """Split ``<image>``/``<video>``/``<audio>`` string placeholders into content-list parts."""
        if images is None:
            images = []
        if audios is None:
            audios = []
        if videos is None:
            videos = []
        image_queue = list(images)
        audio_queue = list(audios)
        video_queue = list(videos)
        normalized = []
        for message in messages:
            content = message.get("content")
            if isinstance(content, str):
                parts = []
                for token in re.split(r"(<image>|<video>|<audio>)", content):
                    if token in ("<image>", "<video>", "<audio>"):
                        queue = (
                            image_queue if token == "<image>"
                            else video_queue if token == "<video>"
                            else audio_queue
                        )
                        if not queue:
                            raise ValueError(
                                f"message content contains a {token} placeholder but no matching media is available"
                            )
                        media_type = token[1:-1]
                        parts.append({"type": media_type, "url": queue.pop(0)})
                    elif token:
                        parts.append({"type": "text", "text": token})
                content = parts
            normalized.append({"role": message.get("role"), "content": content})
        return normalized

    @staticmethod
    def _first_media_ref(part: dict[str, Any]) -> Any:
        """Return the first present media reference field of one content part."""
        for key in _MEDIA_REF_KEYS:
            if key in part:
                return part[key]
        return None

    @staticmethod
    def _video_has_audio_track(video_ref: Any) -> bool:
        """Probe whether one video input carries an embedded audio track.

        Only container inputs (path/bytes) can carry a track; pre-decoded
        frame stacks are visual-only by construction. A probe failure fails
        loudly — the HF loader would hit the same broken container later.
        """
        if not isinstance(video_ref, (str, bytes)):
            return False
        import av  # pylint: disable=C0415

        container_input = io.BytesIO(video_ref) if isinstance(video_ref, bytes) else video_ref
        try:
            container = av.open(container_input)
        except Exception as error:
            raise ValueError(f"cannot open video input to probe its audio track: {error}") from error
        try:
            return len(container.streams.audio) > 0
        finally:
            container.close()

    def _media_loader_mode(self, messages: Any) -> tuple[bool, bool]:
        """Select the HF-native media loader mode for one conversation.

        Returns ``(has_video, use_audio_in_video)``. Conversations whose videos
        all carry embedded audio tracks (and contain no standalone audio
        parts) run the AV-interleave mode: ``load_audio_from_video=True``
        loads every track in content order and the processor interleaves video
        and audio tokens on the shared M-RoPE time axis. Everything else runs
        visual-only videos with standalone audio loaded separately. HF 4.57.1
        cannot express a mixed conversation in one native call, so
        audio-bearing videos alongside standalone audio parts (or alongside
        trackless videos) raise instead of silently dropping audio.
        """
        video_refs = []
        has_standalone_audio = False
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if part.get("type") == "video":
                    video_refs.append(self._first_media_ref(part))
                elif part.get("type") == "audio":
                    has_standalone_audio = True

        if not video_refs:
            return False, False
        has_track = [self._video_has_audio_track(ref) for ref in video_refs]
        if not any(has_track):
            return True, False
        if not all(has_track):
            raise ValueError(
                "conversation mixes audio-bearing videos with trackless videos; "
                "HF 4.57.1 cannot express this in one apply_chat_template call"
            )
        if has_standalone_audio:
            raise ValueError(
                "conversation mixes standalone audio parts with audio-bearing "
                "videos; HF 4.57.1 cannot express this in one "
                "apply_chat_template call"
            )
        return True, True

    def _encode(self, messages: Any, *, add_generation_prompt: bool) -> dict[str, Any]:
        """Encode one conversation through the native tokenizing template call.

        One ``apply_chat_template(tokenize=True, return_dict=True)`` call
        renders the text and loads/encodes all media: audio via ``load_audio``
        (librosa/soxr), video via the torchvision (PyAV) backend, embedded
        tracks via ``load_audio_from_video`` with the processor's native AV
        interleave.
        """
        has_video, use_av = self._media_loader_mode(messages)
        chat_template = getattr(self.processor, "chat_template", None)
        if not chat_template:
            tokenizer = getattr(self.processor, "tokenizer", None)
            chat_template = getattr(tokenizer, "chat_template", None)
        kwargs: dict[str, Any] = {
            "sampling_rate": 16000,
            "load_audio_from_video": use_av,
            "use_audio_in_video": use_av,
        }
        if has_video:
            kwargs["fps"] = self.video_fps
        self._last_use_av = use_av
        return self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
            chat_template=chat_template,
            **kwargs,
        )

    def _truncate_and_pad(self, sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Pad sequence fields up to ``max_seq_len`` without truncating long samples.

        Never truncate a sample — ``max_seq_len`` only sizes the padding
        budget, and over-long samples run at full length. Padding is kept
        so the collator still receives fixed-length tensors for in-budget
        samples.
        """
        max_len = self.max_seq_len
        for field in _SEQ_FIELDS:
            value = sample[field]
            if value.shape[0] < max_len:
                pad_value = IGNORE_INDEX if field == "labels" else 0
                sample[field] = torch.cat([
                    value,
                    torch.full((max_len - value.shape[0],), pad_value, dtype=value.dtype),
                ])
        return sample

    def _build_labels(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Mask everything except assistant turns.

        For every ``assistant`` special-token position ``assis_i`` the span
        ``[assis_i + 2, next_user_start - 1)`` — assistant content plus the
        closing ``<|im_end|>`` and newline — is unmasked; everything else
        (system / user turns, modality tokens, special tokens) stays
        IGNORE_INDEX.
        """
        labels = torch.full_like(input_ids, fill_value=IGNORE_INDEX)
        user_start_index = torch.where(input_ids == self._user_token_id)[0].tolist()
        assistant_start_index = torch.where(input_ids == self._assistant_token_id)[0].tolist()
        user_start_index.append(len(input_ids) + 1)
        user_i = 0
        for assis_i in assistant_start_index:
            while user_start_index[user_i] < assis_i:
                user_i += 1
            labels[assis_i + 2 : user_start_index[user_i] - 1] = input_ids[
                assis_i + 2 : user_start_index[user_i] - 1
            ]
        return labels

    def __call__(self, record: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Encode one record into a padded model sample."""
        messages = self._normalize_messages(
            record["messages"],
            record.get("images"),
            record.get("audios"),
            record.get("videos"),
        )
        full = self._encode(messages, add_generation_prompt=False)

        input_ids = torch.tensor(full["input_ids"][0], dtype=torch.long)
        labels = self._build_labels(input_ids)

        if "mm_token_type_ids" in full:
            mm_token_type_ids = torch.tensor(full["mm_token_type_ids"][0], dtype=torch.long)
        else:
            # Processors that do not emit mm_token_type_ids (e.g. Qwen3-Omni):
            # derive it from the modality placeholder positions.
            mm_token_type_ids = self._build_mm_token_type_ids(input_ids)

        sample = {
            "input_ids": input_ids,
            "attention_mask": torch.tensor(full["attention_mask"][0], dtype=torch.long),
            "mm_token_type_ids": mm_token_type_ids,
            "labels": labels,
            "pixel_values": full.get("pixel_values"),
            "image_grid_thw": full.get("image_grid_thw"),
            # Video: pass through the HF video processor's packed patches +
            # grid (+ per-grid seconds for position-id computation).
            "pixel_values_videos": full.get("pixel_values_videos"),
            "video_grid_thw": full.get("video_grid_thw"),
        }
        second_per_grid = full.get("video_second_per_grid")
        if second_per_grid is not None:
            # The processor emits a per-video float list; the thinker's
            # ``get_rope_index`` consumes it as a tensor (HF forward kwarg).
            sample["video_second_per_grid"] = (
                second_per_grid
                if torch.is_tensor(second_per_grid)
                else torch.tensor(second_per_grid, dtype=torch.float)
            )

        # AV interleave: tell the thinker's M-RoPE which interleave mode the
        # processor used (native 4.57.1 forward kwarg; the processor itself
        # does not echo the flag back). Only meaningful when this sample
        # actually interleaved audio into video.
        if getattr(self, "_last_use_av", False):
            sample["use_audio_in_video"] = True

        # Audio: pop the padded mel bank, compute per-audio lengths, and pack
        # valid frames flat. The thinker consumes
        # (T_total, n_mels) ``input_features`` + ``audio_feature_lengths``
        # (HF ``get_audio_features`` splits by lengths after the conv tower).
        feature_attention_mask = full.get("feature_attention_mask")
        if feature_attention_mask is not None:
            input_features = full["input_features"]
            audio_feature_lengths = torch.sum(feature_attention_mask, dim=1)
            valid_mask = audio_feature_lengths != 0
            packed = input_features[valid_mask].permute(0, 2, 1)[
                feature_attention_mask[valid_mask].bool()
            ]
            sample["input_features"] = packed
            sample["audio_feature_lengths"] = audio_feature_lengths
        elif full.get("input_features") is not None:
            # Single-audio unpadded path: (1, n_mels, T) → (T, n_mels).
            sample["input_features"] = full["input_features"][0].permute(1, 0)
            sample["audio_feature_lengths"] = torch.tensor([full["input_features"].shape[-1]])

        return self._truncate_and_pad(sample)


def build_qwen3_omni_chat_transform(
        *,
        processor: Any = None,
        max_seq_len: int = 256,
        **transform_options: Any,
) -> Qwen3OmniChatTransform:
    """Build the VLM sample transform.

    Args:
        processor: Qwen3-VL processor used to render and encode conversations.
        max_seq_len: Padding budget; over-long samples run at full length.
        **transform_options: Reserved model-specific transform options;
            ``video_fps`` (default 2.0) sets the video temporal sampling
            rate.

    Returns:
        The configured :class:`Qwen3OmniChatTransform`.

    Raises:
        ValueError: If ``processor`` is not provided.
    """
    if processor is None:
        raise ValueError("processor is required for the VLM data transform")
    video_fps = float(transform_options.pop("video_fps", 2.0))
    if transform_options:
        raise ValueError(f"unknown transform options: {sorted(transform_options)}")
    return Qwen3OmniChatTransform(processor, max_seq_len=max_seq_len, video_fps=video_fps)


__all__ = ["Qwen3OmniChatTransform", "build_qwen3_omni_chat_transform"]
