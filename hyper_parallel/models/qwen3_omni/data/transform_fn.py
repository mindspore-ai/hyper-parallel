# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Qwen3-Omni sample transform: OmniDataTransform over the family chat transform.

The family's recipes pair this transform with
``hyper_parallel.data.omni.build_dataset.build_online_omni_mapping_dataset``.
The shared online-mapping source attaches ``ONLINE_SOURCE_PATH_KEY`` to every
record, so this module anchors all relative media paths (content-list blocks
and the top-level per-modality keys) against the source directory — the
kimi_k26 ``_prepare_record`` pattern — and defers encoding to the family
:class:`~hyper_parallel.models.qwen3_omni.data.chat_transform.Qwen3OmniChatTransform`.
"""

from __future__ import annotations

import os
from typing import Any

from hyper_parallel.data.constants import ONLINE_SOURCE_PATH_KEY
from hyper_parallel.data.omni.omni_transform import OmniDataTransform
from hyper_parallel.models.qwen3_omni.data.chat_transform import build_qwen3_omni_chat_transform


class Qwen3OmniTransform(OmniDataTransform):
    """Wrap the family chat transform as an OmniDataTransform (eager encode)."""

    def __init__(
            self, *, max_seq_len: int, processor: Any, training_mode: str = "sft",
            **transform_options: Any,
    ) -> None:
        """Store the omni contract fields and build the family chat encoder.

        Args:
            max_seq_len: Padding budget; over-long samples run at full length.
            processor: Qwen3-Omni processor used to render and encode
                conversations.
            training_mode: Omni training mode; only ``"sft"`` is supported —
                the family chat transform has no pretrain rendering path.
            **transform_options: Passed through to the family chat transform
                (e.g. ``video_fps``).
        """
        OmniDataTransform.__init__(
            self, max_seq_len=max_seq_len, processor=processor, training_mode=training_mode,
        )
        if training_mode != "sft":
            raise ValueError(f"Qwen3OmniTransform supports sft only, got {training_mode!r}")
        self.chat_transform = build_qwen3_omni_chat_transform(
            processor=processor, max_seq_len=max_seq_len, **transform_options,
        )

    def _prepare_record(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Bind placeholders, resolve media against the source directory, and copy.

        ``prepare_messages`` deep-copies the messages, binds the external
        ``images`` list to ``<image>`` placeholders, and resolves content-list
        media blocks against the record's source directory. The top-level
        ``audios``/``videos`` keys are re-anchored here because the shared
        binding only covers images.
        """
        record = dict(sample)
        messages = self.prepare_messages(sample)
        source_path = sample.get(ONLINE_SOURCE_PATH_KEY)
        if source_path is not None:
            source_directory = os.path.dirname(os.path.abspath(source_path))
            for key in ("images", "audios", "videos"):
                paths = record.get(key)
                if isinstance(paths, list):
                    record[key] = [self._resolve_media_path(path, source_directory) for path in paths]
        record["messages"] = messages
        return record

    @staticmethod
    def _resolve_media_path(media_path: Any, source_directory: str) -> Any:
        """Resolve one relative media path against the source directory."""
        if isinstance(media_path, str) and not media_path.startswith(("http://", "https://", "/", "data:")):
            return os.path.join(source_directory, media_path)
        return media_path

    def encode_sample(self, sample: dict[str, Any]) -> dict[str, Any] | None:
        """Encode one record through the family chat transform.

        The prepared messages go into a shallow copy of the record, never back
        into the caller's dict: the online-mapping source hands out stored
        records, and writing the expanded content-list into the shared record
        would re-encode already-expanded media blocks on the next epoch.
        """
        record = self._prepare_record(sample)
        return self.chat_transform(record)


def build_qwen3_omni_transform(
        *,
        processor: Any = None,
        max_seq_len: int = 256,
        training_mode: str = "sft",
        **transform_options: Any,
) -> Qwen3OmniTransform:
    """Build the Qwen3-Omni sample transform.

    Args:
        processor: Qwen3-Omni processor used to render and encode
            conversations.
        max_seq_len: Padding budget; over-long samples run at full length.
        training_mode: Omni training mode; only ``"sft"`` is supported.
        **transform_options: Passed through to the family chat transform
            (e.g. ``video_fps``).

    Returns:
        The configured :class:`Qwen3OmniTransform`.

    Raises:
        ValueError: If ``processor`` is not provided.
    """
    if processor is None:
        raise ValueError("processor is required for the Qwen3-Omni data transform")
    return Qwen3OmniTransform(
        max_seq_len=max_seq_len, processor=processor, training_mode=training_mode,
        **transform_options,
    )


__all__ = ["Qwen3OmniTransform", "build_qwen3_omni_transform"]
