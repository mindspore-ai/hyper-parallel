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
"""MiniCPM-o 4.5 sample transform over the family chat transform.

The family's recipe pairs this transform with
``hyper_parallel.data.omni.build_dataset.build_online_omni_mapping_dataset``.
Relative media paths are anchored to the online source file before the chat
transform decodes them, mirroring the Qwen3-Omni and Kimi-K2.6 transforms.
"""

from __future__ import annotations

import copy
import os
from typing import Any

from hyper_parallel.data.constants import ONLINE_SOURCE_PATH_KEY
from hyper_parallel.data.omni.omni_transform import OmniDataTransform
from hyper_parallel.models.minicpm_o_4_5.data.chat_transform import (
    DEFAULT_SYSTEM,
    build_minicpm_o_chat_transform,
)

_MEDIA_BLOCK_FIELDS = ("image", "audio", "video", "url", "path")


class MiniCPMO45Transform(OmniDataTransform):
    """Wrap the MiniCPM-o chat transform as an eager ``OmniDataTransform``."""

    def __init__(
            self, *, max_seq_len: int, processor: Any, training_mode: str = "sft",
            **transform_options: Any,
    ) -> None:
        """Store the Omni contract fields and build the family chat encoder."""
        OmniDataTransform.__init__(
            self, max_seq_len=max_seq_len, processor=processor, training_mode=training_mode,
        )
        if training_mode != "sft":
            raise ValueError(f"MiniCPMO45Transform supports sft only, got {training_mode!r}")
        self.chat_transform = build_minicpm_o_chat_transform(
            processor=processor, max_seq_len=max_seq_len, **transform_options,
        )

    @staticmethod
    def _resolve_media_path(media_path: Any, source_directory: str) -> Any:
        """Resolve one relative path-like media reference against the source directory."""
        if (
                isinstance(media_path, str)
                and media_path
                and not media_path.startswith(("http://", "https://", "data:", "file://", "/"))
                and not os.path.isabs(media_path)
        ):
            return os.path.join(source_directory, media_path)
        return media_path

    @classmethod
    def _resolve_block(cls, block: Any, source_directory: str) -> None:
        """Resolve relative path fields of one content block in place."""
        if not isinstance(block, dict):
            return
        for field in _MEDIA_BLOCK_FIELDS:
            value = block.get(field)
            if isinstance(value, str):
                block[field] = cls._resolve_media_path(value, source_directory)
        image_url = block.get("image_url")
        if isinstance(image_url, str):
            block["image_url"] = cls._resolve_media_path(image_url, source_directory)
        elif isinstance(image_url, dict) and isinstance(image_url.get("url"), str):
            image_url["url"] = cls._resolve_media_path(image_url["url"], source_directory)

    def _prepare_record(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Deep-copy messages, resolve relative media, and anchor top-level media lists."""
        record = dict(sample)
        messages = copy.deepcopy(sample.get("messages"))
        if not isinstance(messages, list):
            raise ValueError("MiniCPM-o sample messages must be a list")
        record["messages"] = messages
        source_path = sample.get(ONLINE_SOURCE_PATH_KEY)
        if source_path is None:
            return record
        source_directory = os.path.dirname(os.path.abspath(source_path))
        for key in ("images", "audios", "videos"):
            values = record.get(key)
            if isinstance(values, list):
                record[key] = [self._resolve_media_path(value, source_directory) for value in values]
        for message in messages:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, list):
                for block in content:
                    self._resolve_block(block, source_directory)
        return record

    def encode_sample(self, sample: dict[str, Any]) -> dict[str, Any] | None:
        """Encode one record through the family chat transform."""
        record = self._prepare_record(sample)
        return self.chat_transform(record)


def build_minicpm_o_transform(
        *, processor: Any = None, max_seq_len: int = 2048, training_mode: str = "sft",
        **transform_options: Any,
) -> MiniCPMO45Transform:
    """Build the MiniCPM-o 4.5 sample transform.

    Args:
        processor: MiniCPM-o processor built from the local checkpoint assets.
        max_seq_len: Padding budget for token fields.
        training_mode: Only ``"sft"`` is supported.
        **transform_options: Passed to the family chat transform.

    Returns:
        The configured :class:`MiniCPMO45Transform`.

    Raises:
        ValueError: If ``processor`` is not provided.
    """
    if processor is None:
        raise ValueError("processor is required for the MiniCPM-o data transform")
    return MiniCPMO45Transform(
        max_seq_len=max_seq_len, processor=processor, training_mode=training_mode, **transform_options,
    )


__all__ = ["DEFAULT_SYSTEM", "MiniCPMO45Transform", "build_minicpm_o_transform"]
