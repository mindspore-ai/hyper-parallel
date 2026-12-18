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
"""Configuration for the 12B PlaceHolder multimodal shell with pluggable SigLIP2 vision."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from hyper_parallel.components.modules.vision.config import Siglip2VisionConfig


class PlaceHolderVLConfig:
    """HF-compatible composite config pairing the 12B text backbone with pluggable vision.

    Works standalone without requiring ``transformers`` at import time while exposing
    ``architectures``, ``model_type``, ``text_config``, ``vision_config``, ``to_dict()``,
    and JSON serialization helpers.
    """

    model_type: str = "place_holder"

    def __init__(
        self,
        *,
        text_config: Mapping[str, Any] | Any,
        vision_config: Mapping[str, Any] | Siglip2VisionConfig | None = None,
        image_token_id: int = 131071,
        boi_token_id: int | None = None,
        eoi_token_id: int | None = None,
        tie_word_embeddings: bool | None = None,
        architectures: list[str] | None = None,
        torch_dtype: str = "bfloat16",
        **extra: Any,
    ) -> None:
        """Initialize the composite 12B VLM configuration.

        Args:
            text_config: Mapping or config object matching ``12B/model.json``.
            vision_config: Optional mapping or :class:`Siglip2VisionConfig`. Passing
                ``None`` constructs a pure-text shell.
            image_token_id: Placeholder token ID replaced by projected visual embeddings.
            boi_token_id: Optional beginning-of-image special token ID in the text vocabulary.
            eoi_token_id: Optional end-of-image special token ID in the text vocabulary.
            tie_word_embeddings: Override text weight tying flag (default inherited from ``text_config``).
            architectures: Architecture name list (default ``["PlaceHolderForConditionalGeneration"]``).
            torch_dtype: Target dtype string recorded for checkpoint metadata.
            **extra: Additional forward-compatible config attributes.
        """
        if isinstance(text_config, Mapping):
            text_dict = dict(text_config)
            self.text_config = SimpleNamespace(**text_dict)
        elif hasattr(text_config, "to_dict") and callable(text_config.to_dict):
            text_dict = dict(text_config.to_dict())
            self.text_config = text_config
        else:
            text_dict = dict(vars(text_config))
            self.text_config = text_config

        hidden_size = getattr(self.text_config, "hidden_size", None)
        vocab_size = getattr(self.text_config, "vocab_size", None)
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError(f"text_config.hidden_size must be a positive integer, got {hidden_size!r}")
        if not isinstance(vocab_size, int) or vocab_size <= 0:
            raise ValueError(f"text_config.vocab_size must be a positive integer, got {vocab_size!r}")
        if (isinstance(image_token_id, bool)
                or not isinstance(image_token_id, int)
                or not 0 <= image_token_id < vocab_size):
            raise ValueError(f"image_token_id ({image_token_id!r}) must be in [0, {vocab_size})")

        self.vision_config: Siglip2VisionConfig | None = (
            Siglip2VisionConfig.from_any(vision_config, llm_hidden_size=hidden_size)
            if vision_config is not None
            else None
        )
        self.image_token_id = image_token_id
        self.boi_token_id = boi_token_id
        self.eoi_token_id = eoi_token_id
        self.tie_word_embeddings = (
            bool(text_dict.get("tie_word_embeddings", False))
            if tie_word_embeddings is None
            else bool(tie_word_embeddings)
        )
        self.architectures = (
            list(architectures)
            if architectures is not None
            else ["PlaceHolderForConditionalGeneration"]
        )
        self.torch_dtype = torch_dtype
        self._text_dict = text_dict
        for key, value in extra.items():
            setattr(self, key, value)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlaceHolderVLConfig":
        """Reconstruct a :class:`PlaceHolderVLConfig` from a serialized dictionary."""
        raw = dict(data)
        text_config = raw.pop("text_config", None)
        if text_config is None:
            # Support loading a flat 12B text model.json directly with optional vision_config.
            vision_config = raw.pop("vision_config", None)
            image_token_id = raw.pop("image_token_id", int(raw.get("vocab_size", 131072)) - 1)
            boi_token_id = raw.pop("boi_token_id", None)
            eoi_token_id = raw.pop("eoi_token_id", None)
            return cls(
                text_config=raw,
                vision_config=vision_config,
                image_token_id=image_token_id,
                boi_token_id=boi_token_id,
                eoi_token_id=eoi_token_id,
            )
        raw.pop("model_type", None)
        return cls(text_config=text_config, **raw)

    @classmethod
    def from_json_file(cls, path: str | Path) -> "PlaceHolderVLConfig":
        """Load configuration from a JSON file path."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-compatible dictionary."""
        text_dict = (
            dict(self.text_config.to_dict())
            if hasattr(self.text_config, "to_dict") and callable(self.text_config.to_dict)
            else dict(vars(self.text_config))
        )
        return {
            "architectures": list(self.architectures),
            "model_type": self.model_type,
            "text_config": text_dict,
            "vision_config": self.vision_config.to_dict() if self.vision_config is not None else None,
            "image_token_id": self.image_token_id,
            "boi_token_id": self.boi_token_id,
            "eoi_token_id": self.eoi_token_id,
            "tie_word_embeddings": self.tie_word_embeddings,
            "torch_dtype": self.torch_dtype,
        }


__all__ = ["PlaceHolderVLConfig"]
