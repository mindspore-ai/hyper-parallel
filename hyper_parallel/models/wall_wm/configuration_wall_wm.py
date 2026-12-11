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
"""Serializable WALL-WM construction settings, independent of the old trainer."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from transformers import PretrainedConfig
import yaml

_DEFAULTS = json.loads(Path(__file__).with_name("defaults.json").read_text(encoding="utf-8"))
_DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


class WallWMConfig(PretrainedConfig):
    """Describe the authoritative graph and model-owned PEFT options.

    Args:
        model_kwargs: Original WALL-WM model section, including LoRA settings.
        data_kwargs: Forward preprocessing settings owned by the original data section.
        initialization_dtype: Host initialization dtype before framework mixed precision.
        compute_dtype: Runtime tensor dtype used by the native pipeline.
        initialization_device: CPU construction preserves the coupled native initialization.
        **kwargs: Standard config serialization metadata.
    """

    model_type = "wall_wm"

    def __init__(self, model_kwargs: dict | None = None, data_kwargs: dict | None = None,
                 initialization_dtype: str = "float32", compute_dtype: str = "bfloat16",
                 initialization_device: str = "cpu", **kwargs: Any) -> None:
        """Validate portable graph settings and retain the original model section."""
        super().__init__(**kwargs)
        if initialization_dtype not in _DTYPES or compute_dtype not in _DTYPES:
            raise ValueError("WALL-WM dtypes must be float32, bfloat16, or float16")
        if initialization_device != "cpu":
            raise ValueError("WALL-WM requires CPU construction to preserve coupled initialization and LoRA zeros")
        self.architectures = ["WallWMForActionTraining"]
        self.model_kwargs = deepcopy(model_kwargs or {})
        self.data_kwargs = deepcopy(data_kwargs or {})
        self.initialization_dtype = initialization_dtype
        self.compute_dtype = compute_dtype
        self.initialization_device = initialization_device
        if self.model_kwargs.get("use_qwen25") or self.model_kwargs.get("use_qwen35"):
            raise ValueError("This integration supports the authoritative UMT5 training path")

    def native_model_config(self) -> SimpleNamespace:
        """Resolve native defaults without importing the original trainer registry."""
        values = deepcopy(_DEFAULTS)
        values.update(self.model_kwargs)
        values["initialization_dtype"] = _DTYPES[self.initialization_dtype]
        values["initialization_device"] = self.initialization_device
        return SimpleNamespace(**values)

    @classmethod
    def from_training_config(cls, path: str, **overrides: Any) -> "WallWMConfig":
        """Read the original model/data YAML and apply explicit model overrides.

        Args:
            path: Local WALL-WM training YAML.
            **overrides: Explicit config values; model_kwargs merges with the YAML model section.

        Returns:
            The portable config containing no trainer or distributed objects.
        """
        with Path(path).open(encoding="utf-8") as handle:
            settings = yaml.safe_load(handle)
        if not isinstance(settings, dict) or not isinstance(settings.get("model"), dict):
            raise ValueError("WALL-WM training YAML must contain a model mapping")
        model = dict(settings["model"])
        model.update(overrides.pop("model_kwargs", {}) or {})
        data = dict(settings.get("data", {}))
        data.update(overrides.pop("data_kwargs", {}) or {})
        return cls(model_kwargs=model, data_kwargs=data, **overrides)
