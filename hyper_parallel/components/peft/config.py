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
"""Validated, serializable options for ordinary Linear LoRA."""

from __future__ import annotations

import math
import re
import json
import logging
from dataclasses import asdict, dataclass, fields
from collections.abc import Mapping
from pathlib import Path


ADAPTER_CONFIG_NAME = "adapter_config.json"
_LOGGER = logging.getLogger(__name__)

# These fields describe provenance or loading policy, not adapter computation.
_CONFIG_METADATA = {"base_model_name_or_path", "task_type", "inference_mode", "revision",
                    "auto_mapping", "peft_version"}
_STANDARD_DEFAULTS = {
    "peft_type": "LORA", "bias": "none", "init_lora_weights": True,
    "fan_in_fan_out": False, "use_rslora": False, "use_dora": False,
    "lora_bias": False, "use_qalora": False, "qalora_group_size": 16,
    "rank_pattern": {}, "alpha_pattern": {}, "exclude_modules": None,
    "modules_to_save": None, "target_parameters": None, "layers_to_transform": None,
    "layers_pattern": None, "layer_replication": None, "trainable_token_indices": None,
    "loftq_config": {}, "eva_config": None, "corda_config": None,
    "alora_invocation_tokens": None, "arrow_config": None,
    "megatron_config": None, "megatron_core": "megatron.core", "ensure_weight_tying": False,
}


@dataclass(frozen=True)
class LoraConfig:
    """Options consumed by the construction-time LoRA component."""

    target_modules: str | tuple[str, ...] | list[str]
    r: int = 8
    lora_alpha: float = 8.0
    lora_dropout: float = 0.0
    adapter_name: str = "default"
    seed: int = 0
    adapter_path: str | None = None

    def matches_target(self, name: str) -> bool:
        """Match a module name using the configured regex or exact/suffix list."""
        if isinstance(self.target_modules, str):
            return re.fullmatch(self.target_modules, name) is not None
        return any(name == target or name.endswith("." + target) for target in self.target_modules)

    def to_dict(self) -> dict:
        """Return standard adapter configuration without runtime-only settings."""
        targets = self.target_modules if isinstance(self.target_modules, str) else list(self.target_modules)
        return {"peft_type": "LORA", "r": self.r, "lora_alpha": self.lora_alpha,
                "lora_dropout": self.lora_dropout, "target_modules": targets,
                "bias": "none", "init_lora_weights": True, "inference_mode": True}

    def save_pretrained(self, save_directory: str, base_model_name_or_path: str | None = None) -> None:
        """Write adapter_config.json; weights are saved by the adapter exporter.

        Args:
            save_directory: Destination directory for the standard configuration.
            base_model_name_or_path: Optional informational base source for export.
        """
        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=True)
        values = self.to_dict()
        if base_model_name_or_path is not None:
            values["base_model_name_or_path"] = base_model_name_or_path
        temporary = path / (ADAPTER_CONFIG_NAME + ".tmp")
        temporary.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path / ADAPTER_CONFIG_NAME)

    @classmethod
    def from_pretrained(cls, adapter_path: str) -> LoraConfig:
        """Read standard configuration without loading adapter weights.

        Args:
            adapter_path: Directory containing adapter_config.json.

        Returns:
            Validated ordinary Linear LoRA options.
        """
        values = json.loads((Path(adapter_path) / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
        if isinstance(values, Mapping) and values.get("adapter_path") is not None:
            raise ValueError("adapter_path is a runtime option, not a standard adapter configuration field")
        return cls.from_dict(values)

    @classmethod
    def from_dict(cls, values: Mapping) -> LoraConfig:
        """Parse a standard configuration and reject unsupported non-default features.

        Args:
            values: Standard adapter configuration mapping.

        Returns:
            Validated ordinary Linear LoRA options.
        """
        if not isinstance(values, Mapping):
            raise ValueError("adapter configuration must be a mapping")
        known = {field.name for field in fields(cls)} | _CONFIG_METADATA | _STANDARD_DEFAULTS.keys()
        unknown = set(values) - known
        if unknown:
            _LOGGER.warning("Ignoring unrecognized adapter configuration metadata: %s", sorted(unknown))
        return normalize_lora_config({key: value for key, value in values.items() if key in known})


def normalize_lora_config(raw: Mapping | LoraConfig) -> LoraConfig:
    """Validate a mapping or native Hyper LoRA configuration.

    Args:
        raw: YAML-compatible ordinary LoRA settings.

    Returns:
        Immutable construction options.

    Raises:
        ValueError: Unknown settings or unsupported LoRA variants were requested.
    """
    if isinstance(raw, LoraConfig):
        raw = asdict(raw)
    if not isinstance(raw, Mapping):
        raise ValueError("peft must be a configuration mapping")
    values = dict(raw)
    adapter_path = values.get("adapter_path")
    if adapter_path is not None:
        if not isinstance(adapter_path, str):
            raise ValueError("adapter_path must be a directory string or None")
        saved = asdict(LoraConfig.from_pretrained(adapter_path))
        saved.update(values)
        values = saved
    for key in _CONFIG_METADATA:
        values.pop(key, None)
    for key, expected in _STANDARD_DEFAULTS.items():
        if values.pop(key, expected) != expected:
            raise ValueError(f"Only {key}={expected!r} is supported")
    allowed = {field.name for field in fields(LoraConfig)}
    if set(values) - allowed:
        raise ValueError(f"Unsupported LoRA settings: {sorted(set(values) - allowed)}")
    values["target_modules"] = _normalize_targets(values.get("target_modules"))
    result = LoraConfig(**values)
    _validate_lora_scalars(result)
    return result


def _validate_lora_scalars(result: LoraConfig) -> None:
    """Check scalar construction options separately from wire-format parsing."""
    if isinstance(result.r, bool) or not isinstance(result.r, int) or result.r <= 0:
        raise ValueError("LoRA r must be a positive integer")
    if not math.isfinite(result.lora_alpha) or result.lora_alpha <= 0:
        raise ValueError("lora_alpha must be finite and positive")
    if not math.isfinite(result.lora_dropout) or not 0 <= result.lora_dropout < 1:
        raise ValueError("lora_dropout must be in [0, 1)")
    if not re.fullmatch(r"[A-Za-z0-9_]+", result.adapter_name):
        raise ValueError("adapter_name must contain only letters, digits and underscores")
    if isinstance(result.seed, bool) or not isinstance(result.seed, int) or result.seed < 0:
        raise ValueError("seed must be a nonnegative integer")


def _normalize_targets(targets: object) -> str | tuple[str, ...]:
    """Normalize PEFT regex versus suffix-list matching."""
    if isinstance(targets, str) and targets:
        re.compile(targets)
        return targets
    if isinstance(targets, (list, tuple)) and targets and all(isinstance(x, str) and x for x in targets):
        return tuple(targets)
    raise ValueError("target_modules must be a regex or a nonempty list of module names")
