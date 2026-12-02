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
from dataclasses import asdict, dataclass, fields
from collections.abc import Mapping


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


LoraOptions = LoraConfig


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
    for key, expected in (("peft_type", "LORA"), ("bias", "none"), ("init_lora_weights", True)):
        if values.pop(key, expected) != expected:
            raise ValueError(f"Only {key}={expected!r} is supported")
    allowed = {field.name for field in fields(LoraOptions)}
    if set(values) - allowed:
        raise ValueError(f"Unsupported LoRA settings: {sorted(set(values) - allowed)}")
    values["target_modules"] = _normalize_targets(values.get("target_modules"))
    result = LoraOptions(**values)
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
    if result.adapter_path is not None and not isinstance(result.adapter_path, str):
        raise ValueError("adapter_path must be a directory string or None")
    return result


def _normalize_targets(targets: object) -> str | tuple[str, ...]:
    """Normalize PEFT regex versus suffix-list matching."""
    if isinstance(targets, str) and targets:
        re.compile(targets)
        return targets
    if isinstance(targets, (list, tuple)) and targets and all(isinstance(x, str) and x for x in targets):
        return tuple(targets)
    raise ValueError("target_modules must be a regex or a nonempty list of module names")
