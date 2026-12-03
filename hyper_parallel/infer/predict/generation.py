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
"""Private translation from Hugging Face parameters to the existing infer engine."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import torch
from transformers import GenerationConfig, PretrainedConfig

from hyper_parallel.infer import GenerationConfig as EngineGenerationConfig


_SUPPORTED_FIELDS = (
    "max_new_tokens", "temperature", "top_k", "top_p", "do_sample", "eos_token_id", "pad_token_id",
    "repetition_penalty", "use_cache",
)
_METADATA_FIELDS = {"bos_token_id", "decoder_start_token_id", "transformers_version"}
_NEUTRAL_VALUES = {
    "num_beams": 1, "num_return_sequences": 1, "num_beam_groups": 1,
    "min_length": 0, "min_new_tokens": 0, "early_stopping": False,
    "length_penalty": 1.0, "encoder_repetition_penalty": 1.0,
    "no_repeat_ngram_size": 0, "encoder_no_repeat_ngram_size": 0,
    "diversity_penalty": 0.0, "typical_p": 1.0, "min_p": 0.0,
    "epsilon_cutoff": 0.0, "eta_cutoff": 0.0, "guidance_scale": 1.0,
    "renormalize_logits": False, "remove_invalid_values": False, "token_healing": False,
    "output_attentions": False, "output_hidden_states": False, "output_scores": False, "output_logits": False,
    "return_dict_in_generate": False, "low_memory": False, "is_assistant": False, "use_mtp": False,
}


def _copy_generation_config(model: Any, config: GenerationConfig | None) -> GenerationConfig:
    """Snapshot an explicit HF config or the model's in-memory defaults."""
    if config is not None:
        if not isinstance(config, GenerationConfig):
            raise ValueError("generation_config must be a transformers.GenerationConfig")
        return deepcopy(config)
    config = getattr(model, "generation_config", None)
    if isinstance(config, GenerationConfig):
        return deepcopy(config)
    model_config = getattr(model, "config", None)
    if isinstance(model_config, PretrainedConfig):
        return GenerationConfig.from_model_config(model_config)
    return GenerationConfig()


def _validate_features(config: GenerationConfig, defaults: dict[str, Any]) -> None:
    """Reject enabled engine features that the text prediction API cannot honor."""
    for name, value in config.to_dict().items():
        if name.startswith("_") or name in _METADATA_FIELDS or name in _SUPPORTED_FIELDS or name == "max_length":
            continue
        if name not in defaults:
            raise ValueError(f"Unknown generation parameter: {name}")
        if value is None or value == _NEUTRAL_VALUES.get(name, defaults[name]):
            continue
        raise ValueError(f"Predictor does not support generation parameter {name}={value!r}")


def _validate_numeric_values(values: dict[str, Any], max_length: int | None) -> None:
    """Validate generation lengths and numeric sampling controls."""
    for name in ("max_new_tokens", "top_k"):
        value = values[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if max_length is not None and (
            not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0):
        raise ValueError("max_length must be a positive integer")
    for name in ("temperature", "top_p", "repetition_penalty"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if values["top_p"] > 1:
        raise ValueError("top_p must be in (0, 1]")


def _validate_special_tokens(values: dict[str, Any]) -> None:
    """Validate optional EOS and padding token identifiers."""
    for name in ("eos_token_id", "pad_token_id"):
        value = values[name]
        if value is None:
            continue
        tokens = value if name == "eos_token_id" and isinstance(value, list) else [value]
        if not tokens or any(not isinstance(token, int) or isinstance(token, bool) or token < 0 for token in tokens):
            raise ValueError(f"{name} must contain non-negative token ids")


def _validate_values(values: dict[str, Any], max_length: int | None) -> None:
    """Apply strict scalar and special-token checks at the prediction boundary."""
    _validate_numeric_values(values, max_length)
    for name in ("do_sample", "use_cache"):
        if not isinstance(values[name], bool):
            raise ValueError(f"{name} must be a bool")
    _validate_special_tokens(values)


def _build_engine_config(
        config: GenerationConfig, tokenizer: Any, rng: torch.Generator | None, overrides: dict[str, Any],
) -> tuple[EngineGenerationConfig, int | None]:
    """Copy and validate per-call overrides; return an engine config and optional total-length limit."""
    defaults = GenerationConfig().to_dict()
    unknown = set(overrides) - (set(defaults) - _METADATA_FIELDS)
    if unknown or any(name.startswith("_") for name in overrides):
        raise ValueError(f"Unknown generation parameters: {sorted(unknown or overrides)}")
    config = deepcopy(config)
    for name, value in overrides.items():
        setattr(config, name, deepcopy(value))
    _validate_features(config, defaults)
    engine_defaults = EngineGenerationConfig()
    values = {}
    for name in _SUPPORTED_FIELDS:
        value = getattr(config, name, None)
        values[name] = getattr(engine_defaults, name) if value is None else value
    for name in ("eos_token_id", "pad_token_id"):
        value = getattr(config, name, None)
        if value is None and not (name == "eos_token_id" and name in overrides):
            value = getattr(tokenizer, name, None)
        values[name] = value
    if values["pad_token_id"] is None:
        eos = values["eos_token_id"]
        values["pad_token_id"] = eos[0] if isinstance(eos, list) and eos else eos
    if values["pad_token_id"] is None:
        raise ValueError("pad_token_id is unresolved; configure it or provide tokenizer/model metadata")
    max_length = config.max_length if config.max_new_tokens is None else None
    _validate_values(values, max_length)
    return EngineGenerationConfig(**values, rng=rng), max_length
