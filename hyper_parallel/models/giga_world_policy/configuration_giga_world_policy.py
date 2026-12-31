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
"""Serializable GigaWorld-Policy construction settings."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from transformers import PretrainedConfig


class GigaWorldPolicyConfig(PretrainedConfig):
    """Describe the GWP MoT transformer, frozen VAE, and flow-matching schedule."""

    model_type = "giga_world_policy"

    def __init__(
        self,
        transformer: dict | None = None,
        transformer_pretrained: str | None = None,
        vae_pretrained: str | None = None,
        strict_load: bool = False,
        skip_action_expert: bool = False,
        visual_flow_shift: float = 2.0,
        action_flow_shift: float = 5.0,
        expand_timesteps: bool = True,
        action_repeats: int = 1,
        state_repeats: int = 1,
        enable_gradient_checkpointing: bool = False,
        compute_dtype: str = "bfloat16",
        vae_dtype: str = "float32",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if compute_dtype not in ("float32", "bfloat16", "float16"):
            raise ValueError(f"Unsupported compute_dtype: {compute_dtype!r}")
        if vae_dtype not in ("float32", "bfloat16", "float16"):
            raise ValueError(f"Unsupported vae_dtype: {vae_dtype!r}")
        if not transformer:
            raise ValueError("GigaWorld-Policy requires a transformer config mapping")
        self.architectures = ["GigaWorldPolicyForActionTraining"]
        self.transformer = deepcopy(transformer)
        self.transformer_pretrained = transformer_pretrained
        self.vae_pretrained = vae_pretrained
        self.strict_load = bool(strict_load)
        self.skip_action_expert = bool(skip_action_expert)
        self.visual_flow_shift = float(visual_flow_shift)
        self.action_flow_shift = float(action_flow_shift)
        self.expand_timesteps = bool(expand_timesteps)
        self.action_repeats = int(action_repeats)
        self.state_repeats = int(state_repeats)
        self.enable_gradient_checkpointing = bool(enable_gradient_checkpointing)
        self.compute_dtype = compute_dtype
        self.vae_dtype = vae_dtype

    @classmethod
    def from_training_config(cls, path: str, **overrides: Any) -> "GigaWorldPolicyConfig":
        """Read the recipe's model YAML and apply explicit overrides."""
        with Path(path).open(encoding="utf-8") as handle:
            settings = yaml.safe_load(handle)
        if not isinstance(settings, dict) or not isinstance(settings.get("model"), dict):
            raise ValueError("GigaWorld-Policy model YAML must contain a model mapping")
        model = dict(settings["model"])
        transformer_override = overrides.pop("transformer", None)
        if transformer_override:
            merged = dict(model.get("transformer", {}))
            merged.update(transformer_override)
            model["transformer"] = merged
        model.update(overrides)
        return cls(**model)
