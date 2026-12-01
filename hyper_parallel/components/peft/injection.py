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
"""In-place PEFT injection before Hyper layout planning and FSDP."""

from __future__ import annotations

import re
from dataclasses import dataclass

from torch import nn

from hyper_parallel.components.peft.config import LoraOptions, normalize_lora_config


@dataclass(frozen=True)
class LoraBuildState:
    """Canonical names survive wrapping without retaining stale parameters."""

    options: LoraOptions
    target_fqns: tuple[str, ...]
    adapter_parameter_fqns: tuple[str, ...]
    base_key_mapping: dict[str, str]
    global_shapes: dict[str, tuple[int, ...]]


def prepare_lora(model: nn.Module, raw_config: object | None) -> LoraBuildState | None:
    """Freeze the base and inject ordinary LoRA into selected Linear modules.

    Args:
        model: Final replaced model before parallel planning.
        raw_config: Plain LoRA configuration, or None for unchanged construction.

    Returns:
        Canonical construction metadata, or None when disabled.

    Raises:
        ValueError: Targets are invalid or the model already owns an adapter.
        ImportError: The optional PEFT dependency is unavailable.
    """
    if raw_config is None:
        return None
    if getattr(model, "peft_config", None):
        raise ValueError("Model already has PEFT adapters")
    options = normalize_lora_config(raw_config)
    targets = []
    mapping = {}
    for name, module in model.named_modules():
        matches = (re.fullmatch(options.target_modules, name) is not None
                   if isinstance(options.target_modules, str) else
                   any(name == target or name.endswith("." + target) for target in options.target_modules))
        if not matches:
            continue
        if not isinstance(module, nn.Linear):
            raise ValueError(f"LoRA target {name!r} must be an ordinary nn.Linear")
        targets.append(name)
        for key, _ in module.named_parameters(recurse=False):
            mapping[f"{name}.{key}"] = f"{name}.base_layer.{key}"
    if not targets:
        raise ValueError("No Linear modules matched target_modules")
    # PEFT is optional for every build that does not select this feature.
    from peft import LoraConfig, inject_adapter_in_model  # pylint: disable=C0415

    config = LoraConfig(r=options.r, lora_alpha=options.lora_alpha,
                        lora_dropout=options.lora_dropout, bias="none", target_modules=targets)
    model.requires_grad_(False)
    inject_adapter_in_model(config, model, adapter_name=options.adapter_name)
    names = tuple(sorted(f"{name}.lora_{kind}.{options.adapter_name}.weight"
                         for name in targets for kind in ("A", "B")))
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if trainable != set(names):
        raise ValueError("Injected trainable parameter set differs from declared LoRA weights")
    state = LoraBuildState(options, tuple(sorted(targets)), names, mapping,
                           {name: tuple(model.get_parameter(name).shape) for name in names})
    model._hp_lora_state = state  # pylint: disable=protected-access
    return state
