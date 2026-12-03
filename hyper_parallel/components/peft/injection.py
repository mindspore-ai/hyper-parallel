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
"""In-place native LoRA injection before Hyper layout planning and FSDP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from torch import nn

from hyper_parallel.components.peft.config import LoraConfig, normalize_lora_config
from hyper_parallel.components.peft.lora import LoraLinear
from hyper_parallel.core.dtensor.placement_types import Replicate


@dataclass(frozen=True)
class LoraBuildState:
    """Canonical names survive wrapping without retaining stale parameters."""

    options: LoraConfig
    target_fqns: tuple[str, ...]
    adapter_parameter_fqns: tuple[str, ...]
    base_key_mapping: dict[str, str]
    global_shapes: dict[str, tuple[int, ...]]


def get_lora_build_state(model: nn.Module) -> LoraBuildState | None:
    """Read construction metadata without copying parameters or collecting weights.

    Args:
        model: Hyper model before or after its configured sharding.

    Returns:
        Metadata recorded during injection, or None when LoRA is not selected.
    """
    return getattr(model, "_hp_lora_state", None)


def validate_lora_sharding(model: nn.Module, plan: Any) -> None:
    """Reject expert-sharded adapters before their low-rank axis is misinterpreted.

    Args:
        model: Model with optional native LoRA construction metadata.
        plan: Final Hyper plan, before parameter layouts are applied.

    Raises:
        ValueError: A selected adapter would be partitioned along the expert axis.
    """
    state = get_lora_build_state(model)
    if state is None:
        return
    adapter_names = set(state.adapter_parameter_fqns)
    for boundary, spec in plan.modules.items():
        for name, placements in (spec.params or {}).items():
            parameter_name = f"{boundary}.{name}" if boundary else name
            expert_layout = (placements or {}).get("ep")
            if (parameter_name in adapter_names and expert_layout is not None
                    and not isinstance(expert_layout, Replicate)):
                raise ValueError(f"LoRA inside EP-sharded experts is not supported: {parameter_name}")


def _find_target_linears(model: nn.Module, options: LoraConfig) -> dict[str, nn.Linear]:
    """Validate all targets before allocating wrappers or changing the model."""
    targets = {}
    for name, module in model.named_modules():
        if not options.matches_target(name):
            continue
        if not name:
            raise ValueError("LoRA must target named child Linear modules, not the model root")
        if not isinstance(module, nn.Linear):
            raise ValueError(f"LoRA target {name!r} must be an ordinary nn.Linear")
        targets[name] = module
    if not targets:
        raise ValueError("No Linear modules matched target_modules")
    return targets


def prepare_lora(model: nn.Module, raw_config: object | None) -> LoraBuildState | None:
    """Freeze the base and inject ordinary LoRA into selected Linear modules.

    Args:
        model: Final replaced model before parallel planning.
        raw_config: Plain LoRA configuration, or None for unchanged construction.

    Returns:
        Canonical construction metadata, or None when disabled.

    Raises:
        ValueError: Targets are invalid or the model already owns an adapter.
    """
    if raw_config is None:
        return None
    if get_lora_build_state(model) is not None or getattr(model, "peft_config", None):
        raise ValueError("Model already has PEFT adapters")
    options = normalize_lora_config(raw_config)
    targets = _find_target_linears(model, options)
    mapping = {f"{name}.{key}": f"{name}.base_layer.{key}" for name, module in targets.items()
               for key, _ in module.named_parameters(recurse=False)}
    # Validate and allocate every wrapper before freezing or changing the source tree.
    wrappers = {name: LoraLinear(module, options) for name, module in targets.items()}
    model.requires_grad_(False)
    for name, wrapper in wrappers.items():
        parent_name, _, child_name = name.rpartition(".")
        setattr(model.get_submodule(parent_name), child_name, wrapper)
    names = tuple(sorted(f"{name}.lora_{kind}.{options.adapter_name}.weight"
                         for name in targets for kind in ("A", "B")))
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if trainable != set(names):
        raise ValueError("Injected trainable parameter set differs from declared LoRA weights")
    state = LoraBuildState(options, tuple(sorted(targets)), names, mapping,
                           {name: tuple(model.get_parameter(name).shape) for name in names})
    model._hp_lora_state = state  # pylint: disable=protected-access
    model.peft_config = {options.adapter_name: options}
    return state
