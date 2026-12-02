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
"""Standard adapter transport and native DCP compatibility checks."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import load, save_file

from hyper_parallel.components.checkpoint.load_groups import copy_into_target
from hyper_parallel.components.peft.config import LoraConfig
from hyper_parallel.components.peft.injection import LoraBuildState, get_lora_build_state
from hyper_parallel.components.peft.lora import LoraLinear
from hyper_parallel.core.distributed_checkpoint import FileSystemReader
from hyper_parallel.integration.torch import get_model_state_dict


def _adapter_weight_key(name: str, adapter_name: str) -> str:
    """Remove only the adapter-name suffix, preserving the module hierarchy."""
    return name.removesuffix(f".{adapter_name}.weight") + ".weight"


def get_peft_model_state_dict(
    model: torch.nn.Module,
    state_dict: Mapping[str, torch.Tensor] | None = None,
    adapter_name: str = "default",
) -> dict[str, torch.Tensor]:
    """Select one native adapter without initialization, copying or all-gather.

    Args:
        model: Idle Hyper model with native LoRA metadata.
        state_dict: Optional model state using canonical names, including the
            adapter-name segment. Defaults to the existing Hyper state reader.
        adapter_name: Adapter to select; this implementation owns one adapter.

    Returns:
        Only A/B tensor entries, with the adapter-name segment removed from keys.
        Sharded tensors remain sharded. Export owns gathering and persistence.

    Raises:
        ValueError: No native adapter, an unknown name or incomplete input state.
    """
    state = get_lora_build_state(model)
    if state is None:
        raise ValueError("Model has no Hyper LoRA adapter")
    if adapter_name != state.options.adapter_name:
        raise ValueError(f"Unknown adapter: {adapter_name!r}")
    values = get_model_state_dict(model) if state_dict is None else state_dict
    missing = set(state.adapter_parameter_fqns) - values.keys()
    if missing:
        raise ValueError(f"Adapter state is missing tensors: {sorted(missing)}")
    return {_adapter_weight_key(name, adapter_name): values[name]
            for name in sorted(state.adapter_parameter_fqns)}


def _validate_lora_configuration(model: torch.nn.Module, directory: str) -> LoraBuildState:
    """Check numerical settings and effective targets using only standard config."""
    state = get_lora_build_state(model)
    if state is None:
        raise ValueError("Model has no Hyper LoRA adapter")
    options = LoraConfig.from_pretrained(directory)
    if any(getattr(options, key) != getattr(state.options, key) for key in ("r", "lora_alpha", "lora_dropout")):
        raise ValueError("LoRA adapter configuration does not match the model")
    targets = set()
    for name, module in model.named_modules():
        if not isinstance(module, (torch.nn.Linear, LoraLinear)):
            continue
        if any(name.startswith(target + ".") for target in state.target_fqns):
            continue
        matches = (re.fullmatch(options.target_modules, name) is not None
                   if isinstance(options.target_modules, str) else
                   any(name == target or name.endswith("." + target) for target in options.target_modules))
        if matches:
            targets.add(name)
    if targets != set(state.target_fqns):
        raise ValueError("LoRA adapter target modules do not match the model")
    return state


def save_lora_config(model: torch.nn.Module, directory: str) -> None:
    """Save standard adapter_config.json on the writing rank.

    Args:
        model: Built model with canonical LoRA metadata.
        directory: Completed checkpoint or adapter directory.
    """
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return
    state = get_lora_build_state(model)
    if state is None:
        raise ValueError("Model has no Hyper LoRA adapter")
    options = replace(state.options, target_modules=state.target_fqns)
    options.save_pretrained(directory, base_model_name_or_path=str(getattr(model, "_hp_lora_base_source", "")))


def validate_lora_checkpoint(model: torch.nn.Module, directory: str) -> None:
    """Validate standard config and DCP tensor metadata before restoring state.

    Args:
        model: Built model defining the required adapter contract.
        directory: Source DCP directory containing adapter_config.json.

    Raises:
        ValueError: Adapter configuration, tensor names or shapes are incompatible.
    """
    state = _validate_lora_configuration(model, directory)
    available = FileSystemReader(directory).load_metadata().state_dict_metadata
    expected = {"model." + name: shape for name, shape in state.global_shapes.items()}
    if not expected.keys() <= available.keys():
        raise ValueError("LoRA checkpoint is missing adapter tensors")
    for name, shape in expected.items():
        if tuple(getattr(available[name], "size", ())) != shape:
            raise ValueError(f"LoRA checkpoint tensor shape mismatch: {name}")


def export_lora_adapter(model: torch.nn.Module, directory: str) -> None:
    """Gather only adapter tensors; all participating ranks must call this method.

    Args:
        model: Idle built model with LoRA weights and final layouts.
        directory: PEFT-compatible adapter destination.
    """
    state = get_lora_build_state(model)
    if state is None:
        raise ValueError("Model has no Hyper LoRA adapter")
    selected = get_peft_model_state_dict(model, adapter_name=state.options.adapter_name)
    full = {}
    writing = not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    for name, value in selected.items():
        if hasattr(value, "full_tensor"):
            value = value.full_tensor()
        if writing:
            full[name] = value.detach().cpu().contiguous().clone()
    if writing:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        save_file({"base_model.model." + key: value for key, value in full.items()},
                  str(path / "adapter_model.safetensors"), metadata={"format": "pt"})
        save_lora_config(model, directory)


def load_lora_weights(model: torch.nn.Module, directory: str) -> None:
    """Load a complete standard adapter into materialized storage in place.

    Args:
        model: Built model with selected adapter parameters.
        directory: Standard adapter directory with config and safetensors or bin weights.
    """
    state = _validate_lora_configuration(model, directory)
    path = Path(directory) / "adapter_model.safetensors"
    raw = (load(path.read_bytes()) if path.is_file() else
           torch.load(Path(directory) / "adapter_model.bin", map_location="cpu", weights_only=True))
    if not isinstance(raw, Mapping):
        raise ValueError("Adapter weights must be a tensor mapping")
    weights = {key.removeprefix("base_model.model."): value for key, value in raw.items()}
    if len(weights) != len(raw):
        raise ValueError("Adapter file contains duplicate tensor aliases")
    name_map = {name: _adapter_weight_key(name, state.options.adapter_name)
                for name in state.adapter_parameter_fqns}
    if set(weights) != set(name_map.values()):
        raise ValueError("Adapter file is missing tensors or contains unexpected tensors")
    for name, key in name_map.items():
        if not isinstance(weights[key], torch.Tensor) or tuple(weights[key].shape) != state.global_shapes[name]:
            raise ValueError(f"Adapter tensor shape mismatch: {key}")
    for name, key in name_map.items():
        copy_into_target(name, weights[key], model.get_parameter(name))
