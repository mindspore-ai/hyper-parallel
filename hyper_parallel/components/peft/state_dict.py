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
"""Adapter-only transport and versioned checkpoint compatibility metadata."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load, save_file

from hyper_parallel.components.checkpoint.load_groups import copy_into_target
from hyper_parallel.components.peft.injection import get_lora_build_state
from hyper_parallel.core.distributed_checkpoint import FileSystemReader
from hyper_parallel.integration.torch import get_model_state_dict


_MANIFEST = "lora_manifest.json"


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


def _manifest(model: torch.nn.Module) -> dict:
    state = get_lora_build_state(model)
    if state is None:
        raise ValueError("Model has no Hyper LoRA adapter")
    options = asdict(state.options)
    options.pop("seed", None)
    options.pop("adapter_path", None)
    options.pop("target_modules", None)
    config = getattr(model, "config", None)
    config = config.to_dict() if config is not None else {}
    for key in ("_name_or_path", "transformers_version", "torch_dtype", "dtype"):
        config.pop(key, None)
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
    return {"version": 1, "options": options, "targets": list(state.target_fqns),
            "shapes": {key: list(value) for key, value in state.global_shapes.items()},
            "base_config_sha256": digest,
            "base_source": str(getattr(model, "_hp_lora_base_source", ""))}


def save_lora_manifest(model: torch.nn.Module, directory: str) -> None:
    """Publish adapter compatibility metadata on the writing rank.

    Args:
        model: Built model with canonical LoRA metadata.
        directory: Completed checkpoint or adapter directory.
    """
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    temporary = path / (_MANIFEST + ".tmp")
    temporary.write_text(json.dumps(_manifest(model), indent=2) + "\n", encoding="utf-8")
    temporary.replace(path / _MANIFEST)


def validate_lora_manifest(model: torch.nn.Module, directory: str, *, dcp: bool = False) -> None:
    """Reject incompatible adapters before modifying live weights or optimizer state.

    Args:
        model: Built model defining the required adapter contract.
        directory: Source checkpoint directory.
        dcp: Also require every adapter key in persisted DCP metadata.

    Raises:
        ValueError: Compatibility metadata or adapter tensors are incomplete.
    """
    path = Path(directory)
    actual = json.loads((path / _MANIFEST).read_text(encoding="utf-8"))
    if actual != _manifest(model):
        raise ValueError("LoRA checkpoint configuration, base config or target shapes do not match")
    if dcp:
        available = FileSystemReader(directory).load_metadata().state_dict_metadata
        expected = {"model." + name for name in actual["shapes"]}
        if not expected <= set(available):
            raise ValueError("LoRA checkpoint is missing adapter tensors")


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
                  str(path / "adapter_model.safetensors"))
        config = {"peft_type": "LORA", "r": state.options.r, "lora_alpha": state.options.lora_alpha,
                  "lora_dropout": state.options.lora_dropout, "bias": "none", "inference_mode": True,
                  "target_modules": list(state.target_fqns),
                  "base_model_name_or_path": str(getattr(model, "_hp_lora_base_source", ""))}
        (path / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        save_lora_manifest(model, directory)


def load_lora_weights(model: torch.nn.Module, directory: str) -> None:
    """Load a complete standard adapter into materialized storage in place.

    Args:
        model: Built model with selected adapter parameters.
        directory: Adapter directory exported by Hyper.
    """
    validate_lora_manifest(model, directory)
    state = get_lora_build_state(model)
    weights = {key.removeprefix("base_model.model."): value for key, value in
               load((Path(directory) / "adapter_model.safetensors").read_bytes()).items()}
    name_map = {name: _adapter_weight_key(name, state.options.adapter_name)
                for name in state.adapter_parameter_fqns}
    if set(weights) != set(name_map.values()):
        raise ValueError("Adapter file is missing tensors or contains unexpected tensors")
    for name, key in name_map.items():
        if tuple(weights[key].shape) != state.global_shapes[name]:
            raise ValueError(f"Adapter tensor shape mismatch: {key}")
    for name, key in name_map.items():
        copy_into_target(name, weights[key], model.get_parameter(name))
