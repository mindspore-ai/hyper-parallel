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
"""Original LoRA key format; full DCP checkpoints retain the random frozen base."""

from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors.torch import save_file


def upstream_lora_state_dict(full_state: Mapping[str, torch.Tensor], remove_prefix: str = "pipe.dit.") -> dict:
    """Select original PEFT A/B weights from an already gathered CPU state.

    Args:
        full_state: Full, unsharded tensors gathered collectively by the caller.
        remove_prefix: Original WALL-WM checkpoint prefix option.

    Returns:
        Original key names, including lora_A.default and lora_B.default.

    Raises:
        ValueError: The mapping has no adapters or still contains tensor shards.
    """
    result = {}
    for name, tensor in full_state.items():
        if ".lora_A." not in name and ".lora_B." not in name:
            continue
        if hasattr(tensor, "to_local") or tensor.is_meta:
            raise ValueError("Gather full LoRA tensors before upstream export")
        result[name.removeprefix(remove_prefix)] = tensor.detach().cpu().contiguous()
    if not result:
        raise ValueError("No original PEFT LoRA tensors were found")
    return result


def save_upstream_lora(full_state: Mapping[str, torch.Tensor], path: str,
                       remove_prefix: str = "pipe.dit.") -> None:
    """Write a native WALL-WM adapter after the caller gathers full tensors."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_file(upstream_lora_state_dict(full_state, remove_prefix), str(destination))
