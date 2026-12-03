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
"""Deterministic adapter initialization and base checkpoint key conversion."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable

import torch

from hyper_parallel.components.checkpoint.load_groups import copy_into_target
from hyper_parallel.components.checkpoint.weight_conversion import WeightRenaming
from hyper_parallel.components.peft.injection import LoraBuildState


def make_lora_initializers(state: LoraBuildState | None) -> dict[str, Callable[[], torch.Tensor]]:
    """Build CPU factories using global shapes and independent RNG streams.

    Args:
        state: Pre-sharding adapter metadata, or None.

    Returns:
        Exact parameter names mapped to deterministic full-tensor factories.
    """
    if state is None:
        return {}
    factories = {}
    for name in state.adapter_parameter_fqns:
        shape = state.global_shapes[name]
        seed = (state.options.seed + int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")) % (2**63)
        factories[name] = _factory(shape, name.endswith(f".lora_A.{state.options.adapter_name}.weight"), seed)
    return factories


def _factory(shape: tuple[int, ...], random_a: bool, seed: int) -> Callable[[], torch.Tensor]:
    def create() -> torch.Tensor:
        value = torch.zeros(shape, device="cpu", dtype=torch.float32)
        if random_a:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            torch.nn.init.kaiming_uniform_(value, a=math.sqrt(5), generator=generator)
        return value
    return create


def initialize_lora(model: torch.nn.Module, state: LoraBuildState | None) -> None:
    """Restore adapter initialization after generic model initialization.

    Args:
        model: Materialized model with final parameter layouts.
        state: Metadata captured before sharding.
    """
    for name, factory in make_lora_initializers(state).items():
        copy_into_target(name, factory(), model.get_parameter(name))


def compose_lora_weight_mapping(
    weights_mapping: list | None,
    state: LoraBuildState | None,
    model: torch.nn.Module | None = None,
) -> list | None:
    """Add exact checkpoint renames for the selected base-layer wrappers.

    Args:
        weights_mapping: Existing model conversion rules.
        state: Selected adapter targets, or None.
        model: Model receiving the adapter, so the plain renaming can also be
            published for loaders that normalize names before matching.

    Returns:
        Existing mapping unchanged when disabled; otherwise augmented conversion rules.

    Note:
        ``model._hp_lora_base_key_mapping`` carries the same renames in plain
        ``source -> target`` form. Loaders that route a checkpoint through
        replacement conversions match against pre-replacement parameter names
        (captured before the adapter was injected), so there the renaming has
        to be applied to the converted name instead of the checkpoint key.
    """
    if state is None:
        return weights_mapping
    if model is not None:
        model._hp_lora_base_key_mapping = dict(state.base_key_mapping)  # pylint: disable=protected-access
    renames = [WeightRenaming(source_patterns="^" + re.escape(source) + "$", target_patterns=target)
               for source, target in state.base_key_mapping.items()]
    return [*(weights_mapping or ()), *renames]
