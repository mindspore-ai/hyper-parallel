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
"""FSDP units follow the GWP transformer execution boundaries."""

from typing import Any


def fsdp_wrap_modules(model: Any) -> tuple[str, ...]:
    """Declare attention/MLP-heavy GWP units for FSDP sharding."""
    transformer = model.transformer
    units = [f"transformer.blocks.{index}" for index in range(len(transformer.blocks))]
    for name in (
        "transformer.patch_embedding",
        "transformer.condition_embedder",
        "transformer.action_condition_embedder",
        "transformer.state_encoder",
        "transformer.action_encoder",
        "transformer.action_decoder",
    ):
        if getattr(model, name.split(".", 1)[0], None) is not None and getattr(
            transformer, name.split(".", 1)[1], None
        ) is not None:
            units.append(name)
    return tuple(units)


def fsdp_excluded_subtrees(model: Any) -> tuple[str, ...]:
    """Use exact declared units instead of automatic transformer discovery."""
    del model
    return ("transformer",)


def fsdp_execution_order(model: Any, selected: Any) -> tuple[str, ...]:
    """Order the first invocation: conditioning, encoders, blocks, decoder."""
    transformer = model.transformer
    order = [
        "transformer.patch_embedding",
        "transformer.condition_embedder",
        "transformer.action_condition_embedder",
        "transformer.state_encoder",
        "transformer.action_encoder",
    ]
    order.extend(f"transformer.blocks.{index}" for index in range(len(transformer.blocks)))
    order.append("transformer.action_decoder")
    selected = set(selected)
    return tuple(name for name in order if name in selected) + tuple(sorted(selected - set(order)))
