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
"""FSDP units follow actual video-block and action-module invocation boundaries."""

from typing import Any


def fsdp_wrap_modules(model: Any) -> tuple[str, ...]:
    """Declare units for the two towers and frozen encoders.

    Args:
        model: The complete WALL-WM model after native PEFT injection.

    Returns:
        Exact module names whose __call__ boundaries participate in execution.
    """
    units = [f"pipe.dit.blocks.{index}" for index in range(len(model.pipe.dit.blocks))]
    for name in ("action_transformer", "action_encoder", "action_decoder", "action_conditioner",
                 "text_encoder"):
        if getattr(model.pipe, name, None) is not None:
            units.append("pipe." + name)
    # VAE encode() bypasses __call__; its parameters must remain on the root unit.
    return tuple(units)


def fsdp_excluded_subtrees(model: Any) -> tuple[str, ...]:
    """Use exact model-owned units instead of decoder-container heuristics."""
    del model
    return ("pipe",)


def fsdp_execution_order(model: Any, selected: Any) -> tuple[str, ...]:
    """Order the first invocation: conditioning, video blocks, then action denoising."""
    order = ["pipe.text_encoder"]
    order.extend(f"pipe.dit.blocks.{index}" for index in range(len(model.pipe.dit.blocks)))
    order.extend(("pipe.action_encoder", "pipe.action_conditioner", "pipe.action_transformer", "pipe.action_decoder"))
    selected = set(selected)
    return tuple(name for name in order if name in selected) + tuple(sorted(selected - set(order)))
