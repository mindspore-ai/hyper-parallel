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
"""ModelAdapterSpec registration for the 12B PlaceHolder SigLIP2 multimodal model."""

from __future__ import annotations

from typing import Any

from torch import nn

from hyper_parallel.components.modules.vision.dp_balance_bridge import build_siglip2_encoder_parallel_spec
from hyper_parallel.components.modules.vision.policies import (
    configure_vision_activation_checkpointing,
    get_default_vlm_freeze_groups,
    get_vision_fsdp_excluded_subtrees,
    get_vision_fsdp_wrap_modules,
    order_vision_first_fsdp_units,
    validate_fsdp_only_parallelism,
)
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import register_custom_model


def model_sharding(*, model: nn.Module, context: Any) -> dict[str, ModuleShardingSpec]:
    """Enforce FSDP-only + Encoder-DP parallelism (no TP/CP/EP/PP) with replicated base layouts."""
    validate_fsdp_only_parallelism(context.axis_sizes, context_name="PlaceHolderForConditionalGeneration")
    params = {name: {} for name, _ in model.named_parameters()}
    return {
        "": ModuleShardingSpec(
            params=params,
            in_src={},
            in_dst={},
            out_src={},
            out_dst={},
            is_boundary=False,
        )
    }


def get_fsdp_wrap_modules(model: nn.Module) -> tuple[str, ...]:
    """Return disjoint visual FSDP child units for the 12B multimodal model."""
    return get_vision_fsdp_wrap_modules(model, "model.visual")


def get_fsdp_excluded_subtrees(model: nn.Module) -> tuple[str, ...]:
    """Exclude ``model.visual`` from automatic HF decoder container discovery."""
    return get_vision_fsdp_excluded_subtrees(model, "model.visual")


def get_fsdp_execution_order(model: nn.Module, module_fqns: tuple[str, ...]) -> tuple[str, ...]:
    """Order visual FSDP child units ahead of 12B text layers."""
    return order_vision_first_fsdp_units(model, module_fqns, prefix="model.visual")


def configure_activation_checkpointing(model: nn.Module) -> None:
    """Align checkpoint replay across ranks on every wrapped SigLIP2 vision block."""
    configure_vision_activation_checkpointing(model, "model.visual")


def get_freeze_groups(model: nn.Module) -> dict[str, tuple[str, ...]]:
    """Expose independent ``vision``, ``projector``, and ``language`` freeze groups."""
    language_prefixes: list[str] = ["model.language_model", "lm_head"]
    if getattr(model, "mtp", None) is not None:
        language_prefixes.append("mtp")
    return get_default_vlm_freeze_groups(
        model,
        vision_prefix="model.visual",
        language_prefixes=tuple(language_prefixes),
    )


def _load_encoder_parallel_spec() -> Any:
    """Return the cross-DP Encoder-DP balance spec for ``model.visual``."""
    return build_siglip2_encoder_parallel_spec(prefix="model.visual")


MODEL_SPEC = ModelAdapterSpec(
    architecture="PlaceHolderForConditionalGeneration",
    model_type="place_holder",
    sharding=model_sharding,
    fsdp_wrap_modules=get_fsdp_wrap_modules,
    fsdp_excluded_subtrees=get_fsdp_excluded_subtrees,
    fsdp_execution_order=get_fsdp_execution_order,
    activation_checkpointing=configure_activation_checkpointing,
    encoder_parallel=_load_encoder_parallel_spec,
    freeze_groups=get_freeze_groups,
)

register_custom_model(
    "PlaceHolderForConditionalGeneration",
    "hyper_parallel.models.place_holder.modeling_place_holder_vl",
    "PlaceHolderForConditionalGeneration",
)

__all__ = [
    "MODEL_SPEC",
    "configure_activation_checkpointing",
    "get_freeze_groups",
    "get_fsdp_excluded_subtrees",
    "get_fsdp_execution_order",
    "get_fsdp_wrap_modules",
    "model_sharding",
]
