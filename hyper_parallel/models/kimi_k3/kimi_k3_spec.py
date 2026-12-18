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
"""K3 declarations using public computation families and a model-owned temporal vision family."""

from __future__ import annotations

from torch import Tensor, nn

from hyper_parallel.components.checkpoint.weight_conversion import revert_weight_conversion
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.kimi_k3.pipeline import get_pipeline_spec
from hyper_parallel.models.registry import register_custom_model


def get_fsdp_prefetch_group(module_fqn: str) -> str:
    """Keep vision and nested experts on separate FSDP prefetch chains from the decoder."""
    if module_fqn.startswith("vision_tower.") or module_fqn == "mm_projector":
        return "vision"
    if module_fqn.endswith(".experts"):
        return "experts"
    return "decoder"


def get_fsdp_wrap_modules(model: nn.Module) -> tuple[str, ...]:
    """Expose visual blocks and projector as units separate from the language decoder."""
    if model.vision_tower is None:
        return ()
    return tuple(f"vision_tower.encoder.blocks.{index}" for index in range(len(model.vision_tower.encoder.blocks))) + (
        "mm_projector",
    )


def get_fsdp_excluded_subtrees(model: nn.Module) -> tuple[str, ...]:
    """Exclude the visual architecture from language decoder discovery."""
    return ("vision_tower", "mm_projector") if model.vision_tower is not None else ()


def export_checkpoint(
    model: nn.Module, state_dict: dict[str, Tensor], save_original_format: bool | None,
) -> tuple[dict[str, Tensor], bool | None]:
    """Reverse the same scoped mappings used for direct construction and HF loading."""
    if save_original_format is False or not getattr(model, "_weight_conversions", None):
        return state_dict, save_original_format
    return revert_weight_conversion(model, state_dict), False


MODEL_SPEC = ModelAdapterSpec(
    architecture="KimiK3ForConditionalGeneration",
    model_type="kimi_k3",
    pipeline_parallel=get_pipeline_spec,
    checkpoint_export=export_checkpoint,
    fsdp_prefetch_group=get_fsdp_prefetch_group,
    fsdp_wrap_modules=get_fsdp_wrap_modules,
    fsdp_excluded_subtrees=get_fsdp_excluded_subtrees,
)
register_custom_model(
    "KimiK3ForConditionalGeneration", "hyper_parallel.models.kimi_k3.modeling_kimi_k3", "KimiK3ForConditionalGeneration"
)
