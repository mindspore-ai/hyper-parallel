# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Qwen3.5-MoE model identity: HP-native text decoder plus the VLM adapter."""

from __future__ import annotations

from typing import Any

from hyper_parallel.distributed.fsdp_plan import FSDPUnitSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.fsdp_plan import shared_first_fsdp_plan
from hyper_parallel.models.qwen3_5.components.checkpoint_export import export_text_checkpoint
from hyper_parallel.models.qwen3_5.components.materialization import register_rotary_materialization
from hyper_parallel.models.qwen3_5.components.replacements import load_replacements
from hyper_parallel.models.qwen3_5.components.validation_inputs import project_input_identity
from hyper_parallel.models.registry import register_custom_model, register_model_adapter


def _export_text_checkpoint(
    model: Any, state_dict: dict[str, Any], save_original_format: bool | None,
) -> tuple[dict[str, Any], bool]:
    """Export HF weights, reversing this decoder's own fused layouts.

    The dense policy only undoes module-replacement conversions, so the native
    decoder would otherwise write fused experts, gated QKV and interleaved GDN
    rows into an HF file that cannot be loaded back. Only models carrying the
    native marker are reversed here; every other model keeps the shared policy.
    The resolved flag stays untouched, so the downstream writer never reverses
    the same conversions twice.

    Args:
        model: Metadata-isolated HF export view.
        state_dict: Gathered model weights.
        save_original_format: True restores the source format, None selects the
            model default, False keeps the native layout flag.

    Returns:
        Weights in the released HF layout and the resolved original-format flag.
    """
    # Imported lazily: registering the spec must not pull the whole decoder in.
    from hyper_parallel.components.checkpoint.weight_conversion import (  # pylint: disable=C0415
        revert_weight_conversion,
    )
    from hyper_parallel.models.qwen3_5_moe.modeling_qwen3_5_moe import (  # pylint: disable=C0415
        _family_weight_conversions,
    )

    state_dict, resolved = export_text_checkpoint(model, state_dict, save_original_format)
    if save_original_format is not True and getattr(model, "_hp_qwen3_5_moe_native", False):
        original_mapping = getattr(model, "_weight_conversions", None)
        try:
            model._weight_conversions = _family_weight_conversions(model.config)  # pylint: disable=protected-access
            state_dict = revert_weight_conversion(model, state_dict)
        finally:
            model._weight_conversions = original_mapping  # pylint: disable=protected-access
    return state_dict, resolved


def _load_sharding_rules():
    """Return GDN and shared-expert parameter role overrides."""
    from hyper_parallel.distributed.tensor_parallel.param_role import (  # pylint: disable=C0415
        ParamRole,
    )

    return [
        ("in_proj_qkv", ParamRole.FUSED_QKV),
        (["in_proj_z", "in_proj_b", "in_proj_a", "conv1d"], ParamRole.COLWISE),
        (["A_log", "dt_bias"], ParamRole.COLWISE),
        ("out_proj", ParamRole.ROWWISE),
        ("shared_expert_gate", ParamRole.REPLICATED),
    ]


def _load_loss():
    """Load the model-owned text objective with the shared auxiliary contract."""
    from hyper_parallel.models.qwen3_5.components import chunk_loss  # pylint: disable=C0415
    return chunk_loss


def _load_vlm_loss():
    """Keep the visual training objective separate from the text loss adapter."""
    from hyper_parallel.models.qwen3_5.components import vlm_chunk_loss  # pylint: disable=C0415
    return vlm_chunk_loss


def _load_encoder_parallel():
    """Load the opt-in visual runtime without importing optional HF vision code."""
    from hyper_parallel.models.qwen3_5.components.encoder_parallel import (  # pylint: disable=C0415
        get_encoder_parallel_spec,
    )
    return get_encoder_parallel_spec()


def _load_validation():
    """Declare Qwen MoE VLM input identity for context-parallel validation."""
    from hyper_parallel.models.validation_spec import (  # pylint: disable=C0415
        DataValidationSpec,
        ModelValidationSpec,
    )

    vision_fields = ("pixel_values", "image_grid_thw")
    return ModelValidationSpec(data=DataValidationSpec(
        cp_replicated_forward_fields=(*vision_fields, "vlm_cp_inputs"),
        modality_fields=vision_fields,
        input_identity_projection=project_input_identity,
    ))


def _vlm_fsdp_plan(model: Any) -> list[FSDPUnitSpec]:
    """Keep patch embedding and merger in the same root precision scope as Qwen3.5."""
    return [unit for unit in shared_first_fsdp_plan(model) if unit.role not in ("patch_embed", "merger")]


QWEN3_5_MOE_TEXT_SPEC = ModelAdapterSpec(
    fsdp_plan=shared_first_fsdp_plan,
    checkpoint_export=_export_text_checkpoint,
    architecture="Qwen3_5MoeForCausalLM",
    model_type="qwen3_5_moe_text",
    loss=_load_loss,
    sharding_rules=_load_sharding_rules,
)

QWEN3_5_MOE_SPEC = ModelAdapterSpec(
    materialization=register_rotary_materialization,
    architecture="Qwen3_5MoeForConditionalGeneration",
    model_type="qwen3_5_moe",
    loss=_load_vlm_loss,
    encoder_parallel=_load_encoder_parallel,
    replacements=load_replacements,
    sharding_rules=_load_sharding_rules,
    fsdp_plan=_vlm_fsdp_plan,
    validation=_load_validation,
)

# The HP-native text decoder replaces the Transformers implementation unless
# the recipe selects force_hf.
register_custom_model(
    "Qwen3_5MoeForCausalLM",
    "hyper_parallel.models.qwen3_5_moe.modeling_qwen3_5_moe",
    "Qwen3_5MoeForCausalLM",
)
register_model_adapter(QWEN3_5_MOE_SPEC)

# The directory's canonical registration entry is the text decoder; the VLM
# spec self-registers on import next to it.
MODEL_SPEC = QWEN3_5_MOE_TEXT_SPEC


__all__ = ["MODEL_SPEC", "QWEN3_5_MOE_SPEC", "QWEN3_5_MOE_TEXT_SPEC"]
