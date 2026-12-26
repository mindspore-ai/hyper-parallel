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

from collections.abc import Mapping
from typing import Any

from hyper_parallel.distributed.fsdp_plan import FSDPUnitSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.fsdp_plan import shared_first_fsdp_plan
from hyper_parallel.models.qwen3_5.checkpoint_mapping import export_text_checkpoint
from hyper_parallel.models.qwen3_5.qwen3_5_spec import register_hf_rotary_buffers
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
    """Load the shared text and image-text chunked objective."""
    from hyper_parallel.models.qwen3_5.components import chunk_loss  # pylint: disable=C0415
    return chunk_loss


def _load_encoder_parallel():
    """Load the opt-in visual runtime without importing optional HF vision code."""
    from hyper_parallel.models.qwen3_5.components.encoder_parallel import (  # pylint: disable=C0415
        get_encoder_parallel_spec,
    )
    return get_encoder_parallel_spec()


def _project_input_identity(
    model_inputs: Mapping[str, Any],
    loss_inputs: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Expose replicated geometry and local targets as separate hash inputs."""
    geometry = model_inputs.get("vlm_cp_inputs")
    projected_model = dict(model_inputs)
    plan = projected_model.pop("encoder_parallel_plan", None)
    local = projected_model.pop("encoder_parallel_inputs", None)
    if plan is not None:
        items = sorted((item for bucket in plan.buckets for item in bucket), key=lambda item: item.item_id)
        projected_model["encoder_image_spans"] = tuple(
            (item.decoder_token_start, item.output_rows, item.metadata["grid"]) for item in items
        )
    if local is not None:
        projected_model["encoder_local_patches"] = local.patches
    if geometry is None:
        return projected_model, loss_inputs

    projected_model["vlm_cp_inputs"] = (geometry.input_ids, geometry.attention_mask, geometry.token_type_ids)
    projected_model["vlm_cp_targets"] = geometry.targets
    projected_loss = dict(loss_inputs)
    # Qwen CP rebuilds legacy labels with a sentinel at every shard boundary.
    # The shifted targets used by the objective have the same meaning on every layout.
    if "shift_labels" in projected_loss:
        projected_model.pop("labels", None)
        projected_loss.pop("labels", None)
    return projected_model, projected_loss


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
        input_identity_projection=_project_input_identity,
    ))


def _vlm_fsdp_plan(model: Any) -> list[FSDPUnitSpec]:
    """Keep patch embedding and merger in the same root precision scope as Qwen3.5."""
    return [unit for unit in shared_first_fsdp_plan(model) if unit.role not in ("patch_embed", "merger")]


def _vlm_layer_fsdp_plan(model: Any) -> list[FSDPUnitSpec]:
    """Fuse each dense decoder parent while keeping routed experts independently sharded."""
    plan = _vlm_fsdp_plan(model)
    nested: list[FSDPUnitSpec] = []
    emitted_parents: set[str] = set()
    for unit in plan:
        if unit.role not in ("attention", "shared_experts", "router", "experts"):
            nested.append(unit)
            continue
        if ".layers." not in unit.fqn:
            nested.append(unit)
            continue
        if ".mlp." in unit.fqn:
            parent_fqn = unit.fqn.rsplit(".mlp.", 1)[0]
        else:
            parent_fqn = unit.fqn.rsplit(".", 1)[0]
        if parent_fqn not in emitted_parents:
            emitted_parents.add(parent_fqn)
            nested.append(FSDPUnitSpec(parent_fqn, "decoder_layer", unit.scope, comm_fusion=True))
        if unit.role == "experts":
            nested.append(unit)
    return nested


QWEN3_5_MOE_TEXT_SPEC = ModelAdapterSpec(
    fsdp_plan=shared_first_fsdp_plan,
    checkpoint_export=_export_text_checkpoint,
    architecture="Qwen3_5MoeForCausalLM",
    model_type="qwen3_5_moe_text",
    loss=_load_loss,
    sharding_rules=_load_sharding_rules,
)

QWEN3_5_MOE_SPEC = ModelAdapterSpec(
    materialization=register_hf_rotary_buffers,
    architecture="Qwen3_5MoeForConditionalGeneration",
    model_type="qwen3_5_moe",
    loss=_load_loss,
    encoder_parallel=_load_encoder_parallel,
    sharding_rules=_load_sharding_rules,
    fsdp_plan=_vlm_fsdp_plan,
    layer_fsdp_plan=_vlm_layer_fsdp_plan,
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
