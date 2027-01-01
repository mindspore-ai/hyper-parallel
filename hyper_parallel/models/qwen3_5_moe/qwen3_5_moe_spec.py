# Copyright 2026-2027 Huawei Technologies Co., Ltd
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
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from hyper_parallel.core.fully_shard.hsdp_utils import get_hsdp_state
from hyper_parallel.distributed.fsdp_plan import FSDPUnitSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.fsdp_plan import shared_first_fsdp_plan
from hyper_parallel.models.qwen3_5.checkpoint_mapping import export_text_checkpoint
from hyper_parallel.models.qwen3_5.qwen3_5_spec import register_hf_rotary_buffers
from hyper_parallel.models.registry import register_custom_model, register_model_adapter

if TYPE_CHECKING:
    from hyper_parallel.trainer.config.parallelism import PlanOverride
    from hyper_parallel.trainer.config.trainer import TrainerConfig


def _validate_recipe(config: TrainerConfig) -> None:
    model = config.model.to_dict()
    if model["_target_"] != "hyper_parallel.models.qwen3_5.components.vision_parallel.build_hf_qwen_vlm":
        raise ValueError("VL40 requires the Qwen3.5 MoE HF VLM recipe")
    if config.optimizer.target.to_dict()["_target_"] != "hyper_parallel.components.optim.AdamW":
        raise ValueError("VL40 requires HyperParallel AdamW")
    parallel = config.accelerator
    fsdp = config.fsdp_config
    if (
        parallel.tp_size,
        parallel.cp_size,
        parallel.pp_size,
        parallel.ep_size,
        fsdp.dp_shard_size,
        fsdp.edp_shard_size,
    ) != (1, 1, 1, 8, 8, 1):
        raise ValueError("VL40 requires TP/CP/PP 1, EP 8, DP shard 8 and EDP shard 1")
    training = config.training
    if (training.backend, training.global_batch_size, training.micro_batch_size) != ("hccl", 8, 1):
        raise ValueError("VL40 requires HCCL, global_batch_size=8 and micro_batch_size=1")
    if fsdp.wrapper_class:
        raise ValueError("VL40 requires automatic FSDP wrapping")
    precision = fsdp.mix_precision
    if (model.get("torch_dtype"), precision.param_dtype, precision.reduce_dtype) != (
        "bfloat16",
        "bfloat16",
        "float32",
    ) or config.optimizer.fp32_main_params:
        raise ValueError("VL40 requires BF16 model and optimizer parameters with FP32 reduction")
    if (
        model.get("attn_implementation") != "sdpa"
        or config.compile.enabled
        or (config.activation_checkpoint is not None and config.activation_checkpoint.mode != "off")
    ):
        raise ValueError("VL40 requires SDPA with compilation and activation checkpointing disabled")


def _enable_expert_exchange(rules: list[PlanOverride]) -> list[PlanOverride]:
    updated = list(rules)
    modules = set()
    for index, rule in enumerate(rules):
        action = rule.replace
        if action is None or action.kind != "module" or isinstance(action.implementation, str):
            continue
        implementation = action.implementation
        target = implementation.to_dict()["_target_"]
        modules.add(target)
        if target == "hyper_parallel.components.modules.GroupedExperts":
            experts = implementation.replace(exchange_expert_counts=True)
            updated[index] = replace(rule, replace=replace(action, implementation=experts))
    if not {
        "hyper_parallel.components.modules.GroupedExperts",
        "hyper_parallel.components.modules.GatedDeltaNet",
    }.issubset(modules):
        raise ValueError("VL40 requires the GroupedExperts and GatedDeltaNet replacement rules")
    return updated


def _vlm_replacements() -> list[PlanOverride]:
    # The trainer resolves model specs during its own import.
    from hyper_parallel.trainer.config.parallelism import PlanOverride, ReplaceAction

    hf = "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe"
    adapter = "hyper_parallel.models.qwen3_5.components.vision_parallel"
    return [
        PlanOverride(
            match=[
                "model.language_model.layers.*.input_layernorm",
                "model.language_model.layers.*.post_attention_layernorm",
                "model.language_model.layers.*.self_attn.q_norm",
                "model.language_model.layers.*.self_attn.k_norm",
                "model.language_model.norm",
            ],
            replace=ReplaceAction(kind="module", source_type=f"{hf}.Qwen3_5MoeRMSNorm", exact_type=True,
                                  implementation=f"{adapter}.replace_offset_norm"),
        ),
        PlanOverride(
            match="model.visual.blocks.*.attn",
            replace=ReplaceAction(kind="module", source_type=f"{hf}.Qwen3_5MoeVisionAttention", exact_type=True,
                                  implementation=f"{adapter}.replace_single_image_attention"),
        ),
    ]


def apply_vl40_optimization(config: TrainerConfig) -> TrainerConfig:
    """Enable the coordinated VL40 options on the fully resolved VLM recipe.

    Args:
        config: Trainer configuration after the last CLI override.

    Returns:
        A new configuration preserving the workload and unrelated replacement rules.
    """
    _validate_recipe(config)
    rules = list(config.plan_overrides)
    if config.training.enable_vl40_optimization:
        rules = _enable_expert_exchange(rules)
    for replacement in _vlm_replacements():
        if not any(rule.to_dict() == replacement.to_dict() for rule in rules):
            rules.append(replacement)
    config = replace(config, plan_overrides=rules, ops={**config.ops, "rms_norm": "torch_npu"})
    if not config.training.enable_vl40_optimization:
        return config
    overrides = dict(getattr(config.model, "config_overrides", None) or {})
    overrides.update(hp_layer_fsdp=True, hp_vl40_fast_path=True)
    optimizer = config.optimizer.target.replace(coalesce_adamw=True, scale_local_gradients_in_bf16=True)
    return replace(
        config,
        model=config.model.replace(config_overrides=overrides),
        fsdp_config=replace(config.fsdp_config, comm_fusion_modules=["root"], comm_fusion_zero_copy=True),
        optimizer=replace(config.optimizer, target=optimizer),
        training=replace(config.training, coalesce_grad_scaling=True, manual_gc=True, gc_steps=100),
    )


def _validate_layout(config: Any, mesh: Any) -> None:
    if config.model_type != "qwen3_5_moe" or getattr(config, "hp_layer_fsdp", False) is not True:
        raise ValueError("hp_vl40_fast_path requires the Qwen3.5 MoE VLM with hp_layer_fsdp")
    if mesh is None or (
        mesh.tp_size,
        mesh.cp_size,
        mesh.pp_size,
        mesh.ep_size,
        mesh.dp_shard_size,
        mesh.edp_shard_size,
        mesh.dp_replicate_size,
    ) != (1, 1, 1, 8, 8, 1, 1):
        raise ValueError("VL40 requires TP/CP/PP 1, EP8, DP shard 8, EDP shard 1 and no replication")
    text = config.text_config
    if (
        text.num_hidden_layers,
        text.hidden_size,
        text.num_experts,
        text.num_experts_per_tok,
        text.moe_intermediate_size,
        text.linear_key_head_dim,
        text.linear_value_head_dim,
        text.linear_num_key_heads,
        text.linear_num_value_heads,
        text.linear_conv_kernel_dim,
        config.vision_config.depth,
        config.vision_config.hidden_size,
        config.vision_config.num_heads,
    ) != (40, 2048, 256, 8, 512, 128, 128, 16, 32, 4, 27, 1152, 16) or text.hidden_act != "silu":
        raise ValueError("Unsupported VL40 decoder, expert or vision geometry")


def configure_vlm_training(model: torch.nn.Module, mesh: Any) -> None:
    """Select native fast paths after sharding, before any optimizer or forward executes."""
    _validate_layout(model.config, mesh)
    device = next(model.parameters()).device
    # The offline code generator builds a meta-only topology without process groups.
    if device.type == "meta":
        return
    if not dist.is_initialized() or dist.get_world_size() != 8 or device.type != "npu":
        raise ValueError("VL40 requires a distributed eight-NPU job")

    # These components and the HF vision adapter are optional during registry discovery.
    from hyper_parallel.components.modules.attention.gated_delta_net.gated_delta_net import (
        GatedDeltaNetModule,
    )
    from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import (
        EPGroupedExperts,
    )
    from hyper_parallel.models.qwen3_5.components.vision_parallel import (
        SingleImageAttention,
    )

    decoder = model.model.language_model.layers
    blocks = model.model.visual.blocks
    for layer in (*decoder, *blocks):
        state = get_hsdp_state(layer)
        if (state is None or state.param_group is None
                or set(map(id, state.hsdp_params)) != set(map(id, state.param_group.hsdp_params))):
            raise ValueError("VL40 requires a fused FSDP group for each dense layer")
        state.param_group.enable_static_layout()

    tables = {}
    for index, block in enumerate(blocks):
        if not isinstance(block.attn, SingleImageAttention):
            raise TypeError("Missing single-image replacement")
        block.attn.tables = tables
        block.attn.first_block = index == 0

    layers = []
    for layer in decoder:
        experts = layer.mlp.experts
        if not isinstance(experts, EPGroupedExperts):
            raise TypeError("Missing EPGroupedExperts replacement")
        experts.enable_backward_overlap()
        if isinstance(getattr(layer, "linear_attn", None), GatedDeltaNetModule):
            layers.append(layer.linear_attn)
    if len(layers) != 30:
        raise ValueError("Expected 30 local GatedDeltaNet layers")
    GatedDeltaNetModule.prepare_training_graphs(layers, range(128, 1025, 128))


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
    plan = [unit for unit in shared_first_fsdp_plan(model) if unit.role not in ("patch_embed", "merger")]
    if getattr(getattr(model, "config", None), "hp_layer_fsdp", False) is not True:
        return plan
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
