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
"""Pangu construction, model identities and optional model parallel declarations.

``MODEL_SPEC`` supplies the primary family identity for HP discovery. The build
entry calls ``register_pangu_models`` to register both custom model classes and
the text identity. Parameter-role declarations describe packed projections and
residual-stream state; other providers use generic model discovery.
HP owns meshes, resolved layouts, parameter sharding and distributed checkpoint
state. This module neither creates process groups nor binds communication.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import register_custom_model, register_model_adapter
from hyper_parallel.models.validation_spec import DataValidationSpec, ModelValidationSpec, ParameterProbeSpec


def build_parameter_sharding_rules() -> list[tuple[list[str] | str, Any]]:
    """Declare latent, head, packed-MLP and residual-stream parameter ownership."""
    # Keep Torch-dependent planner imports out of metadata-only family discovery.
    from hyper_parallel.distributed.tensor_parallel.param_role import ParamRole  # pylint: disable=C0415

    return [
        (["attn_mhc_pre_module", "mlp_mhc_pre_module", "merge_mhc_module", "eh_proj"], ParamRole.REPLICATED),
        (["self_attention.linear_qkv", "index_linear_k", "index_k_layernorm"], ParamRole.REPLICATED),
        (["q_b_proj", "kv_b_proj", "linear_qb", "linear_kvb", "index_linear_qb", "linear_merge_weight"],
         ParamRole.COLWISE),
        ("linear_fc1.weight", ParamRole.FUSED_GATE_UP),
        ("linear_fc1.bias", ParamRole.COLWISE),
        (["linear_fc2", "linear_proj"], ParamRole.ROWWISE),
    ]


def build_model_sharding(*, model: Any, context: Any) -> dict[str, Any]:
    """Load model-owned layouts only when planning a constructed model."""
    return import_module(".sharding", __package__).build_model_sharding(model=model, context=context)


def build_vl_validation_spec() -> ModelValidationSpec:
    """Require video inputs and observable updates through the visual pathway."""
    visual_parameters = (
        "model.visual.patch_embed.proj.weight",
        "model.visual.blocks.*.attn.linear_qkv.weight",
        "model.visual.vision_projection.fc1.weight",
    )
    return ModelValidationSpec(
        parameter_probes=tuple(ParameterProbeSpec(match=pattern, compare="exact_hash", stages=(
            "model_before", "main_grad_before_clip", "main_after_optimizer", "model_after_copy_back",
        ))
                               for pattern in (*visual_parameters, "lm_head.weight")),
        data=DataValidationSpec(
            required_forward_fields=("input_ids", "labels", "pixel_values_videos", "video_grid_thw"),
            modality_fields=("pixel_values_videos", "video_grid_thw"),
            modality_parameter_patterns=visual_parameters,
            labels_are_shifted=False,
        ),
        metadata={"scope": "functional video training; numerical parity and multi-card support are not certified"},
    )


MODEL_SPEC = ModelAdapterSpec(architecture="OpenPanguV2VL", model_type="openpangu_v2_vl_moe",
                              sharding_rules=build_parameter_sharding_rules, sharding=build_model_sharding,
                              validation=build_vl_validation_spec)

MODEL_PARALLEL_SPECS = (
    MODEL_SPEC,
    ModelAdapterSpec(architecture="OpenPanguV2ForCausalLM", model_type="openpangu_v2_vl_text",
                     sharding_rules=build_parameter_sharding_rules, sharding=build_model_sharding),
)


def register_pangu_models() -> None:
    """Register lazy model paths and declarations from the model build entry.

    Importing this file does not register models or import algorithm modules.
    Call before resolving custom model classes or the text model identity.
    Repeating the same registration is supported by the HP registry.
    """
    register_custom_model(
        "OpenPanguV2VL",
        "hyper_parallel.models.openpangu_v2_vl_moe.modeling_openpangu_vl",
        "OpenPanguV2VL",
    )
    register_custom_model(
        "OpenPanguV2ForCausalLM",
        "hyper_parallel.models.openpangu_v2_vl_moe.modeling_openpangu_v2",
        "OpenPanguV2ForCausalLM",
    )
    for spec in MODEL_PARALLEL_SPECS:
        register_model_adapter(spec)


def build_openpangu_v2(config: dict[str, Any], **kwargs: Any) -> Any:
    """Build the text model through the current HyperAutoModel construction contract.

    Args:
        config: Inline text architecture fields; checkpoint weights are not loaded.
        **kwargs: Trainer-owned HyperAutoModel construction options, including
            distributed_setup, model_init_dtype, torch_dtype and activation_checkpoint.

    Returns:
        The registered text model after the standard framework build stages.
    """
    register_pangu_models()
    # Model-family discovery imports this spec before the model runtime is needed.
    config_type = import_module(".configuration_openpangu_v2vl", __package__).OpenPanguV2VLTextConfig
    model_config = config_type.from_dict(config)
    model_config.architectures = ["OpenPanguV2ForCausalLM"]
    kwargs.setdefault("attn_implementation", "eager")
    kwargs.setdefault("torch_dtype", "bfloat16")
    factory = import_module("hyper_parallel.models._transformers").HyperAutoModelForCausalLM
    return factory.from_config(model_config, **kwargs)


def build_openpangu_vl(config: dict[str, Any], **kwargs: Any) -> Any:
    """Build the video-language model through the standard HyperAutoModel pipeline.

    Args:
        config: Inline architecture fields containing text_config and vision_config.
        **kwargs: Trainer-owned HyperAutoModel construction options, including
            distributed_setup, model_init_dtype, torch_dtype and activation policies.

    Returns:
        The registered multimodal model after normal framework build stages.
    """
    register_pangu_models()
    config_type = import_module(".configuration_openpangu_v2vl", __package__).OpenPanguV2VLConfig
    model_config = config_type.from_dict(config)
    model_config.architectures = ["OpenPanguV2VL"]
    kwargs.setdefault("attn_implementation", "eager")
    kwargs.setdefault("torch_dtype", "bfloat16")
    factory = import_module("hyper_parallel.models._transformers").HyperAutoModelForCausalLM
    return factory.from_config(model_config, **kwargs)
