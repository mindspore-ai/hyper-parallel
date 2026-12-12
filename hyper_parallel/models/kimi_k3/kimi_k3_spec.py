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

from collections.abc import Callable, Mapping
from typing import Any

from torch import Tensor, nn

from hyper_parallel.components.checkpoint.weight_conversion import revert_weight_conversion
from hyper_parallel.components.modules import (
    CausalLMHead,
    KimiDeltaAttention,
    MLP,
)
from hyper_parallel.components.modules.linear.linear import FP32OutputLinear
from hyper_parallel.components.modules.vision.spatial_patch_projection import SpatialPatchProjection
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.distributed.tensor_parallel.param_role import ParamRole
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.kimi_k3.components.gated_mla import KimiMultiLatentAttention
from hyper_parallel.models.kimi_k3.components.latent_moe import KimiLatentMoE
from hyper_parallel.models.kimi_k3.components.rms_norm import KimiRMSNorm
from hyper_parallel.models.kimi_k3.components.vision import TemporalVisionTransformer
from hyper_parallel.models.kimi_k3.source_compat import prepare_model_import
from hyper_parallel.models.registry import register_custom_model
from hyper_parallel.models.replacement import ModuleReplacementRequest, module_replacement


def build_parameter_sharding_rules() -> list[tuple[list[str], Any]]:
    """Return KDA parameter roles not covered by generic naming rules."""
    return [
        (["block_sparse_moe.gate"], ParamRole.MOE_GATE),
        (["A_log", "dt_bias"], ParamRole.REPLICATED),
        (["q_conv1d", "k_conv1d", "v_conv1d"], ParamRole.COLWISE),
        (["q_a_proj", "kv_a_proj_with_mqa"], ParamRole.REPLICATED),
        (["f_a_proj", "g_a_proj"], ParamRole.REPLICATED),
        (["f_b_proj", "b_proj", "g_proj", "g_b_proj"], ParamRole.COLWISE),
        (["vision_tower.", "mm_projector."], ParamRole.REPLICATED),
    ]


def get_model_sharding(*, model: nn.Module, context: Any) -> dict[str, ModuleShardingSpec]:
    """Keep the source AttnRes scoring weights replicated at their owning leaves."""
    del context
    projection_names = {"self_attention_res_proj", "mlp_res_proj", "output_attn_res_proj"}
    return {
        name: ModuleShardingSpec(
            params={"weight": {}}, in_src={}, in_dst={}, out_src={}, out_dst={}, is_boundary=False,
        )
        for name, module in model.named_modules()
        if name.rsplit(".", 1)[-1] in projection_names and isinstance(module, nn.Linear)
    }


def get_fsdp_prefetch_group(module_fqn: str) -> str:
    """Keep optional image execution out of the decoder's prefetch chain."""
    if module_fqn.startswith("vision_tower.") or module_fqn == "mm_projector":
        return "vision"
    # Nested units start backward after their parent, so prefetch across sibling layers only.
    if module_fqn.endswith(".block_sparse_moe"):
        return "moe"
    if module_fqn.endswith(".experts"):
        return "experts"
    return "decoder"


@module_replacement
def replace_with_fp32_row_output(
    *, module: nn.Module, module_fqn: str, context: Mapping[str, Any],
    family: Callable[..., nn.Module], projection: str, options: Mapping[str, Any],
) -> nn.Module:
    """Adopt the selected family before replacing its bias-free row projection."""
    member = family(module=module, module_fqn=module_fqn, context=context, **options)
    member.set_submodule(projection, FP32OutputLinear(module=member.get_submodule(projection)))
    return member


def _row_output_request(
    match: tuple[str, ...], family: Callable[..., nn.Module], projection: str,
    enabled: bool, **options: Any,
) -> ModuleReplacementRequest:
    """Add the precision selection to an existing K3 family declaration."""
    if enabled:
        return ModuleReplacementRequest(
            match=match, target=replace_with_fp32_row_output,
            kwargs={"family": family, "projection": projection, "options": options},
        )
    return ModuleReplacementRequest(match=match, target=family, kwargs=options)


def get_replacement_rules(*, model: nn.Module, context: Mapping[str, Any]) -> tuple[ModuleReplacementRequest, ...]:
    """Retain independent source matrices, latent MoE routing and attention-residual composition."""
    config = model.config.text_config
    prefix = "language_model.model"
    if config.hidden_act != "situ" or not config.mla_use_output_gate:
        raise ValueError("K3 declarations require the released SiTU and output-gated MLA structure")
    fp32_row_parallel = getattr(model.config, "fp32_row_parallel", False)
    if not isinstance(fp32_row_parallel, bool):
        raise TypeError("Kimi K3 fp32_row_parallel must be a boolean")
    fp32_row_parallel = fp32_row_parallel and context.get("tp_size", 1) > 1
    if context.get("tp_size", 1) > 1 and not context.get("sequence_parallel", False):
        raise ValueError("Kimi K3 requires sequence parallelism with TP")
    rules = [
        ModuleReplacementRequest(
            match=(
                prefix + ".norm",
                prefix + ".output_attn_res_norm",
                prefix + ".layers.*.input_layernorm",
                prefix + ".layers.*.post_attention_layernorm",
                prefix + ".layers.*.self_attention_res_norm",
                prefix + ".layers.*.mlp_res_norm",
            ),
            target=KimiRMSNorm,
        ),
        _row_output_request((prefix + ".layers.*.mlp",), MLP, "down_proj", fp32_row_parallel),
        _row_output_request(
            (prefix + ".layers.*.block_sparse_moe",), KimiLatentMoE, "shared_experts.down_proj",
            fp32_row_parallel and getattr(config, "num_shared_experts", None) is not None,
        ),
        ModuleReplacementRequest(match=("vision_tower",), target=TemporalVisionTransformer),
        ModuleReplacementRequest(match=("mm_projector",), target=SpatialPatchProjection),
        ModuleReplacementRequest(match=("language_model.lm_head",), target=CausalLMHead),
    ]
    for is_linear, target, options in (
        (
            True,
            KimiDeltaAttention,
            {"backend": "ascendc", "conv_backend": "ascendc", "ulysses_degree": None},
        ),
        (
            False,
            KimiMultiLatentAttention,
            {},
        ),
    ):
        names = tuple(
            f"{prefix}.layers.{index}.self_attn"
            for index in range(config.num_hidden_layers)
            if bool(config.is_kda_layer(index)) == is_linear
        )
        if names:
            rules.append(_row_output_request(names, target, "o_proj", fp32_row_parallel, **options))
    return tuple(rules)


def get_fsdp_wrap_modules(model: nn.Module) -> tuple[str, ...]:
    """Expose visual blocks and projector as units separate from the language decoder."""
    return tuple(f"vision_tower.encoder.blocks.{index}" for index in range(len(model.vision_tower.encoder.blocks))) + (
        "mm_projector",
    )


def get_fsdp_excluded_subtrees(model: nn.Module) -> tuple[str, ...]:
    """Exclude the visual architecture from language decoder discovery."""
    del model
    return ("vision_tower", "mm_projector")


def export_checkpoint(
    model: nn.Module, state_dict: dict[str, Tensor], save_original_format: bool | None,
) -> tuple[dict[str, Tensor], bool | None]:
    """Restore source parameter layouts for K3 models initialized without HF weights."""
    if save_original_format is False or getattr(model, "_hp_used_replacement_weight_conversions", None):
        return state_dict, save_original_format
    transforms = []
    for name in getattr(model, "_hp_replaced_module_fqns", ()):
        make_transforms = getattr(model.get_submodule(name), "make_transforms", None)
        if callable(make_transforms):
            for transform in make_transforms():
                transform.scope_prefix = name
                transforms.append(transform)
    if not transforms:
        return state_dict, save_original_format
    original = getattr(model, "_weight_conversions", None)
    try:
        model._weight_conversions = transforms  # pylint: disable=protected-access
        return revert_weight_conversion(model, state_dict), False
    finally:
        model._weight_conversions = original  # pylint: disable=protected-access


MODEL_SPEC = ModelAdapterSpec(
    architecture="KimiK3ForConditionalGeneration",
    model_type="kimi_k3",
    source_import=prepare_model_import,
    checkpoint_export=export_checkpoint,
    replacements=get_replacement_rules,
    sharding_rules=build_parameter_sharding_rules,
    sharding=get_model_sharding,
    fsdp_prefetch_group=get_fsdp_prefetch_group,
    fsdp_wrap_modules=get_fsdp_wrap_modules,
    fsdp_excluded_subtrees=get_fsdp_excluded_subtrees,
)
register_custom_model(
    "KimiK3ForConditionalGeneration", "hyper_parallel.models.kimi_k3.modeling_kimi_k3", "KimiK3ModelFactory"
)
