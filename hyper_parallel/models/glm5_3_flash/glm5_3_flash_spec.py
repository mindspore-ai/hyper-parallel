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
"""Glm5Next source boundaries and pooled sparse attention defaults."""

from collections.abc import Mapping
from typing import Any

from torch import nn

from hyper_parallel.components.modules import KPoolSparseAttention
from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_indexer import KPoolIndexer
from hyper_parallel.core.activation_memory.wrapper import CheckpointExcludeWrapper, CheckpointWrapper
from hyper_parallel.components.modules.attention.kimi_delta_attention.kimi_delta_attention_family import (
    kda_sharding, validate_kda_family,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.parallel_layout import linear_attention_local_spec
from hyper_parallel.components.modules.module_family import (
    FamilyShardingContext, ModuleFamily, VariantRule, build_family, collect_family_modules, register_module_family,
)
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
from hyper_parallel.models.replacement import ModuleReplacementRequest, module_replacement


def _validate_glm_kda_family(*, config: Any, module: nn.Module | None, context: Any, member: Any) -> None:
    """Limit this source adapter to the validated model topology."""
    if module is None or not hasattr(module, "forget_gate"):
        raise ValueError("GLM KDA replacement requires the original GLM linear-attention module")
    if member.arguments.get("ulysses_degree") is not None:
        raise ValueError("GLM KDA currently supports pure Ulysses only")
    if member.axis_sizes["tp"] != 1:
        raise ValueError("GLM KDA currently requires TP=1")
    validate_kda_family(config=config, module=module, context=context, member=member)


@module_replacement
def GlmKimiDeltaAttention(  # pylint: disable=invalid-name
    *, module: nn.Module, module_fqn: str = "", context: Any = None, mesh: Any = None, backend: str = "eager",
    ulysses_degree: None = None,
) -> nn.Module:
    """Select a GLM source adapter; reuse the common KDA family layout and CP hooks."""
    return build_family(GlmKimiDeltaAttention, module=module, module_fqn=module_fqn,
                        context=context, mesh=mesh, backend=backend, ulysses_degree=ulysses_degree)


register_module_family(ModuleFamily(
    name="glm_kimi_delta_attention", baseline=GlmKimiDeltaAttention,
    variants={"local": "hyper_parallel.models.glm5_3_flash.modeling_glm5_3_flash.GlmKimiDeltaAttentionModule",
              "cp": "hyper_parallel.models.glm5_3_flash.modeling_glm5_3_flash.CPGlmKimiDeltaAttentionModule"},
    default_variant="local", parallel_axis="cp", variant_rules=(VariantRule({"parallel": True}, "cp"),),
    sharding=kda_sharding, validate=_validate_glm_kda_family, parallel_spec=linear_attention_local_spec,
))


def _uses_standard_tp(name: str, module: nn.Module) -> bool:
    """Keep non-text and fused expert layouts outside the dense TP templates."""
    if "visual" in name.split("."):
        return False
    leaf = name.rsplit(".", 1)[-1]
    if leaf in ("embed_tokens", "lm_head"):
        return True
    return leaf == "mlp" and all(hasattr(module, field) for field in ("gate_proj", "up_proj", "down_proj"))


def _validate_model_parallelism(config: Any, axis_sizes: Mapping[str, int]) -> None:
    """Reject whole-model features that attention replacement cannot supply."""
    if any(axis_sizes.get(axis, 1) != 1 for axis in ("ep", "pp")):
        raise ValueError("Pooled sparse training requires EP=PP=1")
    recurrent = "linear_attention" in getattr(config, "layer_types", ())
    if recurrent and axis_sizes.get("tp", 1) > 1:
        raise ValueError("Mixed GLM KDA currently requires TP=1")
    if recurrent and axis_sizes.get("cp", 1) > 1 and getattr(config, "linear_attention_backend", None) is None:
        raise ValueError("GLM CP requires an explicit linear_attention_backend and the common KDA member")
    if axis_sizes.get("cp", 1) > 1 and getattr(config, "output_router_logits", False):
        raise ValueError("Sparse CP has not integrated global MoE load-balancing statistics")


def _uses_pluggable_vision(model: nn.Module) -> bool:
    """Return True when ``model`` mounted the pluggable SigLIP2 vision subsystem."""
    inner = getattr(model, "model", model)
    return bool(getattr(inner, "_uses_pluggable_vision", False))


def model_sharding(*, model: nn.Module, context: FamilyShardingContext) -> dict[str, ModuleShardingSpec]:
    """Reuse standard TP templates for embeddings/MLPs/LM head; retain full GR and expert tensors."""
    config = getattr(model.config, "text_config", model.config)
    if _uses_pluggable_vision(model):
        validate_fsdp_only_parallelism(context.axis_sizes, context_name="Glm5Next SigLIP2 VLM")
    else:
        _validate_model_parallelism(config, context.axis_sizes)
    # Keep GR/mHC and native fused expert tensors replicated. In particular,
    # contiguous Shard of a fused expert gate/up weight would separate its two halves.
    owned = {id(parameter) for boundary in collect_family_modules(model)
             if boundary.info.resolved.sharding is not None for parameter in boundary.module.parameters()}
    if context.axis_sizes.get("tp", 1) > 1:
        for name, module in model.named_modules():
            if _uses_standard_tp(name, module):
                owned.update(id(parameter) for parameter in module.parameters())
    params = {name: {} for name, parameter in model.named_parameters() if id(parameter) not in owned}
    return _replica_layouts(params, context.axis_sizes.get("tp", 1) > 1)


def _replica_layouts(params: dict, tensor_parallel: bool) -> dict[str, ModuleShardingSpec]:
    """Separate retained replicas from the standard TP template boundaries."""
    if not tensor_parallel:
        return {"": ModuleShardingSpec(params=params, in_src={}, in_dst={}, out_src={}, out_dst={}, is_boundary=False)}
    # A root-owned layout must cover its whole subtree. Give only retained replica
    # leaves an owner, so the existing planner can own embedding/MLP/LM-head boundaries.
    leaves = {}
    for name, placements in params.items():
        parent, _, leaf = name.rpartition(".")
        leaves.setdefault(parent, {})[leaf] = placements
    return {name: ModuleShardingSpec(params=values, in_src={}, in_dst={}, out_src={}, out_dst={}, is_boundary=False)
            for name, values in leaves.items()}


def get_replacement_rules(*, model: nn.Module, context: Mapping[str, Any]) -> tuple[ModuleReplacementRequest, ...]:
    """Select the attention family once; mesh binding chooses its CP member."""
    # The optional HF model package is resolved only after constructing this architecture.
    from transformers.models.glm5_next.modeling_glm5_next import (  # pylint: disable=import-outside-toplevel
        Glm5NextTextAttention, Glm5NextTextLinearAttention,
    )

    del context
    config = getattr(model.config, "text_config", model.config)
    coefficient = getattr(config, "indexer_loss_coeff", getattr(model.config, "indexer_loss_coeff", 0.0))
    rules = (ModuleReplacementRequest(match=("model.language_model.layers.*.self_attn",), target=KPoolSparseAttention,
                                     module_type=Glm5NextTextAttention,
                                     kwargs={"indexer_loss_coeff": coefficient}),)
    backend = getattr(config, "linear_attention_backend", None)
    if backend is not None:
        rules += (ModuleReplacementRequest(match=("model.language_model.layers.*.self_attn",),
                  target=GlmKimiDeltaAttention, module_type=Glm5NextTextLinearAttention,
                  kwargs={"backend": backend}),)
    return rules


def get_fsdp_wrap_modules(model: nn.Module) -> tuple[str, ...]:
    """Expose disjoint visual FSDP units when pluggable SigLIP2 vision is active."""
    if not _uses_pluggable_vision(model):
        return ()
    return get_vision_fsdp_wrap_modules(model, "model.visual")


def get_fsdp_excluded_subtrees(model: nn.Module) -> tuple[str, ...]:
    """Exclude pluggable vision from generic HF decoder discovery."""
    if not _uses_pluggable_vision(model):
        return ()
    return get_vision_fsdp_excluded_subtrees(model, "model.visual")


def get_fsdp_execution_order(model: nn.Module, module_fqns: tuple[str, ...]) -> tuple[str, ...]:
    """Order pluggable visual FSDP child units ahead of text layers."""
    if not _uses_pluggable_vision(model):
        return tuple(module_fqns)
    return order_vision_first_fsdp_units(model, module_fqns, prefix="model.visual")


def get_freeze_groups(model: nn.Module) -> dict[str, tuple[str, ...]]:
    """Expose independent ``vision``, ``projector``, and ``language`` freeze groups."""
    return get_default_vlm_freeze_groups(
        model,
        vision_prefix="model.visual",
        language_prefixes=("model.language_model", "lm_head"),
    )


def _load_encoder_parallel_spec() -> Any:
    """Return the cross-DP Encoder-DP balance spec for pluggable SigLIP2 vision."""
    return build_siglip2_encoder_parallel_spec(prefix="model.visual")


def configure_activation_checkpointing(model: nn.Module) -> None:
    """Retain discrete indexer routes and align checkpoint replay on pluggable vision blocks."""
    def configure(module: nn.Module, checkpointed: bool = False) -> None:
        if isinstance(module, CheckpointExcludeWrapper):
            return
        checkpointed = checkpointed or isinstance(module, CheckpointWrapper)
        if checkpointed and isinstance(module, KPoolIndexer):
            module.enable_selection_exclude()
        for child in module.children():
            configure(child, checkpointed)

    configure(model)
    configure_vision_activation_checkpointing(model, "model.visual")


MODEL_SPEC = ModelAdapterSpec(
    architecture="Glm5NextForConditionalGeneration",
    model_type="glm5_next",
    replacements=get_replacement_rules,
    sharding=model_sharding,
    fsdp_wrap_modules=get_fsdp_wrap_modules,
    fsdp_excluded_subtrees=get_fsdp_excluded_subtrees,
    fsdp_execution_order=get_fsdp_execution_order,
    activation_checkpointing=configure_activation_checkpointing,
    encoder_parallel=_load_encoder_parallel_spec,
    freeze_groups=get_freeze_groups,
)
register_custom_model(
    "Glm5NextForConditionalGeneration", "hyper_parallel.models.glm5_3_flash.modeling_glm5_3_flash",
    "Glm5NextForConditionalGeneration",
)
