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
"""Qwen4Exp source boundaries and pooled sparse attention defaults."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules import GatedDeltaNet, GatedResidual, QwenSparseAttention
from hyper_parallel.components.modules.attention.qwen_sparse_attention.qsa_indexer import QSAIndexer
from hyper_parallel.core.activation_memory.wrapper import CheckpointExcludeWrapper, CheckpointWrapper
from hyper_parallel.components.modules.module_family import FamilyShardingContext, collect_family_modules
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import register_custom_model
from hyper_parallel.models.replacement import ModuleReplacementRequest
from hyper_parallel.models.materialization import register_rebuildable_buffer


def register_materialization(model: nn.Module) -> None:
    """Restore deterministic RoPE state after meta initialization."""
    for module in model.modules():
        if type(module).__name__ not in ("Qwen4ExpTextRotaryEmbedding", "Qwen4TextRotaryEmbedding",
                                         "Qwen4MoeTextRotaryEmbedding"):
            continue
        with torch.device("cpu"):
            reference = type(module)(module.config)
        for name, value in reference.named_buffers(recurse=False):
            register_rebuildable_buffer(module, name, value=value, persistent=False)


def _uses_standard_tp(name: str, module: nn.Module) -> bool:
    """Keep non-text and fused expert layouts outside the dense TP templates."""
    if "visual" in name.split("."):
        return False
    leaf = name.rsplit(".", 1)[-1]
    if leaf in ("embed_tokens", "lm_head"):
        return True
    return leaf == "mlp" and all(hasattr(module, field) for field in ("gate_proj", "up_proj", "down_proj"))


def _validate_parallel_config(model: nn.Module, context: FamilyShardingContext) -> None:
    """Reject model-wide parallel combinations not covered by the component layouts."""
    if any(context.axis_sizes.get(axis, 1) != 1 for axis in ("ep", "pp")):
        raise ValueError("Pooled sparse training requires EP=PP=1")
    config = getattr(model.config, "text_config", model.config)
    recurrent = "linear_attention" in getattr(config, "layer_types", ())
    ple = any(name.endswith(".ple") for name, _ in model.named_modules())
    if context.axis_sizes.get("tp", 1) > 1 and (recurrent or ple):
        raise ValueError("Mixed Qwen recurrent/PLE training currently requires TP=1")
    if context.axis_sizes.get("cp", 1) > 1:
        if recurrent and getattr(config, "linear_attention_backend", None) is None:
            raise ValueError("CP requires an explicit linear_attention_backend and the common GDN member")
        if ple and config.model_type not in ("qwen4_text", "qwen4_moe_text"):
            raise ValueError("PLE CP is currently integrated for the formal Qwen4 text models")
        if getattr(config, "output_router_logits", False):
            raise ValueError("Sparse CP has not integrated global MoE load-balancing statistics")


def model_sharding(*, model: nn.Module, context: FamilyShardingContext) -> dict[str, ModuleShardingSpec]:
    """Reuse standard TP templates for embeddings/MLPs/LM head; retain full GR and expert tensors."""
    _validate_parallel_config(model, context)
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
    del context
    config = getattr(model.config, "text_config", model.config)
    coefficient = getattr(config, "indexer_loss_coeff", getattr(model.config, "indexer_loss_coeff", 0.0))
    rules = (
        ModuleReplacementRequest(match=("model.layers.*.self_attn",), target=QwenSparseAttention,
                                 kwargs={"indexer_loss_coeff": coefficient}),
        ModuleReplacementRequest(
            match=("model.layers.*.attn_hyper_connection", "model.layers.*.mlp_hyper_connection",
                   "model.hyper_connection_mixer"), target=GatedResidual,
            kwargs={"backend": getattr(config, "gated_residual_backend", "eager")}),
    )
    backend = getattr(config, "linear_attention_backend", None)
    if backend is not None:
        rules += (ModuleReplacementRequest(match=("model.layers.*.linear_attn",), target=GatedDeltaNet,
                  kwargs={"backend": backend, "ulysses_degree": None}),)
    if any(name.endswith(".ple") for name, _ in model.named_modules()) and config.model_type == "qwen4_moe_text":
        # Formal Qwen4 classes are an optional Transformers dependency.
        from hyper_parallel.models.qwen4_moe_text.modeling_qwen4_moe_text import (  # pylint: disable=import-outside-toplevel
            build_qwen4_ple,
        )
        rules += (ModuleReplacementRequest(match=("model.layers.*.ple",), target=build_qwen4_ple),)
    return rules


def get_fsdp_wrap_modules(model: nn.Module) -> tuple[str, ...]:
    """Gather the final mixer as one unit before it reads child projection weights."""
    # Generic decoder discovery would wrap its child Linears separately, but the
    # functional GR forward does not call those child forwards to trigger unsharding.
    if getattr(getattr(model, "model", None), "hyper_connection_mixer", None) is None:
        return ()
    return ("model.hyper_connection_mixer",)


def configure_activation_checkpointing(model: nn.Module) -> None:
    """Retain only discrete indexer routes inside actual checkpointed subtrees."""
    def configure(module: nn.Module, checkpointed: bool = False) -> None:
        if isinstance(module, CheckpointExcludeWrapper):
            return
        checkpointed = checkpointed or isinstance(module, CheckpointWrapper)
        if checkpointed and isinstance(module, QSAIndexer):
            module.enable_selection_exclude()
        for child in module.children():
            configure(child, checkpointed)

    configure(model)


MODEL_SPEC = ModelAdapterSpec(
    architecture="Qwen4ExpForCausalLM", model_type="qwen4_exp_text",
    replacements=get_replacement_rules, sharding=model_sharding,
    activation_checkpointing=configure_activation_checkpointing,
    materialization=register_materialization,
    fsdp_wrap_modules=get_fsdp_wrap_modules,
)
register_custom_model(
    "Qwen4ExpForCausalLM", "hyper_parallel.models.qwen4_exp_text.modeling_qwen4_exp_text", "Qwen4ExpForCausalLM"
)
