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
"""Lazy registration and training contracts for the shared text and multimodal decoder."""

from functools import partial

import torch
from torch import nn

from hyper_parallel.components.modules.attention.qwen_sparse_attention.qsa_indexer import QSAIndexer
from hyper_parallel.components.modules.module_family import (
    FamilyShardingContext,
    collect_family_modules,
)
from hyper_parallel.core.activation_memory.wrapper import CheckpointExcludeWrapper, CheckpointWrapper
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderParallelAdapterSpec
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.lego.routed_vision import bind_routed_vision
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.fsdp_plan import shared_first_fsdp_plan
from hyper_parallel.models.materialization import register_rebuildable_buffer
from hyper_parallel.models.registry import register_custom_model, register_model_adapter

from .components.layout import native_parallel, shared_expert_layout
from .components.sequence import sequence_context


def _encoder_parallel() -> EncoderParallelAdapterSpec:
    """Load visual execution only when requested by the planner or trainer."""
    from .components.encoder_parallel import get_encoder_parallel_spec  # pylint: disable=import-outside-toplevel

    return get_encoder_parallel_spec()


def _materialization(model: nn.Module) -> None:
    """Restore deterministic rotary buffers without touching persistent n-gram state."""
    # Registry construction attaches the mesh after the HF constructor returns.
    text = getattr(model.model, "language_model", model.model)
    context = getattr(model, "_hp_module_build_context", None)
    if context and context.get("loss_parallel") and context.get("tp_size", 1) > 1:
        model.loss_mesh = context["mesh"].device_mesh["tp"]
        model.loss_function = model.sharded_loss
    if context and context.get("sequence_parallel") and context.get("tp_size", 1) > 1:
        text.sp = sequence_context(context, axis="tp")
        layers = list(text.layers)
        if hasattr(model, "mtp"):
            model.mtp.sp = text.sp
            layers.extend(model.mtp.layers)
        for layer in layers:
            for name in ("self_attn", "ple"):
                module = getattr(layer, name, None)
                if module is not None:
                    module.sp = text.sp
    if text.cp is None:
        text.cp = sequence_context(context)
        if hasattr(model, "mtp"):
            model.mtp.cp = text.cp
    _restore_rotary_buffers(model)


def _restore_rotary_buffers(model: nn.Module) -> None:
    """Recreate rotary buffers on CPU for subsequent materialization."""
    for module in model.modules():
        if type(module).__name__ in ("Qwen4ExpTextRotaryEmbedding", "Qwen4ExpVisionRotaryEmbedding"):
            with torch.device("cpu"):
                reference = type(module)(module.config)
            for name, value in reference.named_buffers(recurse=False):
                register_rebuildable_buffer(module, name, value=value, persistent=False)


def _owned_parameters(model: nn.Module, context: FamilyShardingContext) -> set[int]:
    """Collect parameters already handled by family or native sharding."""
    owned = {id(parameter) for entry in collect_family_modules(model)
             if entry.info.resolved.sharding is not None for parameter in entry.module.parameters()}
    for request in native_parallel(model=model, context=context):
        for name in request.match:
            owned.update(id(parameter) for parameter in model.get_submodule(name).parameters())
    return owned


def _replica_layouts(model: nn.Module, owned: set[int], tp: int) -> dict[str, ModuleShardingSpec]:
    """Assign the remaining parameters to replicated leaves."""
    layouts = {}
    params = {name: {} for name, parameter in model.named_parameters() if id(parameter) not in owned}
    # A root layout would hide the vocabulary templates. Only own individual replica leaves under TP.
    replicas = {"": params} if tp == 1 else {}
    if tp > 1:
        for name, axes in params.items():
            parent, _, leaf = name.rpartition(".")
            replicas.setdefault(parent, {})[leaf] = axes
    for name, values in replicas.items():
        layouts[name] = ModuleShardingSpec(
            params=values, in_src={}, in_dst={}, out_src={}, out_dst={}, is_boundary=False,
        )
    return layouts


def _sharding(*, model: nn.Module, context: FamilyShardingContext) -> dict[str, ModuleShardingSpec]:
    """Delegate grouped heads and vocabulary boundaries and retain explicit replicas elsewhere."""
    tp = context.axis_sizes.get("tp", 1)
    if context.axis_sizes.get("pp", 1) > 1:
        raise ValueError("Qwen4 Exp training requires PP=1")
    owned = _owned_parameters(model, context)
    embedding = "model.language_model.embed_tokens" if hasattr(model.model, "language_model") else "model.embed_tokens"
    layouts = {}
    if tp > 1:
        for name, module in model.named_modules():
            # TP-extended EP already splits tokens at the enclosing MoE boundary. In that case the
            # shared expert stays replicated on TP, without a second reduction across different tokens.
            if name.endswith(".mlp.shared_expert") and context.axis_sizes.get("ep", 1) == 1:
                if module.intermediate_size % tp:
                    raise ValueError("Shared expert intermediate size must be divisible by TP")
                layouts[name] = shared_expert_layout(context.axis_sizes.get("cp", 1), context.sequence_parallel)
            elif name == embedding and context.sequence_parallel:
                # Visual replacement and PLE token preparation use global positions before CP/SP slicing.
                layouts[name] = ModuleShardingSpec(
                    params={"weight": {"tp": Shard(0)}},
                    in_src={"input": {"tp": Replicate()}}, in_dst={"input": {"tp": Replicate()}},
                    out_src={"output": {"tp": Partial()}}, out_dst={"output": {"tp": Replicate()}},
                )
            elif name not in (embedding, "lm_head"):
                continue
            owned.update(id(parameter) for parameter in module.parameters())
    layouts.update(_replica_layouts(model, owned, tp))
    return layouts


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
    architecture="Qwen4ExpForConditionalGeneration",
    model_type="qwen4_exp",
    fsdp_plan=shared_first_fsdp_plan,
    native_parallel=native_parallel,
    lego=partial(bind_routed_vision, module_paths=("model.visual",)),
    encoder_parallel=_encoder_parallel,
    sharding=_sharding,
    materialization=_materialization,
)

TEXT_SPEC = ModelAdapterSpec(
    architecture="Qwen4ExpForCausalLM",
    model_type="qwen4_exp_text",
    fsdp_plan=shared_first_fsdp_plan,
    native_parallel=native_parallel,
    sharding=_sharding,
    materialization=_materialization,
    activation_checkpointing=configure_activation_checkpointing,
)

# The two HF heads share the normalized family key. Register the canonical family first.
for _spec in (MODEL_SPEC, TEXT_SPEC):
    register_model_adapter(_spec)
    register_custom_model(_spec.architecture, "hyper_parallel.models.qwen4_exp.modeling_qwen4_exp", _spec.architecture)
