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
"""Lazy registration and training contracts for the multimodal model."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules import GatedDeltaNet
from hyper_parallel.components.modules.module_family import (
    FamilyShardingContext,
    collect_family_modules,
)
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.materialization import register_rebuildable_buffer
from hyper_parallel.models.registry import register_custom_model, register_model_adapter
from hyper_parallel.models.replacement import ModuleReplacementRequest
from hyper_parallel.models.validation_spec import ModelValidationSpec

from .layout import native_parallel
from .sequence import sequence_context


def _validation() -> ModelValidationSpec:
    # The pinned HF reference is optional during model discovery.
    from .validation import get_validation_spec  # pylint: disable=import-outside-toplevel

    return get_validation_spec()


def _replacements(*, model: nn.Module, context: Mapping[str, Any]) -> tuple[ModuleReplacementRequest, ...]:
    """Resolve the GDN family for each job, including registry-based construction."""
    del context
    if "linear_attention" not in model.config.text_config.layer_types:
        return ()
    return (ModuleReplacementRequest(
        match=("model.language_model.layers.*.linear_attn",),
        target=GatedDeltaNet, kwargs={"backend": "eager", "ulysses_degree": None},
    ),)


def _materialization(model: nn.Module) -> None:
    """Restore deterministic rotary buffers without touching persistent n-gram state."""
    # HyperAutoModel can attach the job mesh after the HF constructor returns.
    if model.model.language_model.cp is None:
        cp = sequence_context(getattr(model, "_hp_module_build_context", None))
        model.model.language_model.cp = cp
        if hasattr(model, "mtp"):
            model.mtp.cp = cp
    for module in model.modules():
        if type(module).__name__ in ("Qwen4ExpTextRotaryEmbedding", "Qwen4ExpVisionRotaryEmbedding"):
            with torch.device("cpu"):
                reference = type(module)(module.config)
            for name, value in reference.named_buffers(recurse=False):
                register_rebuildable_buffer(module, name, value=value, persistent=False)


def _sharding(*, model: nn.Module, context: FamilyShardingContext) -> dict[str, ModuleShardingSpec]:
    """Keep all parameters outside expert, attention and PLE boundaries replicated on CP."""
    if any(context.axis_sizes.get(axis, 1) > 1 for axis in ("tp", "pp")):
        raise ValueError("Qwen4 Exp training requires TP=PP=1")
    owned = {id(parameter) for entry in collect_family_modules(model)
             if entry.info.resolved.sharding is not None for parameter in entry.module.parameters()}
    for request in native_parallel(model=model, context=context):
        for name in request.match:
            owned.update(id(parameter) for parameter in model.get_submodule(name).parameters())
    params = {name: {} for name, parameter in model.named_parameters() if id(parameter) not in owned}
    return {"": ModuleShardingSpec(params=params, in_src={}, in_dst={}, out_src={}, out_dst={}, is_boundary=False)}


MODEL_SPEC = ModelAdapterSpec(
    architecture="Qwen4ExpForConditionalGeneration",
    model_type="qwen4_exp",
    replacements=_replacements,
    native_parallel=native_parallel,
    sharding=_sharding,
    materialization=_materialization,
    validation=_validation,
)
register_model_adapter(MODEL_SPEC)
register_custom_model(MODEL_SPEC.architecture, "hyper_parallel.models.qwen4_exp.adapter.vlm",
                      MODEL_SPEC.architecture)
