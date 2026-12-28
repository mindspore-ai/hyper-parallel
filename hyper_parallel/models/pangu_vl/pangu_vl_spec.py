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
"""Lazy registration for the native PanGu model."""

from hyper_parallel.components.modules.engram.engram import engram_sharding
from hyper_parallel.components.modules.module_family import collect_family_modules
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import register_custom_model, register_model_adapter


def model_sharding(*, model, context) -> dict[str, ModuleShardingSpec]:
    """Keep non-family parameters replicated before FSDP, leaving EP to GroupedExperts."""
    if any(context.axis_sizes.get(axis, 1) > 1 for axis in ("tp", "pp")):
        raise ValueError("PanGu VL requires TP=PP=1")
    owned = {id(p) for boundary in collect_family_modules(model)
             if boundary.info.resolved.sharding is not None for p in boundary.module.parameters()}
    layouts = {}
    for index, layer in enumerate(model.layers):
        if layer.memory is not None:
            name = f"layers.{index}.memory"
            owned.update(id(p) for p in layer.memory.parameters())
            layouts[name] = engram_sharding(module=layer.memory, module_fqn=name, member=None, context=context)
    params = {name: {} for name, p in model.named_parameters() if id(p) not in owned}
    layouts[""] = ModuleShardingSpec(params=params, in_src={}, in_dst={}, out_src={}, out_dst={}, is_boundary=False)
    return layouts


MODEL_SPEC = ModelAdapterSpec(architecture="PanguVLForConditionalGeneration", model_type="pangu_vl",
                              sharding=model_sharding)
register_custom_model(MODEL_SPEC.architecture, f"{__package__}.modeling_pangu_vl", MODEL_SPEC.architecture)
register_model_adapter(MODEL_SPEC)
