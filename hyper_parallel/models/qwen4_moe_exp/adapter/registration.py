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
"""Native Qwen4-MoE text and vision-language integration."""

from collections.abc import Callable

import torch
from torch import nn

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.whole_media import bind_whole_media, qwen_media_spec
from hyper_parallel.models.fsdp_plan import shared_first_fsdp_plan
from hyper_parallel.models.materialization import register_rebuildable_buffer
from hyper_parallel.models.qwen3_5.checkpoint_mapping import export_text_checkpoint
from hyper_parallel.models.registry import register_model_adapter


def get_model_factory() -> Callable[..., nn.Module]:
    """Resolve the local factory when building a Qwen4 recipe with its optional Transformers dependency."""
    from hyper_parallel.models.qwen4_moe_exp.modeling_qwen4_moe import build_model  # pylint: disable=C0415

    return build_model


def _vlm_sharding(*, model: nn.Module, context) -> dict:
    """Replicate projections whose packed rows have no contiguous TP split.

    The vocabulary keeps its TP layout. Routed experts use the recipe's
    GroupedExperts transport. The shared branch consumes complete local tokens.
    """
    from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec  # pylint: disable=C0415

    if context.axis_sizes.get("tp", 1) == 1:
        return {}
    replicas = {
        "linear_attn", "self_attn", "ple", "attn_hyper_connection", "mlp_hyper_connection",
        "hyper_connection_mixer", "shared_expert", "shared_expert_gate",
    }
    return {
        name: ModuleShardingSpec(
            params={key: {} for key, _ in module.named_parameters()},
            in_src={}, in_dst={}, out_src={}, out_dst={}, is_boundary=False,
        )
        for name, module in model.named_modules()
        if name.startswith("model.language_model.") and name.rsplit(".", 1)[-1] in replicas
    }


def _register_rotary_buffers(model: nn.Module) -> None:
    """Recreate derived frequencies on CPU even when construction runs on meta."""
    for module in model.modules():
        if type(module).__name__ not in {"Qwen4MoeTextRotaryEmbedding", "Qwen4MoeVisionRotaryEmbedding"}:
            continue
        with torch.device("cpu"):
            reference = type(module)(module.config)
        for name, value in reference.named_buffers(recurse=False):
            register_rebuildable_buffer(
                module, name, value=value.to(dtype=getattr(module, name).dtype), persistent=False,
            )


register_model_adapter(ModelAdapterSpec(
    lego=bind_whole_media,
    sharding=_vlm_sharding,
    encoder_parallel=qwen_media_spec,
    fsdp_plan=shared_first_fsdp_plan,
    architecture="Qwen4MoeForConditionalGeneration",
    model_type="qwen4_moe",
    materialization=_register_rotary_buffers,
))
register_model_adapter(ModelAdapterSpec(
    fsdp_plan=shared_first_fsdp_plan,
    architecture="Qwen4MoeForCausalLM",
    model_type="qwen4_moe_text",
    materialization=_register_rotary_buffers,
    checkpoint_export=export_text_checkpoint,
))
