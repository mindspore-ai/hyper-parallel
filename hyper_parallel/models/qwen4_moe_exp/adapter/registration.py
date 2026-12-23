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

import torch
from torch import nn

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.fsdp_plan import shared_first_fsdp_plan
from hyper_parallel.models.materialization import register_rebuildable_buffer
from hyper_parallel.models.qwen3_5.components.checkpoint_export import export_text_checkpoint
from hyper_parallel.models.registry import register_model_adapter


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
