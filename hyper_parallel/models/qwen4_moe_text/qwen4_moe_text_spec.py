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
"""Qwen4Moe text model registration and shared QSA/GR integration."""

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import register_custom_model
from hyper_parallel.models.qwen4_exp_text.qwen4_exp_text_spec import (
    configure_activation_checkpointing, get_fsdp_wrap_modules, get_replacement_rules,
    model_sharding, register_materialization,
)

MODEL_SPEC = ModelAdapterSpec(
    architecture="Qwen4MoeForCausalLM", model_type="qwen4_moe_text",
    replacements=get_replacement_rules, sharding=model_sharding,
    activation_checkpointing=configure_activation_checkpointing,
    materialization=register_materialization,
    fsdp_wrap_modules=get_fsdp_wrap_modules,
)
register_custom_model(
    "Qwen4MoeForCausalLM", "hyper_parallel.models.qwen4_moe_text.modeling_qwen4_moe_text", "Qwen4MoeForCausalLM",
)
