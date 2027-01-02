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
"""Register DeepSeek-V3 and DeepSeek-V2."""

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan
from hyper_parallel.models.registry import register_model_adapter


MODEL_SPEC = ModelAdapterSpec(
    fsdp_plan=transformer_fsdp_plan,
    architecture="DeepseekV3ForCausalLM",
    model_type="deepseek_v3",
)

register_model_adapter(MODEL_SPEC)
register_model_adapter(ModelAdapterSpec(
    fsdp_plan=transformer_fsdp_plan,
    architecture="DeepseekV2ForCausalLM",
    model_type="deepseek_v2",
))


__all__ = ["MODEL_SPEC"]
