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
"""Lazy model registration and parameter sharding contracts for deepseek_v3."""

from typing import Any

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan
from hyper_parallel.models.registry import register_model_adapter


def build_parameter_sharding_rules() -> list[tuple[list[str], Any]]:
    """Declare MLA parameter roles for the HF-native attention path."""
    # The distributed package loads optional device dependencies; defer it until planning.
    from hyper_parallel.distributed.tensor_parallel.param_role import (  # pylint: disable=import-outside-toplevel
        ParamRole,
    )

    return [
        (["q_a_proj", "kv_a_proj_with_mqa"], ParamRole.REPLICATED),
        (["q_b_proj", "kv_b_proj"], ParamRole.COLWISE),
    ]


MODEL_SPEC = ModelAdapterSpec(
    fsdp_plan=transformer_fsdp_plan,
    architecture="DeepseekV3ForCausalLM",
    model_type="deepseek_v3",
    sharding_rules=build_parameter_sharding_rules,
)
register_model_adapter(MODEL_SPEC)

# V2 shares V3's MLA projection names but keeps its own HF model identity.
register_model_adapter(ModelAdapterSpec(
    fsdp_plan=transformer_fsdp_plan,
    architecture="DeepseekV2ForCausalLM",
    model_type="deepseek_v2",
    sharding_rules=build_parameter_sharding_rules,
))


__all__ = ["MODEL_SPEC"]
