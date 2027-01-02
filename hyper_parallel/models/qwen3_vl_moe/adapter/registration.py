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
"""Qwen3-VL-MoE architecture identity and distributed capabilities."""

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.whole_media import bind_whole_media, qwen_media_spec
from hyper_parallel.models.fsdp_plan import transformer_fsdp_plan
from hyper_parallel.models.qwen3_vl_moe.adapter.policies.sharding import (
    build_parameter_sharding_rules,
)
from hyper_parallel.models.registry import register_model_adapter


def _load_context_parallel():
    """Return the family's CP-wrapper module."""
    from hyper_parallel.models.qwen3_vl_moe.adapter.distributed import (  # pylint: disable=C0415
        context_parallel,
    )
    return context_parallel


def _load_expert_parallel():
    """Return the family's EP-factory module."""
    from hyper_parallel.models.qwen3_vl_moe.adapter.distributed import (  # pylint: disable=C0415
        expert_parallel,
    )
    return expert_parallel


QWEN3_VL_MOE_ADAPTER_SPEC = ModelAdapterSpec(
    lego=bind_whole_media,
    encoder_parallel=qwen_media_spec,
    fsdp_plan=transformer_fsdp_plan,
    architecture="Qwen3VLMoeForConditionalGeneration",
    model_type="qwen3_vl_moe",
    context_parallel=_load_context_parallel,
    expert_parallel=_load_expert_parallel,
    sharding_rules=build_parameter_sharding_rules,
)

register_model_adapter(QWEN3_VL_MOE_ADAPTER_SPEC)
