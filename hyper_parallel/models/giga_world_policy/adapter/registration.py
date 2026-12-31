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
"""Lazy adapter discovery for GigaWorld-Policy."""

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import register_custom_model, register_model_adapter
from hyper_parallel.models.giga_world_policy.adapter.fsdp import (
    fsdp_execution_order,
    fsdp_excluded_subtrees,
    fsdp_wrap_modules,
)


def _dit_provider():
    """Load native GWP dependencies only when a GWP model is constructed."""
    from hyper_parallel.models.giga_world_policy.adapter.provider import (  # pylint: disable=import-outside-toplevel
        GigaWorldPolicyModelProvider,
    )
    return GigaWorldPolicyModelProvider


register_custom_model(
    "GigaWorldPolicyForActionTraining",
    "hyper_parallel.models.giga_world_policy.modeling_giga_world_policy",
    "GigaWorldPolicyForActionTraining",
)
MODEL_ADAPTER_SPEC = ModelAdapterSpec(
    architecture="GigaWorldPolicyForActionTraining",
    model_type="giga_world_policy",
    dit=_dit_provider,
    fsdp_wrap_modules=fsdp_wrap_modules,
    fsdp_excluded_subtrees=fsdp_excluded_subtrees,
    fsdp_execution_order=fsdp_execution_order,
)
register_model_adapter(MODEL_ADAPTER_SPEC)
