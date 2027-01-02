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
"""Qwen3-Omni model identity and distributed capabilities."""

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.fsdp_plan import shared_first_fsdp_plan
from hyper_parallel.models.registry import register_custom_model, register_model_adapter


def _load_materialization(model):
    """Register the family's derived positional-buffer rebuilds on ``model``."""

    from hyper_parallel.models.qwen3_omni.materialization import (  # pylint: disable=C0415
        register_omni_derived_buffer_materialization,
    )
    register_omni_derived_buffer_materialization(model)


def _load_sharding_rules():
    """Return the family's planner naming-rule overrides (lazy provider)."""

    from hyper_parallel.models.qwen3_omni.sharding import (  # pylint: disable=C0415
        build_parameter_sharding_rules,
    )
    return build_parameter_sharding_rules()


def _load_encoder_parallel_spec():
    """Load the visual sharding and execution contract on demand."""

    from hyper_parallel.models.qwen3_omni.sharding import (  # pylint: disable=C0415
        get_qwen3_omni_encoder_parallel_spec,
    )
    return get_qwen3_omni_encoder_parallel_spec()


def _bind_lego(model):
    """Load the stage factory only when LEGO is enabled."""
    from hyper_parallel.models.qwen3_omni.lego_adapter import bind_lego  # pylint: disable=import-outside-toplevel

    return bind_lego(model)


MODEL_SPEC = ModelAdapterSpec(
    lego=_bind_lego,
    fsdp_plan=shared_first_fsdp_plan,
    architecture="Qwen3OmniMoeForConditionalGeneration",
    model_type="qwen3_omni_moe",
    materialization=_load_materialization,
    sharding_rules=_load_sharding_rules,
    encoder_parallel=_load_encoder_parallel_spec,
)

register_model_adapter(MODEL_SPEC)
register_custom_model(
    "Qwen3OmniMoeForConditionalGeneration",
    "hyper_parallel.models.qwen3_omni.qwen3_omni_modeling",
    "Qwen3OmniMoeForConditionalGeneration",
)


__all__ = ["MODEL_SPEC"]
