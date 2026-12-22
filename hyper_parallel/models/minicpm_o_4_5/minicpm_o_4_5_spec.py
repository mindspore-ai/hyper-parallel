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
"""MiniCPM-o 4.5 model identity and distributed capabilities."""

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import register_custom_model, register_model_adapter


def _load_materialization(model):
    """Register the family's derived positional/rotary-buffer rebuilds on ``model``."""
    from hyper_parallel.models.minicpm_o_4_5.materialization import (  # pylint: disable=C0415
        register_minicpm_o_buffer_materialization,
    )
    register_minicpm_o_buffer_materialization(model)


def _load_fsdp_wrap_modules(model):
    """Declare additional FSDP units outside the automatic decoder discovery.

    The text decoder, vision encoder, and audio encoder each expose a
    gradient-checkpointing container with repeated layer children, which the
    generic discovery already selects. The remaining modality parameters
    (patch embedding, resampler, audio projections) stay on the root FSDP unit
    and are gathered by its own forward hook, so no extra unit is required.
    """
    del model
    return ()


def _load_encoder_parallel_spec():
    """Declare the planner-isolated modality subtrees.

    The planner consumes only ``isolated_subtrees``: the vision/audio
    periphery gets an explicit whole-subtree all-Replicate layout. The
    encoder-parallel runtime is not implemented for this family; enabling
    that trainer feature fails fast.
    """
    from hyper_parallel.models.minicpm_o_4_5.sharding import (  # pylint: disable=C0415
        get_minicpm_o_encoder_parallel_spec,
    )
    return get_minicpm_o_encoder_parallel_spec()


MODEL_SPEC = ModelAdapterSpec(
    architecture="MiniCPMO",
    model_type="minicpmo",
    materialization=_load_materialization,
    fsdp_wrap_modules=_load_fsdp_wrap_modules,
    encoder_parallel=_load_encoder_parallel_spec,
)

register_model_adapter(MODEL_SPEC)
register_custom_model(
    "MiniCPMO",
    "hyper_parallel.models.minicpm_o_4_5.modeling.modeling_minicpmo",
    "MiniCPMO",
)


__all__ = ["MODEL_SPEC"]
