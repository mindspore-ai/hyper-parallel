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

import torch

from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.materialization import register_rebuildable_buffer
from hyper_parallel.models.registry import register_model_adapter


def build_parameter_sharding_rules() -> list[tuple[list[str], Any]]:
    """Return model-specific parameter roles for tensor parallelism."""
    # The distributed package loads optional device dependencies; defer it until planning.
    from hyper_parallel.distributed.tensor_parallel.param_role import (  # pylint: disable=import-outside-toplevel
        ParamRole,
    )

    return [
        (["q_a_proj", "kv_a_proj_with_mqa", "linear_qkv"], ParamRole.REPLICATED),
        (["q_b_proj", "kv_b_proj"], ParamRole.COLWISE),
    ]


def _register_rotary(model: Any) -> None:
    """Keep RoPE frequencies outside storage replaced by meta materialization.

    Compute the CPU source without registering a temporary buffer: Codegen's
    init_empty_weights context can redirect even CPU module buffers to meta.
    """
    # Keep optional HF model imports out of registration discovery.
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS  # pylint: disable=import-outside-toplevel
    from transformers.models.deepseek_v3.modeling_deepseek_v3 import (  # pylint: disable=import-outside-toplevel
        DeepseekV3RotaryEmbedding,
    )

    for module in model.modules():
        if not isinstance(module, DeepseekV3RotaryEmbedding):
            continue
        if getattr(module, "_hp_rebuildable_buffer_specs", None):
            continue
        rope_type = module.config.rope_parameters["rope_type"]
        initializer = (DeepseekV3RotaryEmbedding.compute_default_rope_parameters
                       if rope_type == "default" else ROPE_INIT_FUNCTIONS[rope_type])
        with torch.device("cpu"):
            frequency, _ = initializer(module.config, device=torch.device("cpu"))
        for name, _ in module.named_buffers(recurse=False):
            register_rebuildable_buffer(module, name, value=frequency, persistent=False)


MODEL_SPEC = ModelAdapterSpec(
    architecture="DeepseekV3ForCausalLM", model_type="deepseek_v3",
    materialization=_register_rotary,
    sharding_rules=build_parameter_sharding_rules,
)
register_model_adapter(MODEL_SPEC)

DEEPSEEK_V2_ADAPTER_SPEC = ModelAdapterSpec(
    architecture="DeepseekV2ForCausalLM", model_type="deepseek_v2",
    sharding_rules=build_parameter_sharding_rules,
)
register_model_adapter(DEEPSEEK_V2_ADAPTER_SPEC)

__all__ = ["MODEL_SPEC", "DEEPSEEK_V2_ADAPTER_SPEC"]
