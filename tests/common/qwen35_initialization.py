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
"""Small Qwen text models and a sentinel for unwritten parameter storage."""

from contextlib import AbstractContextManager
from unittest.mock import patch

import torch
from transformers import Qwen3_5MoeTextConfig, Qwen3_5TextConfig

from hyper_parallel.models._transformers import model_builder
from hyper_parallel.models._transformers.model_builder import _move_model_to_device


def text_config(moe: bool = False) -> Qwen3_5TextConfig | Qwen3_5MoeTextConfig:
    """Keep linear and full attention in a small two-layer Qwen model.

    Args:
        moe: Select the sparse expert architecture.
    """
    expert_options = {
        "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64, "num_experts": 4, "num_experts_per_tok": 2,
    } if moe else {}
    config = (Qwen3_5MoeTextConfig if moe else Qwen3_5TextConfig)(
        vocab_size=128, hidden_size=128, intermediate_size=256, num_hidden_layers=2, initializer_range=0.017,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, tie_word_embeddings=False,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"], use_cache=False, attn_implementation="eager",
        rope_parameters={"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.5,
                         "mrope_section": [6, 1, 1]}, **expert_options,
    )
    config.architectures = ["Qwen3_5MoeForCausalLM" if moe else "Qwen3_5ForCausalLM"]
    return config


def poison_storage() -> AbstractContextManager:
    """Fill new shards with NaNs immediately before initialization, leaving adopted weights intact."""
    def _poison(model: torch.nn.Module, is_meta_device: bool, device: torch.device) -> torch.nn.Module:
        """Poison newly allocated storage before model initialization."""
        model = _move_model_to_device(model, is_meta_device, device)
        if is_meta_device:
            with torch.no_grad():
                for parameter in model.parameters():
                    local = parameter.to_local() if hasattr(parameter, "to_local") else parameter
                    local.fill_(float("nan"))
        return model

    return patch.object(model_builder, "_move_model_to_device", _poison)
