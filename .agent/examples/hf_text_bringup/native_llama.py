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
"""Opt-in native-boundary Llama construction for local offline training."""
from typing import Any
from torch import nn
from hf_text_bringup.build_model import build_hf_causal_lm
from hyper_parallel.models.llama.adapter.native_training import configure_native_training


def build_model(
    config_path: str,
    *,
    save_attention_layers: int = 2,
    rematerialize_up: bool = True,
    rotary_layout: bool = True,
    retain_up_layers: int = 0,
    **kwargs: Any
) -> nn.Module:
    """Build the complete HF model, then configure optional activation storage.

    Args:
        config_path: Local directory containing the released model configuration and weights."""
    model = build_hf_causal_lm(config_path, **kwargs)
    return configure_native_training(
        model,
        attention_cache_regions=save_attention_layers,
        rematerialize_up=rematerialize_up,
        rotary_layout=rotary_layout,
        retain_up_layers=retain_up_layers,
    )
