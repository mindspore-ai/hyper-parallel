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
"""Restore native random initialization after ordinary meta/FSDP materialization."""

import torch
from torch import nn

from hyper_parallel.models.wall_wm.modeling.wan_dit import RMSNorm
from hyper_parallel.models.wall_wm.modeling.wan_text_encoder import T5LayerNorm, init_weights
from hyper_parallel.models.wall_wm.modeling.wan_vae import AttentionBlock, RMS_norm
from hyper_parallel.models.wall_wm.modeling.wan_video import _at_copy_linear, _at_copy_norm
from hyper_parallel.models.wall_wm.utils.initialization import copy_parameter_, full_parameter


def _reset_parameters(module: nn.Module) -> None:
    """Initialize constructor-owned parameters through their native distributions."""
    reset = getattr(module, "reset_parameters", None)
    if callable(reset):
        reset()
        return
    for name, parameter in module.named_parameters(recurse=False):
        if name in ("modulation", "modulation_view"):
            nn.init.normal_(parameter, std=parameter.shape[-1] ** -0.5)
        elif isinstance(module, (RMSNorm, T5LayerNorm, RMS_norm)):
            if name == "bias":
                nn.init.zeros_(parameter)
            else:
                nn.init.ones_(parameter)
        elif name == "emb_pos":
            nn.init.zeros_(parameter)
        else:
            raise ValueError(f"No native initializer for {type(module).__name__}.{name}")


@torch.no_grad()
def initialize_materialized_weights(model: nn.Module) -> None:
    """Initialize shards, then replay native coupled copies one parameter at a time.

    Args:
        model: WALL-WM graph whose meta parameters have real local storage.
    """
    if any(parameter.is_meta for parameter in model.parameters()):
        raise ValueError("Materialize WALL-WM parameters before initialize_weights()")
    for module in model.modules():
        _reset_parameters(module)
    if model.pipe.text_encoder is not None:
        model.pipe.text_encoder.apply(init_weights)
    for module in model.modules():
        if isinstance(module, AttentionBlock):
            nn.init.zeros_(module.proj.weight)
        reset_lora = getattr(module, "reset_lora_parameters", None)
        if callable(reset_lora):
            for adapter in module.lora_A:
                reset_lora(adapter, init_lora_weights=True)

    pipe = model.pipe
    if pipe.init_action_from_dit:
        pipe._init_action_transformer_from_dit()
    if pipe.init_cross_attn_q_from_dit:
        pipe._init_cross_attn_q_from_dit()
    if pipe.zero_init_cross_attn_o:
        pipe._zero_init_cross_attn_o()
    if pipe.zero_init_action_output:
        pipe._zero_init_action_output()
    for block in pipe.dit.blocks:
        if not hasattr(block, "view_attn"):
            continue
        for name in ("q", "k", "v", "o"):
            _at_copy_linear(getattr(block.view_attn, name), getattr(block.self_attn, name))
        for name in ("norm_q", "norm_k"):
            _at_copy_norm(getattr(block.view_attn, name), getattr(block.self_attn, name))
        copy_parameter_(block.modulation_view, full_parameter(block.modulation)[:, :3, :])
        nn.init.zeros_(block.view_projector.weight)
        nn.init.zeros_(block.view_projector.bias)
