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
"""Initialize Flash-Next replacement parameters and rebuild derived RoPE buffers."""

from collections.abc import Callable, Mapping
from functools import wraps
from typing import Any

import torch
from torch import nn
from transformers import initialization as hf_init
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextRotaryEmbedding,
    Qwen4ExpVisionRotaryEmbedding,
)

from hyper_parallel.components.modules import GatedDeltaNetModule
from hyper_parallel.core.dtensor.dtensor import DTensor, distribute_tensor
from hyper_parallel.models.materialization import register_rebuildable_buffer
from hyper_parallel.models.replacement import method_replacement


@method_replacement
def initialize_parallel_gdn(
    *, module: nn.Module, method_fqn: str, original_method: Callable, context: Mapping[str, Any],
) -> Callable:
    """Keep HF initialization for native modules and initialize replaced GDN state."""
    del module, method_fqn, context

    @wraps(original_method)
    def initialize(module: nn.Module) -> None:
        if not isinstance(module, GatedDeltaNetModule):
            original_method(module)
            return
        hf_init.ones_(module.dt_bias)
        a_log = module.A_log
        values = torch.empty(module.num_v_heads, device=a_log.device, dtype=a_log.dtype).uniform_(0.01, 16).log_()
        if isinstance(a_log, DTensor):
            values = distribute_tensor(values, a_log.device_mesh, a_log.placements)
        hf_init.copy_(a_log, values)

    return initialize


def register_rotary_buffers(model: nn.Module) -> None:
    """Record deterministic RoPE state outside the checkpoint-owned N-gram buffers."""
    for module in model.modules():
        if isinstance(module, (Qwen4ExpTextRotaryEmbedding, Qwen4ExpVisionRotaryEmbedding)):
            with torch.device("cpu"):
                reference = type(module)(module.config)
            for name, value in reference.named_buffers(recurse=False):
                register_rebuildable_buffer(module, name, value=value)
