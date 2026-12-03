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


"""Restore authoritative non-persistent Llama rotary buffers after meta materialization."""
from functools import partial
from typing import Any

import torch
from torch import nn
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from hyper_parallel.models.materialization import MaterializationContext, register_rebuildable_buffer


def _rope_buffer(context: MaterializationContext, *, config: Any, buffer_name: str) -> torch.Tensor:
    """Rebuild through the authoritative CPU constructor, preserving its FP32 convention."""
    del context
    with torch.device("cpu"):
        reference = LlamaRotaryEmbedding(config, device=torch.device("cpu"))
    return reference.get_buffer(buffer_name).detach().clone()


def register_llama_materialization(model: nn.Module) -> None:
    """Declare only the derived rotary state omitted from the released checkpoint.

    Args:
        model: Complete source model whose parameter ownership is preserved."""
    for module in model.modules():
        if not isinstance(module, LlamaRotaryEmbedding):
            continue
        for name in ("inv_freq", "original_inv_freq"):
            register_rebuildable_buffer(
                module,
                name,
                factory=partial(_rope_buffer, config=module.config, buffer_name=name),
            )
