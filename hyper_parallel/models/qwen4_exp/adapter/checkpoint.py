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
"""Model-scoped Qwen4 Exp conversion between fused HF rows and grouped GDN rows."""

from __future__ import annotations

from torch import Tensor
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

from hyper_parallel.components.checkpoint import InterleaveQKV

_GDN_WEIGHTS = ("linear_attn.in_proj_qkv.weight", "linear_attn.conv1d.weight")


def _group_rows(config: hf.Qwen4ExpTextConfig) -> InterleaveQKV:
    groups = config.linear_num_value_heads // config.linear_num_key_heads
    return InterleaveQKV(config.linear_num_key_heads, 1, config.linear_key_head_dim,
                         groups * config.linear_value_head_dim, source_is_fused=True)


def convert_gdn_state(
    state: dict[str, Tensor], config: hf.Qwen4ExpTextConfig, *, to_hf: bool = False,
) -> dict[str, Tensor]:
    """Convert full, unsharded GDN weights or gradients without modifying the input.

    Args:
        state: Named checkpoint tensors or gradients in a single layout.
        config: Text configuration defining the projection and convolution rows.
        to_hf: Restore the contiguous Q, K and V sections when true.
    """
    op = _group_rows(config)
    if to_hf:
        op = op.reverse_op
    result = state.copy()
    for name, tensor in state.items():
        if name.endswith(_GDN_WEIGHTS) and tensor is not None:
            result.update(op.convert({name: tensor}, [name], [name]))
    return result
