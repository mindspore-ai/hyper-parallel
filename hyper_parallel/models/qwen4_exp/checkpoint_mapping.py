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
"""Model-scoped Qwen4 Exp conversion between fused HF rows and grouped GDN rows.

Upstream: https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/
qwen4_exp/modeling_qwen4_exp.py
Reference Transformers: 5.24.1 (checkpoint/precision); repository compatibility: 5.19.0.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from torch import Tensor
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

from hyper_parallel.components.checkpoint import InterleaveQKV
from hyper_parallel.components.checkpoint.weight_conversion import (
    WeightConverter,
    WeightRenaming,
)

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


class Qwen4ExpCheckpointMixin:
    """Share instance-local converters across HF and HyperParallel checkpoint entry points."""

    def get_hf_weight_conversions(self) -> list[WeightConverter | WeightRenaming]:
        """Build fresh converters without changing the upstream model's global registry."""
        text = getattr(self.config, "text_config", self.config)
        # HF skips automatic rules for custom classes. Keep its expert and n-gram shard mappings.
        rules = get_checkpoint_conversion_mapping(text.model_type)
        if "linear_attention" in text.layer_types:
            rules.extend(WeightConverter(source_patterns=name, target_patterns=name, operations=[_group_rows(text)])
                         for name in _GDN_WEIGHTS)
        if text is not self.config:
            for rule in rules:
                rule.scope_prefix = "language_model"
                rule.base_model_prefix = self.base_model_prefix
        return rules

    def post_init(self) -> None:
        """Enable HF-format export even for models trained from scratch."""
        super().post_init()
        # HyperParallel reads instance mappings only for custom layouts. Keep the class-level
        # config_class for HF from_pretrained, but opt this instance out of native HF inference.
        self.config_class = None
        self._weight_conversions = self.get_hf_weight_conversions()

    @classmethod
    def _load_pretrained_model(cls, model: Any, state_dict: Any, checkpoint_files: Any, load_config: Any,
                               expected_keys: list[str] | None = None) -> tuple:
        mapping = [*model.get_hf_weight_conversions(), *(load_config.weight_mapping or ())]
        return super()._load_pretrained_model(
            model, state_dict, checkpoint_files, replace(load_config, weight_mapping=mapping), expected_keys
        )
