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
"""Released Qwen4 checkpoint layouts for directly constructed training modules."""

from __future__ import annotations

from typing import Any

import torch
from transformers.conversion_mapping import register_checkpoint_conversion_mapping
from transformers.core_model_loading import Concatenate, WeightConverter

from hyper_parallel.components.checkpoint import InterleaveQKV
from hyper_parallel.components.checkpoint.weight_conversion import ConversionOps


class GDNCheckpointLayout(ConversionOps):
    """Resolve the released GDN head dimensions from the checkpoint configuration."""

    def __init__(self, reverse: bool = False) -> None:
        """Select import or export without storing job-local head counts."""
        self.reverse = reverse

    def convert(
        self,
        input_dict: dict[str, torch.Tensor | list[torch.Tensor]],
        source_patterns: list[str],
        target_patterns: list[str],
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Convert concatenated Q/K/V rows to per-key-head groups, or back.

        Args:
            input_dict: Source tensors keyed by their checkpoint patterns.
            source_patterns: Source checkpoint parameter patterns.
            target_patterns: Destination checkpoint parameter patterns.
        """
        config = kwargs["config"].get_text_config()
        operation = InterleaveQKV(
            config.linear_num_key_heads,
            1,
            config.linear_key_head_dim,
            config.linear_num_value_heads // config.linear_num_key_heads * config.linear_value_head_dim,
            source_is_fused=True,
        )
        if self.reverse:
            operation = operation.reverse_op
        return operation.convert(input_dict, source_patterns, target_patterns)

    @property
    def reverse_op(self) -> GDNCheckpointLayout:
        """Return the matching layout conversion for checkpoint export."""
        return GDNCheckpointLayout(not self.reverse)


def register_checkpoint_mapping() -> None:
    """Register source mappings once, independently of recipe replacement."""
    conversions = [
        WeightConverter(
            source_patterns="ngram_embedding.shard_*.weight",
            target_patterns="ngram_embedding.weight",
            operations=[Concatenate(dim=0, num_shards_attribute="split_ngram_parts")],
            force_cpu=True,
        )
    ]
    conversions.extend(
        WeightConverter(
            source_patterns=f"linear_attn.{name}.weight",
            target_patterns=f"linear_attn.{name}.weight",
            operations=[GDNCheckpointLayout()],
        )
        for name in ("in_proj_qkv", "conv1d")
    )
    register_checkpoint_conversion_mapping("Qwen4ExpForTraining", conversions)
