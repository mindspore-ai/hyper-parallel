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
"""Model-owned compatibility for the former packed dense and vision MLP state."""

from typing import Any

from transformers.conversion_mapping import register_checkpoint_conversion_mapping
from transformers.core_model_loading import Chunk

from hyper_parallel.components.checkpoint.weight_conversion import WeightConverter, WeightRenaming


def build_openpangu_checkpoint_mapping() -> list[Any]:
    """Split packed gate/up rows, retaining reversible weight and bias mappings.

    Only direct ``mlp.linear_fc*`` parameters are matched. MoE shared experts,
    routed experts and unrelated visual projections retain their own layouts.
    Native gate/up/down checkpoints pass through without conversion.
    """
    mapping = [WeightConverter(
        source_patterns=f"mlp.linear_fc1.{suffix}",
        target_patterns=[f"mlp.gate_proj.{suffix}", f"mlp.up_proj.{suffix}"],
        operations=[Chunk(dim=0)],
    ) for suffix in ("weight", "bias")]
    mapping.append(WeightRenaming(r"mlp\.linear_fc2\.", "mlp.down_proj."))
    return mapping


def register_openpangu_checkpoint_mapping() -> None:
    """Expose legacy weight conversion to native HF and HyperParallel loading."""
    mapping = build_openpangu_checkpoint_mapping()
    for identity in ("openpangu_v2_vl_moe", "openpangu_v2_vl_text", "openpangu_v2_vl_vision",
                     "OpenPanguV2ForCausalLM", "OpenPanguV2VL", "OpenPanguVisionTransformerPretrainedModel"):
        register_checkpoint_conversion_mapping(identity, mapping, overwrite=True)
    for identity in ("OpenPanguV2Model", "OpenPanguV2VLModel"):
        register_checkpoint_conversion_mapping(identity, [], overwrite=True)
