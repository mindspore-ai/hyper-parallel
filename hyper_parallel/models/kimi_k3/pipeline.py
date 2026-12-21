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
"""K3 pipeline endpoints and differentiable Attention Residual history."""

from __future__ import annotations

from torch import nn

from hyper_parallel.models.pipeline import PipelineAdapterSpec, PipelinePartition


def install_stage(model: nn.Module, partition: PipelinePartition) -> None:
    """Keep image fusion on the input stage and the objective on the output stage."""
    if partition.mpipe:
        raise ValueError("K3 does not implement MPipe preprocessing replicas")
    decoder = model.language_model.model
    decoder.pipeline_partition = partition
    # Carry real media embeddings to the loss stage, which owns the lookahead exchange.
    decoder.carry_mtp_embeddings = model.language_model.mtp is not None
    if not partition.is_first:
        decoder.embed_tokens = None
        model.vision_tower = model.mm_projector = None
    if not partition.is_last:
        decoder.norm = model.language_model.lm_head = None
        model.language_model.mtp = None
        if decoder.use_attn_residuals:
            decoder.output_attn_res = None


def get_pipeline_spec() -> PipelineAdapterSpec:
    """Use the public contiguous decoder partitioner with global layer names."""
    return PipelineAdapterSpec("language_model.model.layers", install_stage)
