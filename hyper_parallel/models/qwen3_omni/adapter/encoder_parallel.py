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
"""Qwen3-Omni planner isolation: modality periphery outside the sharding plan.

The planner reads only ``isolated_subtrees`` from this spec (it excludes
those subtrees from template derivation and inserts a whole-subtree
all-Replicate spec for each — see ``_resolve_isolated_roots`` /
``ShardingPlanner._build_boundary_specs``). The remaining
``EncoderParallelAdapterSpec`` fields are runtime-bridge contract parts
consumed only when the trainer's ``accelerator.encoder_parallel`` feature
is explicitly enabled; Encoder-DP/Encoder-CP for the omni towers is not
implemented in this family yet, so ``bind`` raises ``NotImplementedError``
to fail fast rather than silently degrade if someone enables the feature.
"""

from torch import nn

from hyper_parallel.distributed.encoder_parallel.contracts import EncoderParallelAdapterSpec
from hyper_parallel.models.qwen3_omni.adapter.policies.sharding import build_isolated_subtrees


class _UnsupportedOmniBridge:
    """Runtime bridge placeholder: the omni encoder-parallel runtime is
    intentionally unimplemented; enabling the feature must fail fast."""

    def __getattr__(self, name):
        raise NotImplementedError(
            "encoder parallel execution is not implemented for the "
            "qwen3_omni family; the spec is used for planner-side "
            "isolated_subtrees only"
        )


def _unsupported_bind(_model: nn.Module):
    """Return the fail-fast bridge (contract signature, no implementation)."""
    return _UnsupportedOmniBridge()


class _PlaceholderAttention(nn.Module):
    """``replacement_attention_type`` contract placeholder (never built:
    module replacement is driven by recipe ``replace_module`` separately
    from this spec, and the family ships no encoder-parallel replacement)."""


def get_qwen3_omni_encoder_parallel_spec() -> EncoderParallelAdapterSpec:
    """Declare the planner-isolated modality subtrees for Qwen3-Omni."""
    return EncoderParallelAdapterSpec(
        isolated_subtrees=build_isolated_subtrees(),
        attention_pattern="thinker.visual.blocks.*.attn",
        replacement_attention_type=_PlaceholderAttention,
        bind=_unsupported_bind,
    )
