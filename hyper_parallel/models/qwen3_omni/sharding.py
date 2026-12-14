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
"""Qwen3-Omni planner policies: parameter-role overrides and isolated subtrees.

Also carries the family's ``EncoderParallelAdapterSpec`` provider: the planner
reads only ``isolated_subtrees`` from that spec (whole-subtree all-Replicate
specs instead of template derivation); the encoder-parallel *runtime* is not
implemented for this family, so its bridge fails fast if the trainer feature
is enabled.
"""

from torch import nn

from hyper_parallel.distributed.encoder_parallel.contracts import EncoderParallelAdapterSpec


def build_parameter_sharding_rules() -> list[tuple[list[str], object]]:
    """Return Qwen3-Omni parameter-role overrides.

    The talker's per-layer ``shared_expert_gate`` is a scalar gate Linear
    (SEGMENT_EXACT ``shared_expert`` must not hit it) — force it replicated
    so the generic colwise heuristic cannot treat the gate logit as a
    shardable projection output. Same declaration as the qwen2_moe family.
    """
    from hyper_parallel.distributed.tensor_parallel.param_role import (  # pylint: disable=C0415
        ParamRole,
    )

    return [
        (["shared_expert_gate"], ParamRole.REPLICATED),
    ]


def build_isolated_subtrees() -> tuple[str, ...]:
    """Declare the omni modality periphery as planner-isolated subtrees.

    The omni towers outside the text decoder — audio encoder, vision tower,
    talker codec stack, waveform decoder — are parameter spaces the generic
    boundary templates have no semantics for (Conv1d/Conv2d stacks, codec
    embeddings, per-code linear heads, conv pos-embeds). Under F4b every
    trainable parameter needs an explicit layout, so the family declares
    the roots here and the planner inserts a whole-subtree all-Replicate
    spec for each (actual sharding stays with FSDP — these subtrees only
    participate in dp sharding, never tp/cp/ep).

    The audio/talker/code2wav subtrees exist only on the conditional-
    generation wrapper, whose modules sit under ``thinker.``/``talker.``/
    ``code2wav.``; the bare thinker exposes ``audio_tower``/``visual`` at
    the root, so both spellings are declared and the planner keeps only
    the roots present on the model.
    """
    return (
        "thinker.audio_tower", "audio_tower",
        "thinker.visual", "visual",
        "code2wav",
        "talker.code_predictor", "talker.codec_head",
        "talker.hidden_projection", "talker.text_projection",
        "talker.model.codec_embedding",
    )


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


__all__ = [
    "build_isolated_subtrees",
    "build_parameter_sharding_rules",
    "get_qwen3_omni_encoder_parallel_spec",
]
