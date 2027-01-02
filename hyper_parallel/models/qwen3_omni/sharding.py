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
"""Sharding rules and the integrated encoder parallel provider for Qwen3-Omni."""

from hyper_parallel.distributed.encoder_parallel.contracts import EncoderParallelAdapterSpec
from hyper_parallel.models.qwen3_omni.encoder_parallel import OmniVisionBridge, bind_audio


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


def get_qwen3_omni_encoder_parallel_spec() -> EncoderParallelAdapterSpec:
    """Use native attention with spatial groups projected inside the tower."""
    from hyper_parallel.models.qwen3_omni.qwen3_omni_modeling import (  # pylint: disable=import-outside-toplevel
        Qwen3OmniMoeVisionAttention,
    )
    return EncoderParallelAdapterSpec(
        isolated_subtrees=build_isolated_subtrees(),
        attention_pattern="thinker.visual.blocks.*.attn",
        replacement_attention_type=Qwen3OmniMoeVisionAttention,
        bind=OmniVisionBridge,
        bind_audio=bind_audio,
        integrated_projection=True,
    )


__all__ = [
    "build_isolated_subtrees",
    "build_parameter_sharding_rules",
    "get_qwen3_omni_encoder_parallel_spec",
]
