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
"""MiniCPM-o 4.5 planner policies: isolated multimodal subtrees.

The Qwen3 text decoder uses the generic planner naming rules. The vision
encoder (SigLIP), the perceiver resampler, the Whisper audio encoder, the
audio projection, and the optional TTS branch are modality peripheries whose
parameters keep their replicated layout under TP/CP, exactly like Qwen3-Omni's
encoder-periphery declarations.
"""

from torch import nn

from hyper_parallel.distributed.encoder_parallel.contracts import EncoderParallelAdapterSpec


def build_isolated_subtrees() -> tuple[str, ...]:
    """Return the miniCPM-o modality subtrees owned by the replicated periphery."""
    return (
        "vpm",
        "resampler",
        "apm",
        "audio_avg_pooler",
        "audio_projection_layer",
        "tts",
    )


class _UnsupportedMiniCPMOBridge:
    """Fail-fast runtime bridge; encoder parallel execution is not implemented."""

    def __getattr__(self, name):
        raise NotImplementedError(
            "encoder parallel execution is not implemented for the "
            "minicpmo family; the spec is used for planner-side "
            "isolated_subtrees only"
        )


def _unsupported_bind(_model: nn.Module):
    """Return the fail-fast bridge (contract signature, no implementation)."""
    return _UnsupportedMiniCPMOBridge()


class _PlaceholderAttention(nn.Module):
    """``replacement_attention_type`` contract placeholder (never built)."""


def get_minicpm_o_encoder_parallel_spec() -> EncoderParallelAdapterSpec:
    """Declare the planner-isolated modality subtrees for MiniCPM-o 4.5."""
    return EncoderParallelAdapterSpec(
        isolated_subtrees=build_isolated_subtrees(),
        attention_pattern="vpm.encoder.layers.*.self_attn",
        replacement_attention_type=_PlaceholderAttention,
        bind=_unsupported_bind,
    )


__all__ = [
    "build_isolated_subtrees",
    "get_minicpm_o_encoder_parallel_spec",
]
