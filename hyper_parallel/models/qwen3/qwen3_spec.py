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
"""Qwen3 model identity and default module-family replacements."""

from types import ModuleType

from hyper_parallel.components.modules.attention.grouped_query_attention import GroupedQueryAttention
from hyper_parallel.components.modules.common.rms_norm import RMSNorm
from hyper_parallel.components.modules.common.rotary_embedding import RotaryEmbedding
from hyper_parallel.components.modules.mlp import SwiGLUMLP
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.registry import register_custom_model, register_model_adapter
from hyper_parallel.models.replacement import ModuleReplacementRequest


def get_replacement_rules() -> tuple[ModuleReplacementRequest, ...]:
    """Select HP module families for the Qwen3 source module boundaries.

    The separate projection layouts preserve the checkpoint parameter names;
    the family members provide their own TP layouts and parameter transforms.
    """
    return (
        ModuleReplacementRequest(match=("model.rotary_emb",), target=RotaryEmbedding),
        ModuleReplacementRequest(
            match=("model.layers.*.self_attn",),
            target=GroupedQueryAttention,
            kwargs={"fuse_qkv": False},
        ),
        ModuleReplacementRequest(
            match=("model.layers.*.mlp",),
            target=SwiGLUMLP,
            kwargs={"state_layout": "separate"},
        ),
        ModuleReplacementRequest(
            match=(
                "model.layers.*.input_layernorm",
                "model.layers.*.post_attention_layernorm",
                "model.norm",
            ),
            target=RMSNorm,
            kwargs={"cast_order": "before_weight"},
        ),
    )


def _codegen_provider() -> ModuleType:
    """Return the generic source renderer for module-family replacements."""
    from hyper_parallel.codegen.inline import component_source  # pylint: disable=C0415

    return component_source


MODEL_SPEC = ModelAdapterSpec(
    architecture="Qwen3ForCausalLM",
    model_type="qwen3",
    replacements=get_replacement_rules,
    codegen=_codegen_provider,
)

register_model_adapter(MODEL_SPEC)
register_custom_model(
    "Qwen3ForCausalLM",
    "hyper_parallel.models.qwen3.qwen3_modeling",
    "Qwen3ForCausalLM",
)


__all__ = ["MODEL_SPEC", "get_replacement_rules"]
