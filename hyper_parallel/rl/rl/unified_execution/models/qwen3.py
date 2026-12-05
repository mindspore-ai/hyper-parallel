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
"""Qwen3 family structure; all implementation choices remain explicit in RL YAML."""

from collections.abc import Mapping
from typing import Any

from torch import nn, no_grad

from hyper_parallel.models.replacement import module_replacement


QWEN3_MODELS = (
    {
        "model_type": "qwen3",
        "vllm_architecture": "HyperParallelQwen3ForCausalLM",
        "execution_targets": {
            "causal_lm": "transformers.models.qwen3.modeling_qwen3.Qwen3ForCausalLM",
            "decoder": "transformers.models.qwen3.modeling_qwen3.Qwen3Model",
            "layer": "transformers.models.qwen3.modeling_qwen3.Qwen3DecoderLayer",
            "attention": "transformers.models.qwen3.modeling_qwen3.Qwen3Attention",
            "rotary": "transformers.models.qwen3.modeling_qwen3.Qwen3RotaryEmbedding",
        },
        "builder_target": "rl.workers.adapters.qwen3.Qwen3AutoModel",
        "gqa_factory": "rl.unified_execution.models.qwen3.replace_qwen3_flash_attention",
        "row_projections": ("*.self_attn.o_proj", "*.mlp.down_proj"),
    },
    {
        "model_type": "qwen3_moe",
        "vllm_architecture": "HyperParallelQwen3MoeForCausalLM",
        "execution_targets": {
            "causal_lm": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeForCausalLM",
            "decoder": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeModel",
            "layer": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeDecoderLayer",
            "attention": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeAttention",
            "rotary": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeRotaryEmbedding",
            "router": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeTopKRouter",
            "moe_block": "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeSparseMoeBlock",
        },
        "builder_target": "rl.workers.adapters.qwen3.Qwen3AutoModel",
        "gqa_factory": (
            "hyper_parallel.models.qwen3_moe.adapter.conversion.module_replacement.replace_qwen3_moe_flash_attention"
        ),
        "row_projections": ("*.self_attn.o_proj",),
    },
)


@module_replacement
def replace_qwen3_rms_norm(
    *,
    module: nn.Module,
    module_fqn: str,
    context: Mapping[str, Any],
) -> nn.Module:
    """Replace Qwen3 RMSNorm with the generic fused RMSNorm module for RL."""
    from hyper_parallel.components.modules import RMSNorm  # pylint: disable=C0415

    return RMSNorm(module=module, module_fqn=module_fqn, context=context, use_fused_ops=True)


@module_replacement
def replace_qwen3_flash_attention(
    *,
    module: nn.Module,
    module_fqn: str,
    context: Mapping[str, Any],
) -> nn.Module:
    """Replace Qwen3 attention with grouped-query attention for RL execution."""
    from hyper_parallel.components.modules import GroupedQueryAttention  # pylint: disable=C0415

    replacement = GroupedQueryAttention(module=module, module_fqn=module_fqn, context=context)
    # Live one-rank weights are copied now; meta weights are loaded later by the shared checkpoint loader.
    if not module.q_proj.weight.is_meta:
        source = {name: parameter.detach() for name, parameter in module.named_parameters()}
        for transform in replacement.make_transforms():
            converted = transform.operations[0].convert(
                source, transform.source_patterns, transform.target_patterns,
            )
            with no_grad():
                for name, value in converted.items():
                    replacement.get_parameter(name).copy_(value)
    return replacement


@module_replacement
def replace_qwen3_swiglu_mlp(
    *,
    module: nn.Module,
    module_fqn: str,
    context: Mapping[str, Any],
) -> nn.Module:
    """Replace Qwen3 MLP with the generic SwiGLU MLP module for RL."""
    from hyper_parallel.components.modules import SwiGLUMLP  # pylint: disable=C0415

    return SwiGLUMLP(module=module, module_fqn=module_fqn, context=context)


__all__ = [
    "QWEN3_MODELS",
    "replace_qwen3_flash_attention",
    "replace_qwen3_rms_norm",
    "replace_qwen3_swiglu_mlp",
]
