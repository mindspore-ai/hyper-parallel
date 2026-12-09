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
"""Qwen3 Dense training with HyperParallel module families."""

from collections.abc import Mapping
from copy import copy
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from transformers import Qwen3Config
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.modeling_outputs import CausalLMOutputWithPast

from hyper_parallel.components.modules import GroupedQueryAttention, MLP, RMSNorm, RotaryEmbedding
from hyper_parallel.models import HyperAutoModelForCausalLM


class Qwen3DecoderLayer(nn.Module):
    """Apply pre-normalized attention and SwiGLU with residual connections."""

    def __init__(self, config: Qwen3Config, *, context: Mapping[str, Any] | None = None) -> None:
        """Build the layer while retaining the official projection and norm names."""
        super().__init__()
        attention_config = copy(config)
        attention_config.qk_norm = True
        # Use the same construction dtype as the other decoder modules.
        attention_config.dtype = None
        self.self_attn = GroupedQueryAttention(config=attention_config, fuse_qkv=False, context=context)
        self.mlp = MLP(
            config=SimpleNamespace(
                hidden_size=config.hidden_size, intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act, bias=False,
            ),
            context=context,
        )
        norm_options = dict(hidden_size=config.hidden_size, eps=config.rms_norm_eps, context=context)
        self.input_layernorm = RMSNorm(**norm_options)
        self.post_attention_layernorm = RMSNorm(**norm_options)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the hidden states after attention and MLP."""
        attention_output, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
        )
        hidden_states = hidden_states + attention_output
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class Qwen3Model(nn.Module):
    """Embed tokens, apply the decoder stack, and normalize its output."""

    def __init__(self, config: Qwen3Config, *, context: Mapping[str, Any] | None = None) -> None:
        """Build the full-attention Qwen3 Dense decoder."""
        super().__init__()
        rope = config.rope_parameters or {}
        if rope.get("rope_type", "default") != "default" or config.sliding_window is not None:
            raise ValueError("Qwen3 Dense training requires standard RoPE and full attention.")
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.rotary_emb = RotaryEmbedding(
            config=SimpleNamespace(
                dim=config.head_dim, base=rope.get("rope_theta", 10000.0), factor=1.0, rope_type="default",
                max_position_embeddings=config.max_position_embeddings, attention_factor=1.0, mrope_section=(),
            ),
            context=context,
        )
        self.layers = nn.ModuleList(
            Qwen3DecoderLayer(config, context=context) for _ in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(hidden_size=config.hidden_size, eps=config.rms_norm_eps, context=context)

    def forward(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the normalized hidden states for each input token."""
        hidden_states = self.embed_tokens(input_ids)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(hidden_states, position_embeddings, attention_mask)
        return self.norm(hidden_states)


class Qwen3ForCausalLM(nn.Module):
    """Train Qwen3 from token IDs through vocabulary logits and next-token loss."""

    def __init__(self, config: Qwen3Config, *, context: Mapping[str, Any] | None = None) -> None:
        """Build the decoder and declare the checkpoint weight aliases."""
        super().__init__()
        self.config = config
        self.context_parallel = context is not None and context.get("cp_size", 1) > 1
        self.model = Qwen3Model(config, context=context)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.all_tied_weights_keys = (
            {"lm_head.weight": "model.embed_tokens.weight"} if config.tie_word_embeddings else {}
        )
        self.tie_weights()
        self.loss_function = ForCausalLMLoss

    def tie_weights(self, *, recompute_mapping: bool = False) -> None:
        """Bind the configured LM head alias before the shared planner shards it."""
        del recompute_mapping  # The mapping is fixed when the model is constructed.
        if self.all_tied_weights_keys:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | Mapping[str, torch.Tensor] | None = None,
        labels: torch.Tensor | None = None,
        *,
        shift_labels: torch.Tensor | None = None,
        num_items_in_batch: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> CausalLMOutputWithPast:
        """Run training with optional pre-shifted labels and global CP positions."""
        if use_cache:
            raise ValueError("Qwen3 Dense training requires use_cache=False.")
        if position_ids is None:
            if self.context_parallel:
                raise ValueError("Qwen3 context parallelism requires global position_ids for each local token.")
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        if isinstance(attention_mask, Mapping):
            attention_mask = attention_mask["full_attention"]

        logits = self.lm_head(self.model(input_ids, position_ids, attention_mask))
        loss = None
        if labels is not None or shift_labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, shift_labels=shift_labels,
                vocab_size=self.config.vocab_size, num_items_in_batch=num_items_in_batch,
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)


def load_model(
    pretrained_model_name_or_path: str, *, force_hf: bool = False, **kwargs: Any,
) -> nn.Module:
    """Build the optimized or native Qwen3 through the shared checkpoint loader.

    Args:
        pretrained_model_name_or_path: Hugging Face model ID or local checkpoint directory.
        force_hf: Select the original Transformers Qwen3 implementation.
        **kwargs: Trainer-supplied topology, precision, and model build options.

    Returns:
        Qwen3 with the requested implementation and training infrastructure.
    """
    return HyperAutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path, force_hf=force_hf,
        model_factory=None if force_hf else Qwen3ForCausalLM, **kwargs,
    )
