# Copyright 2026-2027 Huawei Technologies Co., Ltd
# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Qwen3 constructed from configuration with HyperParallel module families.

Upstream: https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/qwen3/modeling_qwen3.py
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass
from math import log
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, can_return_tuple
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from hyper_parallel.components.modules import GroupedQueryAttention, MLP, RMSNorm, RotaryEmbedding
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    GroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.common.vp_lm_head import build_vp_lm_head
from hyper_parallel.models import HyperAutoModelForCausalLM

if TYPE_CHECKING:
    from hyper_parallel.components.losses.chunked_cross_entropy import ChunkedCausalLMOutput


@dataclass(frozen=True)
class _MLPConfig:
    """Qwen3 dimensions and options for the gated MLP family."""

    hidden_size: int
    intermediate_size: int
    hidden_act: str
    bias: bool = False


@dataclass(frozen=True)
class _RotaryConfig:
    """Qwen3 position encoding settings for the RoPE family."""

    dim: int
    base: float
    factor: float
    rope_type: str
    max_position_embeddings: int
    attention_factor: float
    rope_parameters: dict[str, Any]
    mrope_section: tuple[int, ...] = ()
    mrope_interleaved: bool = False


def _rotary_config(config: Qwen3Config) -> _RotaryConfig:
    """Translate the static RoPE variants supported by the Qwen3 training path."""
    parameters = config.rope_parameters
    rope_type = parameters["rope_type"]
    if rope_type not in ("default", "linear", "yarn"):
        raise ValueError(f"HP Qwen3 supports default, linear and YaRN RoPE, got {rope_type!r}")

    factor = parameters["factor"] if rope_type != "default" else 1.0
    attention_factor = 1.0
    dim = config.head_dim
    if rope_type != "default":
        dim = int(dim * parameters.get("partial_rotary_factor", 1.0))
    if rope_type == "yarn":
        if factor is None:
            factor = config.max_position_embeddings / parameters["original_max_position_embeddings"]
        attention_factor = parameters.get("attention_factor")
        if attention_factor is None:
            scale = 0.1 * log(max(factor, 1.0))
            mscale = parameters.get("mscale")
            mscale_all_dim = parameters.get("mscale_all_dim")
            attention_factor = 1 + scale
            if mscale and mscale_all_dim:
                attention_factor = (1 + scale * mscale) / (1 + scale * mscale_all_dim)

    return _RotaryConfig(
        dim=dim,
        base=parameters["rope_theta"],
        factor=factor,
        rope_type=rope_type,
        max_position_embeddings=config.max_position_embeddings,
        attention_factor=attention_factor,
        rope_parameters=parameters,
        mrope_section=tuple(parameters.get("mrope_section", ())),
        mrope_interleaved=parameters.get("mrope_interleaved", False),
    )


class Qwen3DecoderLayer(GradientCheckpointingLayer):
    """Run Qwen3 attention and MLP with pre-normalization and residual connections."""

    def __init__(
        self, config: Qwen3Config, layer_idx: int, *, context: Mapping[str, Any] | None = None,
    ) -> None:
        """Construct the decoder layer against the requested topology.

        Args:
            config: Qwen3 model configuration.
            layer_idx: Layer index used for attention and KV cache.
            context: HyperParallel model-build context with logical parallel degrees.
        """
        super().__init__()
        self.hidden_size = config.hidden_size

        attention_config = copy(config)
        attention_config.layer_idx = layer_idx
        attention_config.qk_norm = True
        # Use the builder's parameter dtype, independently of the checkpoint dtype.
        attention_config.dtype = None
        attention_config.sliding_window = (
            config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None
        )
        self.self_attn = GroupedQueryAttention(config=attention_config, fuse_qkv=False, context=context)
        self.mlp = MLP(
            config=_MLPConfig(config.hidden_size, config.intermediate_size, config.hidden_act),
            context=context,
        )
        norm_options = {"hidden_size": config.hidden_size, "eps": config.rms_norm_eps, "context": context}
        self.input_layernorm = RMSNorm(**norm_options)
        self.post_attention_layernorm = RMSNorm(**norm_options)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        """Apply pre-normalized self-attention and MLP blocks with residual connections."""
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


@auto_docstring
class Qwen3PreTrainedModel(PreTrainedModel):
    """Define the Transformers configuration and output hooks shared by Qwen3 models."""

    config: Qwen3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Qwen3DecoderLayer,
        "attentions": GroupedQueryAttentionModule,
    }


@auto_docstring
class Qwen3Model(Qwen3PreTrainedModel):
    """Build the Qwen3 decoder stack from HyperParallel module families."""

    def __init__(self, config: Qwen3Config, *, context: Mapping[str, Any] | None = None) -> None:
        """Construct the Qwen3 backbone with HP decoder layers.

        Args:
            context (`Mapping[str, Any]`, *optional*):
                HyperParallel model-build context with logical parallel degrees.
        """
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            Qwen3DecoderLayer(config, layer_idx, context=context)
            for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(hidden_size=config.hidden_size, eps=config.rms_norm_eps, context=context)
        # Follow the parameters' construction device, including offline Codegen's meta device.
        with torch.device(self.embed_tokens.weight.device):
            self.rotary_emb = RotaryEmbedding(config=_rotary_config(config), context=context)
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in self.config.layer_types

        # Initialize weights and apply final processing
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        """Compute token representations using rotary embeddings shared across decoder layers."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # Prepare mask arguments
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            # Create the masks
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            # The sliding window alternating layers are not always activated depending on the config
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


@auto_docstring
class Qwen3ForCausalLM(Qwen3PreTrainedModel, GenerationMixin):
    """Project Qwen3 hidden states to vocabulary logits for causal language modeling."""

    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config: Qwen3Config, *, context: Mapping[str, Any] | None = None) -> None:
        """Construct the decoder and LM head with the shared topology.

        Args:
            context (`Mapping[str, Any]`, *optional*):
                HyperParallel model-build context with logical parallel degrees.
        """
        super().__init__(config)
        self.model = Qwen3Model(config, context=context)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if context is not None and context.get("vp_lm_head") is not None:
            if config.tie_word_embeddings:
                raise ValueError("vp_lm_head requires untied embedding and output weights")
            self.lm_head = build_vp_lm_head(
                config.hidden_size, config.vocab_size, context=context, weight=self.lm_head.weight,
            )
            self.supports_chunked_loss = True

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast | ChunkedCausalLMOutput:
        r"""
        Args:
            labels (`LongTensor`, *optional*):
                Ordinary labels for a dense projection. With a VP head, the Trainer passes aligned
                `chunk_loss_targets` and an optional `chunk_loss_mask` instead.
            logits_to_keep (`int` or `Tensor`, *optional*, defaults to 0):
                Select positions for inference logits. Training with aligned targets requires 0.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, Qwen3ForCausalLM

        >>> model = Qwen3ForCausalLM.from_pretrained("Qwen/Qwen3-8B")
        >>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        targets = kwargs.pop("chunk_loss_targets", None)
        if targets is not None:
            if labels is not None or kwargs.get("shift_labels") is not None:
                raise ValueError("Chunk Loss requires only pre-shifted chunk_loss_targets")
            if past_key_values is not None or use_cache:
                raise ValueError("Chunk Loss does not support KV cache")
            if isinstance(logits_to_keep, torch.Tensor) or logits_to_keep != 0:
                raise ValueError("Chunk Loss requires logits_to_keep=0")
            use_cache = False
            loss_mask = kwargs.pop("chunk_loss_mask", None)
            chunk_size = kwargs.pop("chunk_loss_chunk_size", 1024)
            ignore_index = kwargs.pop("chunk_loss_ignore_index", -100)
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        if targets is not None:
            result = self.lm_head(
                hidden_states, targets=targets, loss_mask=loss_mask, chunk_size=chunk_size, ignore_index=ignore_index,
            )
            if outputs.hidden_states is not None:
                result["hidden_states"] = outputs.hidden_states
            if outputs.attentions is not None:
                result["attentions"] = outputs.attentions
            return result
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None or kwargs.get("shift_labels") is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class Qwen3ForSequenceClassification(GenericForSequenceClassification, Qwen3PreTrainedModel):
    pass


class Qwen3ForTokenClassification(GenericForTokenClassification, Qwen3PreTrainedModel):
    pass


class Qwen3ForQuestionAnswering(GenericForQuestionAnswering, Qwen3PreTrainedModel):
    base_model_prefix = "transformer"  # For BC, where `transformer` was used instead of `model`


__all__ = [
    "Qwen3ForCausalLM",
    "Qwen3ForQuestionAnswering",
    "Qwen3PreTrainedModel",
    "Qwen3Model",
    "Qwen3ForSequenceClassification",
    "Qwen3ForTokenClassification",
]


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
