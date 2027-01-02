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
"""Qwen4-MoE component graph for HyperParallel, based on Transformers 5.27.1.

Adapted from Hugging Face Qwen4-MoE (Copyright 2026 The Qwen Team and
The HuggingFace Inc. team, Apache License 2.0). Reuse output recorders and multimodal input handling for training.
"""

from types import SimpleNamespace
from typing import Any, Optional, Union

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen4MoeConfig, Qwen4MoeTextConfig
from transformers.cache_utils import Cache
from transformers.conversion_mapping import get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM as HFCausalLM,
    Qwen4MoeForConditionalGeneration as HFConditionalGeneration,
    Qwen4MoeModel as HFModel,
    Qwen4MoePreTrainedModel,
    Qwen4MoeTextModel as HFTextModel,
)
from transformers.utils.output_capturing import OutputRecorder

from hyper_parallel.components.modules import (
    CausalLMHeadModule, GateModule, GatedDeltaNetModule, GatedResidualModule,
    OffsetRMSNormModule, RotaryEmbeddingModule, SwiGLUMLPModule,
)
from hyper_parallel.components.modules.attention.qwen_sparse_attention.qwen_sparse_attention import (
    QwenSparseAttentionModule,
)
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig, GroupedExpertsModule,
)
from hyper_parallel.components.ops import prepare_block_routes
from hyper_parallel.models.qwen4_moe_exp.ple import NGramEmbedding, PerLayerEmbedding
from hyper_parallel.models.qwen4_moe_exp.vision import Qwen4VisionModel


# Transformers skips built-in conversions for external classes unless explicitly
# registered. Both the LM and the nested VLM decoder use this exact HF layout.
register_checkpoint_conversion_mapping(
    "qwen4_moe_text", get_checkpoint_conversion_mapping("qwen4_moe_text"), overwrite=True,
)


class Qwen4GatedDeltaNet(GatedDeltaNetModule):
    """Use the HP recurrence with checkpoint-native contiguous Q, K and V rows."""

    def prepare_core_inputs(
        self, mixed_qkv: torch.Tensor, beta_logits: torch.Tensor, decay_logits: torch.Tensor,
        degree: int = 1, a_log: Optional[torch.Tensor] = None, dt_bias: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Split convolved rows before grouped value attention.

        Args:
            mixed_qkv: Contiguous Q, K and V channels.
            beta_logits: Update gate projection.
            decay_logits: Decay projection.
            degree: Head partition count.
            a_log: Optional local decay parameter.
            dt_bias: Optional local time-step bias.
        """
        q, k, v = mixed_qkv.split((self.key_dim // degree, self.key_dim // degree, self.value_dim // degree), -1)
        decay_rate = self.A_log if a_log is None else a_log
        bias = self.dt_bias if dt_bias is None else dt_bias
        delta = F.softplus(decay_logits.float() + bias)  # pylint: disable=not-callable
        decay = -decay_rate.float().exp() * delta
        return (q.unflatten(-1, (-1, self.head_k_dim)), k.unflatten(-1, (-1, self.head_k_dim)),
                v.unflatten(-1, (-1, self.head_v_dim)), decay, beta_logits.sigmoid())

    def project_output(self, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Support the released sigmoid gate as well as the standard SiLU gate.

        Args:
            output: Per-head recurrent outputs.
            gate: Output gate projection.
        """
        if self.config.output_gate_type != "sigmoid":
            return super().project_output(output, gate)
        values = output.float()
        values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.norm.variance_epsilon)
        scaled = self.norm.weight * values.to(output.dtype)
        return self.out_proj((scaled * gate.reshape_as(output).float().sigmoid()).to(output.dtype).flatten(-2))


class Qwen4MoeTextSparseMoeBlock(nn.Module):
    """Expose routed experts and the shared gated branch under HF checkpoint names."""

    def __init__(self, config: Qwen4MoeTextConfig) -> None:
        """Keep probability scaling after the expert down projection."""
        super().__init__()
        self.gate = GateModule(config=SimpleNamespace(
            hidden_size=config.hidden_size, num_experts=config.num_experts, top_k=config.num_experts_per_tok,
            scoring_func="softmax", routed_scaling_factor=1.0, normalize_topk=config.norm_topk_prob,
            sorted_indices=True, initializer_range=config.initializer_range,
        ))
        self.experts = GroupedExpertsModule(config=GroupedExpertsConfig(
            config.num_experts, config.hidden_size, config.moe_intermediate_size, routing_weight_mode="output",
            num_layers=config.num_hidden_layers, top_k=config.num_experts_per_tok,
            init_method_std=config.initializer_range,
        ))
        self.shared_expert = SwiGLUMLPModule(config=SimpleNamespace(
            hidden_size=config.hidden_size, intermediate_size=config.shared_expert_intermediate_size,
            hidden_act=config.hidden_act, bias=False,
        ))
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Route flattened tokens and restore the input batch and sequence axes.

        Args:
            hidden_states: Mixed token features of shape (batch, sequence, hidden).
        """
        tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
        shared = self.shared_expert(tokens)
        _, weights, indices = self.gate(tokens)
        routed = self.experts(tokens, indices, weights)
        shared_weight = self.shared_expert_gate(tokens).sigmoid()
        return (routed + shared_weight * shared).reshape_as(hidden_states)


class Qwen4SparseAttention(QwenSparseAttentionModule):
    """Keep the full candidate bank for TopK ties, including a masked partial pool."""

    def prepare_attention_inputs(self, hidden_states: torch.Tensor, position_embeddings: tuple,
                                 sequence_layout: Any = None) -> tuple:
        """Select blocks with equal index head weights.

        Args:
            hidden_states: Unpadded batch of token embeddings.
            position_embeddings: Rotary tables.
            sequence_layout: Optional HP document layout.
        """
        if sequence_layout is not None:
            return super().prepare_attention_inputs(hidden_states, position_embeddings, sequence_layout)
        q, k, v, gate, iq, ik, positions = self.project_attention_inputs(hidden_states, position_embeddings)
        pooled = torch.stack([self.indexer.pool(keys, tuple(pos[b] for pos in positions))
                              for b, keys in enumerate(ik)])
        size = self.indexer.pool_size
        length = iq.shape[1]

        def _select(query, key, weights, pool_size, topk, lengths):
            del weights
            # Explicit unit weights select from the whole masked bank in HP.
            # The extra pool can only become visible to discarded padding queries.
            pad = -length % size
            if pad:
                query = F.pad(query, (0, 0, 0, 0, 0, pad))
                key = F.pad(key, (0, 0, 0, 1))
            weights = query.new_ones(query.shape[:-1], dtype=torch.float32)
            return self.indexer.select_blocks(query, key, weights, pool_size, topk, lengths)[:, :length].contiguous()

        index = prepare_block_routes(iq, pooled, None, size, self.indexer.topk, selection=_select)
        return q, k, v, gate, index


class Qwen4MoeTextDecoderLayer(GradientCheckpointingLayer):
    """Build a single recurrent or indexed attention layer with optional PLE."""

    def __init__(self, config: Qwen4MoeTextConfig, layer_idx: int) -> None:
        """Select attention and PLE by the global zero-based layer index."""
        # Build the local graph once, without allocating a second set of experts.
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(config=config)
            self.linear_attn.layer_idx = layer_idx
        elif self.layer_type == "indexed_attention":
            self.self_attn = Qwen4SparseAttention(config=config, layer_idx=layer_idx)
        else:
            raise ValueError(f"Unsupported Qwen4-MoE attention type {self.layer_type!r}")
        self.mlp = Qwen4MoeTextSparseMoeBlock(config)
        self.ple = None
        if layer_idx + 1 in config.ple_layer_ids:
            ple_index = config.ple_layer_ids.index(layer_idx + 1)
            self.ple = PerLayerEmbedding(config, ple_index)
        self.attn_hyper_connection = GatedResidualModule(config=config)
        self.mlp_hyper_connection = GatedResidualModule(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        conv_mask: Optional[torch.Tensor] = None,
        cache: Optional[Cache] = None,
        ple_input_ids: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Mix streams around attention and MoE, keeping their residuals separate.

        Args:
            hidden_states: Flattened hyper-connection streams.
            position_embeddings: Rotary cosine and sine tensors.
            attention_mask: Indexed attention mask.
            conv_mask: Recurrent and PLE padding mask.
            cache: Optional incremental generation state.
            ple_input_ids: Original token IDs for n-gram lookup.
            **kwargs: Native attention and PLE options.
        """
        del kwargs
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, ple_input_ids)
        inputs, residual, weights = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            update = self.linear_attn(inputs, cache_params=cache, attention_mask=conv_mask)
        else:
            update, _ = self.self_attn(
                inputs, position_embeddings, attention_mask=attention_mask, cache=cache,
            )
        hidden_states = self.attn_hyper_connection.combine(update, residual, weights)
        inputs, residual, weights = self.mlp_hyper_connection(hidden_states)
        return self.mlp_hyper_connection.combine(self.mlp(inputs), residual, weights)


def _validate_attention_mask(attention_mask: Optional[torch.Tensor]) -> None:
    """Keep the unpadded-input check in the graph when tracing the decoder."""
    if attention_mask is None:
        return
    if not torch.is_tensor(attention_mask) or attention_mask.ndim != 2:
        raise ValueError("Qwen4-MoE sparse training requires a two-dimensional attention mask")
    torch._assert_async(  # pylint: disable=protected-access
        (attention_mask == 1).all(), "Qwen4-MoE sparse training requires unpadded batches",
    )


class Qwen4MoeTextModel(HFTextModel):
    """Use local decoder layers with the native mask, RoPE and cache lifecycle."""

    _can_record_outputs = {
        "router_logits": OutputRecorder(GateModule, index=0),
        "hidden_states": Qwen4MoeTextDecoderLayer,
    }

    def __init__(self, config: Qwen4MoeTextConfig) -> None:
        """Build token embeddings, decoder layers and the final stream mixer."""
        Qwen4MoePreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(Qwen4MoeTextDecoderLayer(config, i) for i in range(config.num_hidden_layers))
        rope = config.rope_parameters
        # Codegen builds both parameters and buffers on meta.
        with torch.device(self.embed_tokens.weight.device):
            self.rotary_emb = RotaryEmbeddingModule(config=SimpleNamespace(
                dim=int(config.head_dim * rope.get("partial_rotary_factor", 1.0)), base=rope["rope_theta"],
                factor=rope.get("factor", 1.0), rope_type=rope["rope_type"], rope_parameters=rope,
                max_position_embeddings=config.max_position_embeddings, attention_factor=1.0,
                mrope_section=rope.get("mrope_section", [11, 11, 10]), mrope_interleaved=True,
            ))
        self.hyper_connection_mixer = GatedResidualModule(config=config, use_combine=False)
        self.gradient_checkpointing = False
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Apply Qwen4 MoE initialization rules after the base model initializes the layer."""
        super()._init_weights(module)
        if isinstance(module, NGramEmbedding):
            module.reset_parameters()
        elif isinstance(module, PerLayerEmbedding):
            for norm in (module.norm_query, module.norm_key, module.norm_conv):
                norm.weight.zero_()
        elif isinstance(module, GatedDeltaNetModule):
            module.dt_bias.fill_(1)
            module.A_log.uniform_(0.01, 16).log_()
        elif isinstance(module, GatedResidualModule):
            module.hc_norm.weight.zero_()
        elif isinstance(module, OffsetRMSNormModule):
            module.weight.zero_()
        elif isinstance(module, GateModule):
            module.reset_parameters()
        elif isinstance(module, GroupedExpertsModule):
            module.gate_up_proj.normal_(std=self.config.initializer_range)
            module.down_proj.normal_(std=self.config.initializer_range)

    def forward(self, input_ids: Optional[torch.Tensor] = None, attention_mask: Optional[torch.Tensor] = None,
                **kwargs: Any) -> Any:
        """Run causal training without building a dense compression mask.

        Args:
            input_ids: Text tokens.
            attention_mask: Only unpadded batches are supported.
            **kwargs: Text and multimodal inputs.
        """
        _validate_attention_mask(attention_mask)
        if kwargs.get("use_cache") or kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None:
            raise ValueError("Qwen4-MoE training requires use_cache=False")
        if any(kwargs.get(key) is not None for key in ("cu_seq_lens_q", "cu_seq_lens_k", "seq_idx")):
            raise ValueError("Packed sequences are unsupported for Qwen4-MoE training")
        kwargs["use_cache"] = False
        masks = {"linear_attention": None, "indexed_attention": None}
        return super().forward(input_ids=input_ids, attention_mask=masks, **kwargs)


class Qwen4MoeForCausalLM(HFCausalLM):
    """Text training and generation with the original router auxiliary loss."""

    def __init__(self, config: Qwen4MoeTextConfig) -> None:
        """Attach the vocabulary projection and router loss settings."""
        Qwen4MoePreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.model = Qwen4MoeTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = CausalLMHeadModule(config.hidden_size, config.vocab_size)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.post_init()


class Qwen4MoeModel(HFModel):
    """Compose the native vision tower with the local language decoder."""

    def __init__(self, config: Qwen4MoeConfig) -> None:
        """Build the vision encoder and the shared local text backbone."""
        Qwen4MoePreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.visual = Qwen4VisionModel(config.vision_config)
        self.language_model = Qwen4MoeTextModel(config.text_config)
        self.rope_deltas = None
        self.post_init()


class Qwen4MoeForConditionalGeneration(HFConditionalGeneration):
    """Image-text generation with HF-compatible visual and language key prefixes."""

    def __init__(self, config: Qwen4MoeConfig) -> None:
        """Project multimodal hidden states into the text vocabulary."""
        Qwen4MoePreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.model = Qwen4MoeModel(config)
        text = config.text_config
        self.lm_head = CausalLMHeadModule(text.hidden_size, text.vocab_size)
        self.post_init()


def build_model(
    config: Union[Qwen4MoeConfig, Qwen4MoeTextConfig],
    *,
    attn_implementation: str = "eager",
) -> Union[Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration]:
    """Construct the local graph for HyperAutoModel's model_factory hook.

    Args:
        config: Native text or composite Qwen4-MoE configuration.
        attn_implementation: Hugging Face attention backend for the local graph.

    Returns:
        The text or conditional generation model selected by the config type.
    """
    if isinstance(config, Qwen4MoeTextConfig):
        model_cls = Qwen4MoeForCausalLM
    elif isinstance(config, Qwen4MoeConfig):
        model_cls = Qwen4MoeForConditionalGeneration
    else:
        raise TypeError(f"Expected a Qwen4-MoE text or multimodal config, got {type(config).__name__}")
    return model_cls._from_config(config, attn_implementation=attn_implementation)  # pylint: disable=protected-access
