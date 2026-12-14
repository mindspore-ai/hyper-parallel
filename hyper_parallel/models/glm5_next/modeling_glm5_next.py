# Copyright 2026 Huawei Technologies Co., Ltd
# Portions Copyright 2026 the HuggingFace Team. All rights reserved.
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
"""GLM5 Next training model with native HyperParallel components.

Model structure follows Transformers GLM5 Next; training adds packed inputs and MTP.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Glm5NextConfig
from transformers.cache_utils import Cache
from transformers.conversion_mapping import get_checkpoint_conversion_mapping, register_checkpoint_conversion_mapping
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    MoeCausalLMOutputWithPast,
    MoeModelOutputWithPast,
)
from transformers.models.glm5_next import modeling_glm5_next as hf
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig, Glm5NextVisionConfig
from transformers.processing_utils import Unpack
from transformers.utils import ModelOutput, TransformersKwargs, can_return_tuple, torch_compilable_check
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs
from transformers.vision_utils import get_vision_attention_seqlens, get_vision_position_ids

from hyper_parallel.components.losses.chunked_cross_entropy import chunked_cross_entropy
from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.mhc.pipelined_mhc import PipelinedMhcModule
from hyper_parallel.components.modules.mlp.swiglu_mlp import swiglu_activation
from hyper_parallel.components.modules.module_family import collect_family_modules
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig,
    GroupedExpertsModule,
)
from hyper_parallel.components.ops import moe_token_unpermute, rope, vision_attention
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models import HyperAutoModelForImageTextToText
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.glm5_next import TRAINING_ARCHITECTURE
from hyper_parallel.models.glm5_next.components.linear_attention import Glm5NextCPKDA, Glm5NextPackedKDA
from hyper_parallel.models.glm5_next.components.sparse_attention import GlmNoPEAttention
from hyper_parallel.models.materialization import register_rebuildable_buffer
from hyper_parallel.models.registry import register_custom_model

# Transformers requires explicit opt-in to reuse native conversions for local models.
register_checkpoint_conversion_mapping(
    "glm5_next", get_checkpoint_conversion_mapping("glm5_next"), overwrite=True,
)


def document_bounds(length: int, boundaries: torch.Tensor | None) -> tuple[int, ...]:
    """Resolve validated token offsets with one host read per microbatch.

    Args:
        length: Total tokens in the packed row.
        boundaries: Optional cumulative document offsets.
    """
    offsets = (0, length) if boundaries is None else tuple(boundaries.reshape(-1).tolist())
    if (len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != length
            or any(not isinstance(offset, int) for offset in offsets)
            or any(lo >= hi for lo, hi in zip(offsets, offsets[1:]))):
        raise ValueError("GLM packed boundaries must be strictly increasing and span the input row")
    return offsets


def future_positions(values: torch.Tensor, offsets: tuple[int, ...], distance: int, fill: int) -> torch.Tensor:
    """Align future tokens with their source position without crossing document boundaries.

    Args:
        values: Values aligned along the token dimension.
        offsets: Cumulative document boundaries.
        distance: Number of future token positions to align.
        fill: Value for positions outside a document.
    """
    aligned = torch.full_like(values, fill)
    for start, end in zip(offsets, offsets[1:]):
        if end - start > distance:
            aligned[:, start:end - distance] = values[:, start + distance:end]
    return aligned


@dataclass(frozen=True)
class DecoderInput:
    """Document resets and the query interval after modality fusion."""

    offsets: tuple[int, ...]
    document_lengths: tuple[int, ...]
    start: int
    stop: int


def _decoder_input(offsets: tuple[int, ...], mask: torch.Tensor | None, start: int, stop: int) -> DecoderInput:
    """Treat padding as independent recurrence intervals and skip its sparse attention."""
    valid = []
    if mask is None:
        valid = list(zip(offsets, offsets[1:]))
    else:
        host_mask = mask.reshape(-1).tolist()
        for begin, end in zip(offsets, offsets[1:]):
            span = begin
            for position in range(begin, end):
                if not host_mask[position]:
                    if span < position:
                        valid.append((span, position))
                    span = position + 1
            if span < end:
                valid.append((span, end))
    resets = tuple(sorted({*offsets, *(edge for interval in valid for edge in interval)}))
    valid_lengths = {begin: end - begin for begin, end in valid}
    lengths = tuple(valid_lengths.get(begin, 0) for begin in resets[:-1])
    return DecoderInput(resets, lengths, start, stop)


@dataclass
class MtpInputs:
    """Fused token embeddings and last-layer activations for MTP."""

    embedding: torch.Tensor | None = None
    hidden: torch.Tensor | None = None


def _linear_attention(config: Glm5NextTextConfig, layer_idx: int, context: Any) -> nn.Module:
    mesh = (context or {}).get("mesh")
    if mesh is not None and mesh.cp_size > 1:
        return Glm5NextCPKDA(config, layer_idx, cp=CPContext(mesh.cp_mesh))
    return Glm5NextPackedKDA(config, layer_idx)


def _indexed_attention(config: Glm5NextTextConfig, layer_idx: int, context: Any) -> nn.Module:
    return GlmNoPEAttention(
        config=config, layer_idx=layer_idx, context=context,
        indexer_loss_coeff=getattr(config, "hp_indexer_loss_coeff", 0.01),
        query_chunk_size=getattr(config, "hp_query_chunk_size", 128),
    )


class GlmVisionPatchEmbed(nn.Module):
    """Project individual image/video patches using the original Conv3d weights."""

    def __init__(self, config: Glm5NextVisionConfig) -> None:
        """Retain the source projection and checkpoint layout."""
        super().__init__()
        kernel = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nn.Conv3d(config.in_channels, config.hidden_size, kernel_size=kernel, stride=kernel)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Map each flattened patch to one visual token.

        Args:
            hidden_states: Input hidden representations.
        """
        # Each row is already a complete patch, so a linear projection avoids
        # CANN's convolution backward for this geometry.
        weight = self.proj.weight.flatten(1)
        patches = hidden_states.reshape(-1, weight.shape[1]).to(dtype=weight.dtype)
        return F.linear(patches, weight, self.proj.bias)  # pylint: disable=not-callable


class GlmVisionAttention(nn.Module):
    """Dispatch each image/video-frame segment to HyperParallel vision attention."""

    def __init__(self, config: Glm5NextVisionConfig) -> None:
        """Construct the visual projections and per-head normalization."""
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1  # needed for eager attention
        self.qkv = nn.Linear(config.hidden_size, config.hidden_size * 3, bias=config.attention_bias)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.attention_bias)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = config.attention_dropout
        self.is_causal = False
        self.q_norm = hf.Glm5NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = hf.Glm5NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        if self.attention_dropout:
            raise ValueError("GLM optimized vision attention requires zero dropout")

    def forward(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None, **kwargs: Any,
    ) -> torch.Tensor:
        """Preserve HF two-dimensional rotary embeddings and per-frame attention.

        Args:
            hidden_states: Concatenated visual patch representations.
            cu_seqlens: Cumulative boundaries between image or video-frame segments.
            position_embeddings: Cosine and sine tensors for the two-dimensional rotary embedding.
            max_seqlen: Optional maximum segment length from the source vision API.
            **kwargs: Additional source attention options.
        """
        del max_seqlen, kwargs
        if position_embeddings is None:
            raise ValueError("GLM vision attention requires two-dimensional rotary embeddings")
        count = hidden_states.shape[0]
        query, key, value = self.qkv(hidden_states).view(count, 3, self.num_heads, self.head_dim).unbind(1)
        query, key = self.q_norm(query), self.k_norm(key)
        cos, sin = position_embeddings
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
        query = rope(query.float(), cos, sin).unsqueeze(0)
        key = rope(key.float(), cos, sin).unsqueeze(0)
        query, key = query.to(value.dtype).transpose(1, 2), key.to(value.dtype).transpose(1, 2)
        value = value.transpose(0, 1).unsqueeze(0)
        offsets = cu_seqlens.tolist()
        mixed = torch.cat([
            vision_attention(query[:, :, lo:hi], key[:, :, lo:hi], value[:, :, lo:hi])
            for lo, hi in zip(offsets, offsets[1:])
        ], dim=1)
        return self.proj(mixed.reshape(count, -1))


class GlmMhc(PipelinedMhcModule):
    """Keep released residual parameters and choose the pre-kernel by hidden width."""

    def __init__(self, config: Glm5NextTextConfig) -> None:
        """Translate GLM coefficient settings without creating an HF source module."""
        super().__init__(config=SimpleNamespace(
            num_stream=config.hc_mult, hidden_size=config.hidden_size,
            sinkhorn_iters=config.hc_sinkhorn_iters, hc_eps=config.hc_eps,
            norm_eps=config.rms_norm_eps, use_gamma=False, init_scale=1.0,
        ))

    def reset_parameters(self) -> None:
        """Initialize the adopted GLM parameters after meta materialization."""
        nn.init.normal_(self.fn, std=0.02)
        nn.init.zeros_(self.base)
        nn.init.ones_(self.scale)

    def forward(self, hidden_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return GLM post/combination coefficients and collapsed hidden stream.

        Args:
            hidden_streams: Residual streams in [batch, sequence, streams, hidden] order.
        """
        collapsed, post, combine = self.collapse(hidden_streams)
        return post, combine, collapsed


class GlmClampedMLP(nn.Module):
    """Reuse the published separate projections and HyperParallel's clamped SwiGLU."""

    def __init__(self, config: Glm5NextTextConfig, intermediate_size: int | None = None) -> None:
        """Construct separate gate, up and down projections."""
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.limit = config.swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the source gate/up clamps and project down.

        Args:
            x: Input hidden states to project through the gated feed-forward block.
        """
        gate, up = self.gate_proj(x), self.up_proj(x)
        activated = swiglu_activation(gate, up, limit=self.limit, activation_dtype="float32")
        return self.down_proj(activated.to(gate.dtype))


class Glm5NextTextMoE(nn.Module):
    """
    A mixed expert module containing shared experts.
    """

    def __init__(self, config: Glm5NextTextConfig, *, context: Any = None) -> None:
        """Compose the GLM router, grouped experts and shared expert."""
        super().__init__()
        self.config = config
        self.experts = GroupedExperts(config=GroupedExpertsConfig(
            num_experts=config.num_local_experts, hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size, routing_weight_mode="output",
            init_method_std=config.initializer_range, num_layers=config.num_hidden_layers,
            top_k=config.num_experts_per_tok, swiglu_limit=config.swiglu_limit,
            token_restore=moe_token_unpermute, output_init_method_std=config.initializer_range,
        ), context=context)
        self.gate = hf.Glm5NextTextTopkRouter(config)
        self.shared_experts = GlmClampedMLP(
            config=config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Execute the model block with explicit training inputs.

        Args:
            hidden_states: Input hidden representations.
        """
        residuals = hidden_states
        orig_shape = hidden_states.shape
        _, topk_weights, topk_indices = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = self.experts(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        hidden_states = hidden_states + self.shared_experts(residuals)
        return hidden_states

class Glm5NextTextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Glm5NextTextConfig, layer_idx: int, *, context: Any = None) -> None:
        """Construct attention, residual mixing and the configured feed-forward branch."""
        super().__init__()
        self.block_type = config.layer_types[layer_idx]
        self.hidden_size = config.hidden_size
        self.self_attn = (
            _linear_attention(config, layer_idx, context)
            if self.block_type == "linear_attention"
            else _indexed_attention(config, layer_idx, context)
        )

        self.mlp = (
            Glm5NextTextMoE(config, context=context)
            if config.mlp_layer_types[layer_idx] == "sparse" else GlmClampedMLP(config)
        )

        self.input_layernorm = hf.Glm5NextTextRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = hf.Glm5NextTextRMSNorm(config.hidden_size, config.rms_norm_eps)

        self.attn_hc = GlmMhc(config)
        self.ffn_hc = GlmMhc(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        prev_topk_indices: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Execute the model block with explicit training inputs.

        Args:
            hidden_states: Input hidden representations.
            attention_mask: Optional token validity mask.
            position_ids: Optional token positions.
            past_key_values: Unsupported cached state; must be None for training.
            use_cache: Must be false for training.
            position_embeddings: Optional cosine and sine rotary embeddings.
            prev_topk_indices: Routes produced by the preceding indexed attention layer.
            **kwargs: Additional model or kernel options.
        """
        dtype = hidden_states.dtype

        residual = hidden_states
        post, comb, hidden_states = self.attn_hc(hidden_states)
        # Self attn
        hidden_states = self.input_layernorm(hidden_states)
        topk_indices = None
        if self.block_type == "linear_attention":
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                cache_params=past_key_values,
                attention_mask=attention_mask,
                **kwargs,
            )
        else:
            hidden_states, _, topk_indices = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                prev_topk_indices=prev_topk_indices,
                **kwargs,
            )
        hidden_states = post.to(dtype).unsqueeze(-1) * hidden_states.unsqueeze(-2) + torch.matmul(
            comb.to(dtype).transpose(-1, -2), residual
        )

        residual = hidden_states
        post, comb, hidden_states = self.ffn_hc(hidden_states)
        # Feed forward
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = post.to(dtype).unsqueeze(-1) * hidden_states.unsqueeze(-2) + torch.matmul(
            comb.to(dtype).transpose(-1, -2), residual
        )

        return hidden_states, topk_indices

class Glm5NextVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config: Glm5NextVisionConfig) -> None:
        """Construct one visual attention and feed-forward block."""
        super().__init__()
        self.norm1 = hf.Glm5NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm2 = hf.Glm5NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = GlmVisionAttention(config)
        self.mlp = hf.Glm5NextVisionMLP(config, bias=config.attention_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """cu_seqlens (tensor):
            Cumulative sequence lengths used for packed variable-length attention in Flash Attention kernels.

        Args:
            hidden_states: Input hidden representations.
            cu_seqlens: Cumulative visual frame boundaries.
            position_embeddings: Optional cosine and sine rotary embeddings.
            **kwargs: Additional model or kernel options.
        """
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Glm5NextPreTrainedModel(hf.Glm5NextPreTrainedModel):
    """Preserve HF initialization for directly constructed training components."""

    _can_record_outputs = {
        "hidden_states": Glm5NextTextDecoderLayer,
        "router_logits": OutputRecorder(hf.Glm5NextTextTopkRouter, index=0),
    }

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, GroupedExpertsModule):
            nn.init.normal_(module.gate_up_proj, std=getattr(self.config, "text_config", self.config).initializer_range)
            nn.init.normal_(module.down_proj, std=getattr(self.config, "text_config", self.config).initializer_range)
        elif isinstance(module, GlmMhc):
            module.reset_parameters()


class Glm5NextVisionModel(Glm5NextPreTrainedModel):
    config: Glm5NextVisionConfig
    input_modalities = ("image", "video")
    _no_split_modules = ["Glm5NextVisionBlock"]
    _can_record_outputs = {
        "hidden_states": Glm5NextVisionBlock,
        "attentions": GlmVisionAttention,
    }

    def __init__(self, config: Glm5NextVisionConfig) -> None:
        """Construct the complete visual encoder and spatial projector."""
        super().__init__(config)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.patch_embed = GlmVisionPatchEmbed(config)

        self.rotary_pos_emb = hf.Glm5NextVisionRotaryEmbedding(config)
        self.blocks = nn.ModuleList([Glm5NextVisionBlock(config) for _ in range(config.depth)])
        self.merger = hf.Glm5NextVisionPatchMerger(
            dim=config.out_hidden_size,
            context_dim=config.projection_intermediate_size,
            hidden_act=config.hidden_act,
            swiglu_limit=config.swiglu_limit,
        )
        self.downsample = nn.Conv2d(
            in_channels=config.hidden_size,
            out_channels=config.out_hidden_size,
            kernel_size=config.spatial_merge_size,
            stride=config.spatial_merge_size,
        )
        self.post_layernorm = hf.Glm5NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        """hidden_states (tensor of shape `(seq_len, hidden_size)`):
            The final hidden states of the model.
        grid_thw (tensor of shape `(num_images_or_videos, 3)`):
            The temporal, height and width of feature shape of each image in LLM.

        Returns:
            tensor: hidden_states.

        Args:
            hidden_states: Input hidden representations.
            grid_thw: Temporal and spatial sizes of each image or video.
            **kwargs: Additional model or kernel options.
        """
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)
        cu_seqlens, max_seqlen = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)

        hidden_states = self.patch_embed(hidden_states)
        position_embeddings = self.rotary_pos_emb(hidden_states, position_ids)

        for blk in self.blocks:
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                position_embeddings=position_embeddings,
            )

        hidden_states = self.post_layernorm(hidden_states)

        hidden_states = hidden_states.view(
            -1, self.spatial_merge_size, self.spatial_merge_size, hidden_states.shape[-1]
        )
        hidden_states = hidden_states.permute(0, 3, 1, 2)
        hidden_states = self.downsample(hidden_states).view(-1, self.config.out_hidden_size)

        merged_hidden_states = self.merger(hidden_states)
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
        )


class Glm5NextMTP(nn.Module):
    """Checkpoint's extra decoder layer with ordinary residuals and a shared LM head."""

    def __init__(self, config: Glm5NextTextConfig, *, context: Any = None) -> None:
        """Add the published MTP projections and reuse HF NoPE attention and MoE."""
        super().__init__()
        auxiliary = copy(config)
        auxiliary.indexer_types = [*config.indexer_types, "full"]
        width, eps = config.hidden_size, config.rms_norm_eps
        self.enorm = hf.Glm5NextTextRMSNorm(width, eps)
        self.hnorm = hf.Glm5NextTextRMSNorm(width, eps)
        self.eh_proj = nn.Linear(2 * width, width, bias=False)
        self.input_layernorm = hf.Glm5NextTextRMSNorm(width, eps)
        self.post_attention_layernorm = hf.Glm5NextTextRMSNorm(width, eps)
        self.self_attn = _indexed_attention(auxiliary, config.num_hidden_layers, context)
        self.mlp = Glm5NextTextMoE(config, context=context)
        self.shared_head = nn.Module()
        self.shared_head.norm = hf.Glm5NextTextRMSNorm(width, eps)

    def forward(
        self, hidden: torch.Tensor, next_embedding: torch.Tensor, attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Predict two tokens ahead from the trunk and the next fused embedding.

        Args:
            hidden: Trunk hidden representations used by MTP.
            next_embedding: Media-fused embedding of the next token position.
            attention_mask: Optional token validity mask.
            **kwargs: Additional model or kernel options.
        """
        hidden = self.eh_proj(torch.cat((self.enorm(next_embedding), self.hnorm(hidden)), dim=-1))
        if attention_mask is not None:
            if not bool(attention_mask.all()):
                rows = []
                for row in range(hidden.shape[0]):
                    layout = _decoder_input((0, hidden.shape[1]), attention_mask[row:row + 1], 0, hidden.shape[1])
                    rows.append(self._attention(hidden[row:row + 1], cu_seq_lens=layout.offsets,
                                                document_lengths=layout.document_lengths, **kwargs))
                update = torch.cat(rows)
            else:
                update = self._attention(hidden, **kwargs)
        else:
            update = self._attention(hidden, **kwargs)
        hidden = hidden + update
        return self.shared_head.norm(hidden + self.mlp(self.post_attention_layernorm(hidden)))


    def _attention(self, hidden: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return self.self_attn(self.input_layernorm(hidden), **kwargs)[0]


class Glm5NextTextModel(Glm5NextPreTrainedModel):
    """Build the complete training decoder and its MTP layer."""

    def __init__(self, config: Glm5NextTextConfig, *, context: Any = None) -> None:
        """Construct the mixed decoder and the additional MTP layer."""
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Glm5NextTextDecoderLayer(config, layer_idx, context=context)
             for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = hf.Glm5NextTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.hc_head = hf.Glm5NextTextHyperHead()

        # Initialize weights and apply final processing
        if config.num_nextn_predict_layers != 1:
            raise ValueError("GLM training expects one MTP layer")
        self.layers.append(Glm5NextMTP(config, context=context))
        self.post_init()

    def _forward_decoder(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if use_cache or past_key_values is not None:
            raise ValueError("GLM training requires use_cache=False and no cache state")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if attention_mask is not None and not isinstance(attention_mask, dict):
            raise ValueError("Use packed document metadata for padding")
        causal_mask_mapping = {"indexed_attention": None, "linear_attention": None}
        kwargs.pop("mm_token_type_ids", None)
        kwargs.pop("return_dict", None)

        hidden_states = inputs_embeds.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()

        topk_indices = None
        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states, topk_indices = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_ids=position_ids,
                # Key change using NoPE
                position_embeddings=None,
                input_ids=input_ids,
                past_key_values=past_key_values,
                prev_topk_indices=topk_indices,
                **kwargs,
            )

        hidden_states = self.norm(self.hc_head(hidden_states))
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=past_key_values)

    @capture_outputs
    def forward(
        self, input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None, past_key_values: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None, use_cache: bool | None = None,
        packed_layout: DecoderInput | None = None, hp_mtp: MtpInputs | None = None, **kwargs: Any,
    ) -> MoeModelOutputWithPast:
        """Execute the decoder and expose media-fused embeddings to MTP.

        Args:
            input_ids: Input token IDs.
            attention_mask: Optional token validity mask.
            position_ids: Optional token positions.
            past_key_values: Unsupported cached state; must be None for training.
            inputs_embeds: Token embeddings, mutually exclusive with input IDs.
            use_cache: Must be false for training.
            packed_layout: Global document boundaries and local query interval.
            hp_mtp: Optional per-forward capture of fused embeddings and trunk output.
            **kwargs: Additional model or kernel options.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache or past_key_values is not None:
            raise ValueError("GLM training requires use_cache=False and no cache state")
        if packed_layout is not None:
            outputs = self._forward_packed(
                packed_layout, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                position_ids=position_ids, **kwargs,
            )
        elif attention_mask is not None:
            if isinstance(attention_mask, dict):
                attention_mask = attention_mask["indexed_attention"]
            rows = []
            for row in range(inputs_embeds.shape[0]):
                layout = _decoder_input((0, inputs_embeds.shape[1]), attention_mask[row:row + 1],
                                        0, inputs_embeds.shape[1])
                rows.append(self._forward_packed(
                    layout, inputs_embeds=inputs_embeds[row:row + 1], attention_mask=None, **kwargs,
                ).last_hidden_state)
            outputs = MoeModelOutputWithPast(last_hidden_state=torch.cat(rows))
        else:
            outputs = self._forward_decoder(inputs_embeds=inputs_embeds, position_ids=position_ids, **kwargs)
        if hp_mtp is not None:
            hp_mtp.embedding = inputs_embeds
            hp_mtp.hidden = outputs.last_hidden_state
        return outputs

    def packed_attention_inputs(self, layout: DecoderInput) -> dict[str, tuple[int, ...]]:
        """Return shared packed metadata for recurrent and sparse attention.

        Args:
            layout: Global document layout and the local query interval.

        Returns:
            Global document offsets and valid lengths for both attention families.
        """
        return {"cu_seq_lens": layout.offsets, "document_lengths": layout.document_lengths}

    def _forward_packed(
        self, layout: DecoderInput, *, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None = None, **kwargs: Any,
    ) -> MoeModelOutputWithPast:
        del attention_mask
        query = slice(layout.start, layout.stop)
        # Transformers can forward the processor field alongside already fused embeddings.
        kwargs.pop("mm_token_type_ids", None)
        if position_ids is not None and position_ids.shape[-1] == inputs_embeds.shape[1]:
            position_ids = position_ids[..., query]
        return self._forward_decoder(
            inputs_embeds=inputs_embeds[:, query], position_ids=position_ids,
            **self.packed_attention_inputs(layout), **kwargs,
        )


class Glm5NextModel(Glm5NextPreTrainedModel):
    """Fuse visual tokens with the parallel training decoder."""

    def __init__(self, config: Glm5NextConfig, *, context: Any = None) -> None:
        """Construct optimized vision and text towers with stable checkpoint names."""
        super().__init__(config)
        self.visual = Glm5NextVisionModel(config.vision_config)
        rotary = self.visual.rotary_pos_emb
        with torch.device("cpu"):
            inv_freq, _ = rotary.compute_axial_rope_parameters(config.vision_config)
        for name in ("inv_freq", "original_inv_freq"):
            register_rebuildable_buffer(rotary, name, value=inv_freq)
        mesh = (context or {}).get("mesh")
        self.cp = CPContext(mesh.cp_mesh) if mesh is not None and mesh.cp_size > 1 else None
        self.language_model = Glm5NextTextModel(config.text_config, context=context)
        self.post_init()

    def prepare_training_inputs(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, int, int]:
        """Use the full input row on a single device.

        Args:
            input_ids: Input token IDs.
            attention_mask: Optional token validity mask.
        """
        if self.cp is None:
            return input_ids, attention_mask, 0, input_ids.shape[1]
        fields = input_ids if attention_mask is None else torch.cat((input_ids, attention_mask.to(input_ids)), dim=0)
        gathered, partition = self.cp.gather_sequence(fields)
        mask = gathered[1:].bool() if attention_mask is not None else None
        return gathered[:1], mask, partition.offset, partition.offset + input_ids.shape[1]


    @can_return_tuple
    def get_video_features(
        self,
        pixel_values_videos: torch.FloatTensor,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPast:
        # Same as in `Glm46V`
        # reshape video_grid_thw -> [b, 3] -> [1, h, w] * frames
        """Encode video frames and split their pooled visual tokens.

        Args:
            pixel_values_videos: Flattened video-frame patches.
            video_grid_thw: Temporal and spatial sizes of each video.
            **kwargs: Additional model or kernel options.
        """
        t = video_grid_thw[:, 0]
        hw = video_grid_thw[:, 1:]
        # repeat each (h,w) row `t` times
        flattened_hw = torch.repeat_interleave(hw, t, dim=0)
        prefix_ones = video_grid_thw.new_ones(flattened_hw.shape[0], 1)
        flattened_video_grid_thw = torch.cat([prefix_ones, flattened_hw], dim=1)

        pixel_values_videos = pixel_values_videos.type(self.visual.dtype)
        vision_outputs = self.visual(pixel_values_videos, grid_thw=flattened_video_grid_thw, return_dict=True, **kwargs)
        split_sizes = (video_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        vision_outputs.pooler_output = torch.split(vision_outputs.pooler_output, split_sizes)
        return vision_outputs

    @can_return_tuple
    def get_image_features(
        self,
        pixel_values: torch.FloatTensor,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        """Encode images and split their pooled visual tokens.

        Args:
            pixel_values: Flattened image patches.
            image_grid_thw: Temporal and spatial sizes of each image.
            **kwargs: Additional model or kernel options.
        """
        pixel_values = pixel_values.type(self.visual.dtype)
        vision_outputs = self.visual(pixel_values, grid_thw=image_grid_thw, return_dict=True, **kwargs)
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        vision_outputs.pooler_output = torch.split(vision_outputs.pooler_output, split_sizes)

        return vision_outputs

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.FloatTensor,
        image_features: torch.FloatTensor | None = None,
        video_features: torch.FloatTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Obtain the placeholder mask and validate the number of image/video tokens.
        equal to the length of multimodal features. Mismatched lengths raise an error.

        Args:
            input_ids: Input token IDs.
            inputs_embeds: Token embeddings, mutually exclusive with input IDs.
            image_features: Optional image features to validate against placeholders.
            video_features: Optional video features to validate against placeholders.
        """
        if input_ids is None:
            special_mm_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_mm_mask = special_mm_mask.all(-1)
            video_start_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.video_start_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            video_start_mask = video_start_mask.all(-1)
            video_end_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.video_end_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            video_end_mask = video_end_mask.all(-1)
            in_video_span = video_start_mask.cumsum(-1) > video_end_mask.cumsum(-1)
        else:
            special_mm_mask = input_ids == self.config.image_token_id
            in_video_span = (input_ids == self.config.video_start_token_id).cumsum(-1) > (
                input_ids == self.config.video_end_token_id
            ).cumsum(-1)

        # Core difference to other VLMs as img token == vid token so we differentiate by start/end spans instead
        special_image_mask = special_mm_mask & ~in_video_span
        special_video_mask = special_mm_mask & in_video_span

        n_image_tokens = special_image_mask.sum()
        special_image_mask = special_image_mask.unsqueeze(-1).to(inputs_embeds.device)
        if image_features is not None:
            torch_compilable_check(
                n_image_tokens * inputs_embeds.shape[-1] == image_features.numel(),
                f"Image features and tokens differ: tokens={n_image_tokens}, "
                f"features={image_features.shape[0]}",
            )

        n_video_tokens = special_video_mask.sum()
        special_video_mask = special_video_mask.unsqueeze(-1).to(inputs_embeds.device)
        if video_features is not None:
            torch_compilable_check(
                n_video_tokens * inputs_embeds.shape[-1] == video_features.numel(),
                f"Video features and tokens differ: tokens={n_video_tokens}, "
                f"features={video_features.shape[0]}",
            )
        return special_image_mask, special_video_mask

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPast:
        """Execute the model block with explicit training inputs.

        Args:
            input_ids: Input token IDs.
            attention_mask: Optional token validity mask.
            position_ids: Optional token positions.
            past_key_values: Unsupported cached state; must be None for training.
            inputs_embeds: Token embeddings, mutually exclusive with input IDs.
            use_cache: Must be false for training.
            pixel_values: Flattened image patches.
            pixel_values_videos: Flattened video-frame patches.
            image_grid_thw: Temporal and spatial sizes of each image.
            video_grid_thw: Temporal and spatial sizes of each video.
            mm_encoder_outputs: Optional precomputed image and video encoder outputs.
            **kwargs: Additional model or kernel options.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if (pixel_values is not None or pixel_values_videos is not None) and mm_encoder_outputs is not None:
            raise ValueError(
                "You cannot specify both pixel_values/pixel_values_videos and mm_encoder_outputs at the same time"
            )

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        if mm_encoder_outputs.get("image") is None and pixel_values is not None:
            mm_encoder_outputs["image"] = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True, **kwargs
            )

        if mm_encoder_outputs.get("video") is None and pixel_values_videos is not None:
            mm_encoder_outputs["video"] = self.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True, **kwargs
            )

        if mm_encoder_outputs.get("image") is not None:
            image_embeds = torch.cat(mm_encoder_outputs["image"].pooler_output, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            image_mask, _ = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if mm_encoder_outputs.get("video") is not None:
            video_embeds = torch.cat(mm_encoder_outputs["video"].pooler_output, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            _, video_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            use_cache=use_cache,
            **kwargs,
        )

        # Only change is the output type to Moe
        return MoeModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )


@dataclass
class Glm5NextTrainingOutput(ModelOutput):
    """Named, token-weightable objectives and detached Trainer metrics."""

    loss: dict[str, torch.Tensor] | None = None
    logits: torch.Tensor | None = None
    extra_metrics: dict[str, torch.Tensor] | None = None


class Glm5NextForConditionalGeneration(Glm5NextPreTrainedModel, GenerationMixin):
    """Expose native GLM training with HF-compatible labeled calls and packed losses."""

    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    accepts_loss_kwargs = False
    _keys_to_ignore_on_load_unexpected = []
    _no_split_modules = [*Glm5NextPreTrainedModel._no_split_modules, "Glm5NextMTP"]  # pylint: disable=protected-access

    def __init__(self, config: Glm5NextConfig, *, context: Any = None) -> None:
        """Keep the HF output head and configure the additional training objectives."""
        super().__init__(config)
        self._hp_model_adapter_spec = MODEL_SPEC
        text = config.text_config
        for name in ("hp_indexer_loss_coeff", "hp_query_chunk_size"):
            if hasattr(config, name):
                setattr(text, name, getattr(config, name))
        mesh = (context or {}).get("mesh")
        axes = {axis: (context or {}).get(f"{axis}_size", getattr(mesh, f"{axis}_size", 1))
                for axis in ("tp", "cp", "pp")}
        if axes["tp"] != 1 or axes["pp"] != 1:
            raise ValueError("GLM training currently supports CP, EP and FSDP at TP1/PP1")
        if axes["cp"] > 1 and mesh is None:
            raise ValueError("GLM CP construction requires the job mesh in context")
        self.model = Glm5NextModel(config, context=context)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.router_aux_loss_coef = text.router_aux_loss_coef
        self.num_experts = text.num_local_experts
        self.num_experts_per_tok = text.num_experts_per_tok
        self.mtp_weight = getattr(config, "hp_mtp_weight", 0.1)
        self.ce_chunk_size = getattr(config, "hp_ce_chunk_size", 256)
        if not isfinite(self.mtp_weight) or self.mtp_weight < 0:
            raise ValueError("GLM MTP weight must be finite and nonnegative")
        if not isinstance(self.ce_chunk_size, int) or self.ce_chunk_size < 1:
            raise ValueError("GLM ce_chunk_size must be a positive integer")
        self.post_init()

    def get_image_features(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor | None = None, **kwargs: Any,
    ) -> BaseModelOutputWithPooling | tuple:
        """Expose the visual encoder through the standard HF model interface.

        Args:
            pixel_values: Flattened image patches.
            image_grid_thw: Temporal and spatial sizes of each image.
            **kwargs: Additional model or kernel options.
        """
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    def get_video_features(
        self, pixel_values_videos: torch.Tensor, video_grid_thw: torch.Tensor | None = None, **kwargs: Any,
    ) -> BaseModelOutputWithPooling | tuple:
        """Expose frame encoding through the standard HF model interface.

        Args:
            pixel_values_videos: Flattened video-frame patches.
            video_grid_thw: Temporal and spatial sizes of each video.
            **kwargs: Additional model or kernel options.
        """
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)

    def _forward_standard(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.FloatTensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        output_router_logits: bool | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | MoeCausalLMOutputWithPast:
        """Compute standard HF-compatible logits and labeled loss."""
        del mm_token_type_ids
        kwargs.pop("return_dict", None)
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.text_config.output_router_logits
        )

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            mm_encoder_outputs=mm_encoder_outputs,
            return_dict=True,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
            )

        aux_loss = None
        if output_router_logits:
            aux_loss = hf.load_balancing_loss_func(
                outputs.router_logits,
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
            )
            if labels is not None:
                loss += self.router_aux_loss_coef * aux_loss.to(loss.device)  # make sure to reside in the same device

        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )

    @classmethod
    def from_config(cls, config: Glm5NextConfig, **kwargs: Any) -> Glm5NextForConditionalGeneration:
        """Construct through HyperAutoModel's custom architecture entry point.

        Args:
            config: Model architecture and training configuration.
            **kwargs: Additional model or kernel options.
        """
        return cls._from_config(config, **kwargs)

    @can_return_tuple
    def forward(
        self, input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None, past_key_values: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None, labels: torch.Tensor | None = None,
        use_cache: bool | None = None, pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None, image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None, output_router_logits: bool | None = None,
        mm_token_type_ids: torch.Tensor | None = None, logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        *, shift_labels: torch.Tensor | None = None, mtp_labels: torch.Tensor | None = None,
        packed_doc_bounds: torch.Tensor | None = None, loss_normalizer: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> MoeCausalLMOutputWithPast | Glm5NextTrainingOutput:
        """Return HF-style labeled outputs or named packed training objectives.

        Packed targets are shifted before CP slicing. Training components do not
        implement incremental decoding; use Transformers for cached generation.

        Args:
            input_ids: Input token IDs.
            attention_mask: Optional token validity mask.
            position_ids: Optional token positions.
            past_key_values: Unsupported cached state; must be None for training.
            inputs_embeds: Token embeddings, mutually exclusive with input IDs.
            labels: Unshifted labels for ordinary labeled calls.
            use_cache: Must be false for training.
            pixel_values: Flattened image patches.
            pixel_values_videos: Flattened video-frame patches.
            image_grid_thw: Temporal and spatial sizes of each image.
            video_grid_thw: Temporal and spatial sizes of each video.
            output_router_logits: Whether to expose router logits and balancing loss.
            mm_token_type_ids: Optional processor-provided modality tags.
            logits_to_keep: Token positions whose vocabulary logits are returned.
            mm_encoder_outputs: Optional precomputed image and video encoder outputs.
            shift_labels: Pre-shifted next-token targets, local to the CP shard.
            mtp_labels: Pre-shifted MTP targets, local to the CP shard.
            packed_doc_bounds: Global cumulative packed document offsets.
            loss_normalizer: Global valid-target counts for the LM and MTP objectives.
            **kwargs: Additional model or kernel options.
        """
        if use_cache or past_key_values is not None or kwargs.get("cache") is not None:
            raise ValueError("GLM training requires use_cache=False and no cache state")
        arguments = {
            "input_ids": input_ids, "attention_mask": attention_mask, "position_ids": position_ids,
            "past_key_values": past_key_values, "inputs_embeds": inputs_embeds, "labels": labels,
            "use_cache": use_cache, "pixel_values": pixel_values, "pixel_values_videos": pixel_values_videos,
            "image_grid_thw": image_grid_thw, "video_grid_thw": video_grid_thw,
            "output_router_logits": output_router_logits, "mm_token_type_ids": mm_token_type_ids,
            "mm_encoder_outputs": mm_encoder_outputs, **kwargs,
        }
        if any(value is not None for value in (shift_labels, mtp_labels, packed_doc_bounds, loss_normalizer)):
            if inputs_embeds is not None:
                raise ValueError("Packed GLM training requires input_ids for CP and modality fusion")
            arguments.pop("inputs_embeds")
            return self._forward_packed(
                shift_labels=shift_labels, mtp_labels=mtp_labels, packed_doc_bounds=packed_doc_bounds,
                loss_normalizer=loss_normalizer, **arguments,
            )
        arguments["logits_to_keep"] = logits_to_keep
        if labels is None or not self.training or not self.mtp_weight or labels.shape[1] <= 2:
            return self._forward_standard(**arguments)
        return self._forward_with_mtp(arguments, labels)

    def _forward_with_mtp(self, kwargs: dict, labels: torch.Tensor) -> Any:
        captured = MtpInputs()
        mask = kwargs.get("attention_mask")
        if isinstance(mask, dict):
            mask = mask["indexed_attention"]
        outputs = self._forward_standard(**{**kwargs, "hp_mtp": captured, "return_dict": True})
        next_embedding = torch.zeros_like(captured.embedding)
        next_embedding[:, :-1] = captured.embedding[:, 1:]
        valid = torch.ones_like(labels, dtype=torch.bool) if mask is None else mask.bool()
        targets = torch.full_like(labels, IGNORE_INDEX)
        targets[:, :-2] = labels[:, 2:].masked_fill(~(valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]), IGNORE_INDEX)
        hidden = self.model.language_model.layers[-1](captured.hidden, next_embedding, valid)
        mtp_sum = chunked_cross_entropy(hidden, targets, self.lm_head.weight, self.ce_chunk_size)
        outputs.loss = outputs.loss + self.mtp_weight * mtp_sum / targets.ne(IGNORE_INDEX).sum().clamp_min(1)
        return outputs

    def _forward_packed(
        self, input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None, *, shift_labels: torch.Tensor | None, mtp_labels: torch.Tensor | None,
        packed_doc_bounds: torch.Tensor | None,
        loss_normalizer: torch.Tensor | None, use_cache: bool | None = None, **kwargs: Any,
    ) -> Glm5NextTrainingOutput:
        if input_ids is None or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("GLM packed training requires one input row")
        if use_cache or kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None:
            raise ValueError("GLM packed training requires use_cache=False and no cache state")
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError("GLM attention_mask must have the same shape as input_ids")
        if (shift_labels is None) != (mtp_labels is None):
            raise ValueError("GLM requires both pre-shifted targets when either is provided")
        input_ids, attention_mask, start, stop = self.model.prepare_training_inputs(input_ids, attention_mask)
        offsets = document_bounds(input_ids.shape[1], packed_doc_bounds)
        layout = _decoder_input(offsets, attention_mask, start, stop)
        captured = MtpInputs()
        kwargs.pop("return_dict", None)
        hidden = self.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, packed_layout=layout, hp_mtp=captured,
            return_dict=True, **kwargs,
        ).last_hidden_state
        if labels is None and shift_labels is None:
            return Glm5NextTrainingOutput(logits=self.lm_head(hidden))
        if shift_labels is None:
            if (start, stop) != (0, input_ids.shape[1]):
                raise ValueError("GLM context parallelism requires targets aligned before sharding")
            if attention_mask is not None:
                labels = labels.masked_fill(~attention_mask.bool(), IGNORE_INDEX)
            shift_labels = future_positions(labels, layout.offsets, 1, IGNORE_INDEX)
            mtp_labels = future_positions(labels, layout.offsets, 2, IGNORE_INDEX)
        next_embedding = future_positions(captured.embedding, layout.offsets, 1, 0)[:, start:stop]
        prediction = self._predict_packed_mtp(hidden, next_embedding, layout)
        return self._losses(hidden, prediction, shift_labels, mtp_labels, loss_normalizer)

    def _predict_packed_mtp(
        self, hidden: torch.Tensor, next_embedding: torch.Tensor, layout: DecoderInput,
    ) -> torch.Tensor:
        language_model = self.model.language_model
        mtp = language_model.layers[-1]
        return mtp(hidden, next_embedding, **language_model.packed_attention_inputs(layout))

    def _losses(
        self, hidden: torch.Tensor, prediction: torch.Tensor, shift_labels: torch.Tensor,
        mtp_labels: torch.Tensor, normalizer: torch.Tensor | None,
    ) -> Glm5NextTrainingOutput:
        main_sum = chunked_cross_entropy(hidden, shift_labels, self.lm_head.weight, self.ce_chunk_size)
        mtp_sum = chunked_cross_entropy(prediction, mtp_labels, self.lm_head.weight, self.ce_chunk_size)
        lm_tokens = shift_labels.ne(IGNORE_INDEX).sum()
        mtp_tokens = mtp_labels.ne(IGNORE_INDEX).sum()
        if normalizer is None:
            normalizer = torch.stack((lm_tokens, mtp_tokens))
        lm_norm, mtp_norm = normalizer.expand(2).clamp_min(1).unbind()
        return Glm5NextTrainingOutput(
            loss={
                "foundation_loss": main_sum / lm_norm,
                "foundation_loss_mtp": mtp_sum * self.mtp_weight / mtp_norm,
            },
            extra_metrics={
                "glm_lm_tokens": lm_tokens.float(),
                "glm_mtp_tokens": mtp_tokens.float(),
            },
        )


def _sharding(*, model: nn.Module, context: Any) -> dict[str, ModuleShardingSpec]:
    """Own replicated GLM parameters outside module-family sharding boundaries."""
    if context.axis_sizes.get("tp", 1) != 1 or context.axis_sizes.get("pp", 1) != 1:
        raise ValueError("GLM training currently requires TP1/PP1")
    cp = model.model.cp
    if context.axis_sizes.get("cp", 1) != (1 if cp is None else cp.size):
        raise ValueError("Construct GLM with load_model so CP receives the job context before sharding")
    owned = {id(parameter) for boundary in collect_family_modules(model)
             if boundary.info.resolved.sharding is not None for parameter in boundary.module.parameters()}
    return {"": ModuleShardingSpec(
        params={name: {} for name, parameter in model.named_parameters() if id(parameter) not in owned},
        in_src={}, in_dst={}, out_src={}, out_dst={}, is_boundary=False,
    )}


def _fsdp_wrap_modules(model: Any) -> tuple[str, ...]:
    """Expose decoder, MTP and vision execution units to the common FSDP planner."""
    return (
        *(f"model.visual.blocks.{index}" for index in range(len(model.model.visual.blocks))),
        *(f"model.language_model.layers.{index}" for index in range(len(model.model.language_model.layers))),
    )


def _fsdp_excluded_subtrees(model: Any) -> tuple[str, ...]:
    """Reuse the declared vision and decoder units without automatic discovery."""
    del model
    return ("model.visual", "model.language_model")


def _fsdp_order(model: Any, selected: tuple[str, ...]) -> tuple[str, ...]:
    """Prefetch vision before the language decoder whenever both are present."""
    order = _fsdp_wrap_modules(model)
    return tuple(name for name in order if name in selected) + tuple(name for name in selected if name not in order)


MODEL_SPEC = ModelAdapterSpec(
    architecture=TRAINING_ARCHITECTURE,
    model_type="glm5_next",
    sharding=_sharding,
    fsdp_wrap_modules=_fsdp_wrap_modules,
    fsdp_excluded_subtrees=_fsdp_excluded_subtrees,
    fsdp_execution_order=_fsdp_order,
)

register_custom_model(
    TRAINING_ARCHITECTURE,
    "hyper_parallel.models.glm5_next.modeling_glm5_next",
    "Glm5NextForConditionalGeneration",
)


def load_config(
    config_path: str, *, mtp_weight: float = 0.1, ce_chunk_size: int = 256,
    indexer_loss_coeff: float = 0.01, query_chunk_size: int = 128,
) -> Glm5NextConfig:
    """Read local config and configure model-owned training options.

    Args:
        config_path: Path to a local GLM config file or its parent directory.
        mtp_weight: Contribution of the MTP objective.
        ce_chunk_size: Maximum number of token rows scored per vocabulary projection.
        indexer_loss_coeff: KPool indexer distillation coefficient.
        query_chunk_size: Maximum sparse attention query rows per chunk.
    """
    path = Path(config_path).expanduser()
    path = path / "config.json" if path.is_dir() else path
    config = Glm5NextConfig.from_json_file(str(path))
    config.architectures = [TRAINING_ARCHITECTURE]
    config._attn_implementation = "eager"  # pylint: disable=protected-access
    config._experts_implementation = "eager"  # pylint: disable=protected-access
    config.text_config.use_cache = False
    config.text_config.hp_indexer_loss_coeff = indexer_loss_coeff
    config.text_config.hp_query_chunk_size = query_chunk_size
    config.hp_mtp_weight = mtp_weight
    config.hp_ce_chunk_size = ce_chunk_size
    return config


def load_model(
    config_path: str | None = None, *, checkpoint_path: str | None = None,
    mtp_weight: float = 0.1, ce_chunk_size: int = 256,
    indexer_loss_coeff: float = 0.01, query_chunk_size: int = 128, trust_remote_code: bool = False,
    **kwargs: Any,
) -> Glm5NextForConditionalGeneration:
    """Create a scratch or pretrained GLM using the ordinary VLM Trainer path.

    Args:
        config_path: Optional local config for training from scratch.
        checkpoint_path: Optional local checkpoint directory for pretrained training.
        mtp_weight: Weight of the MTP objective.
        ce_chunk_size: Maximum number of token rows scored per vocabulary projection.
        indexer_loss_coeff: KPool indexer distillation coefficient.
        query_chunk_size: Maximum sparse attention query rows per chunk.
        trust_remote_code: Must be false for the local Transformers implementation.
        **kwargs: HyperAutoModel build options.
    """
    if trust_remote_code:
        raise ValueError("GLM training uses the local Transformers implementation")
    if (config_path is None) == (checkpoint_path is None):
        raise ValueError("Supply either a local GLM scratch config or a local checkpoint directory")
    setup = kwargs.get("distributed_setup")
    if setup is not None:
        mesh = setup.mesh_context
        if mesh.tp_size != 1 or mesh.pp_size != 1:
            raise ValueError("GLM training currently supports CP, EP and FSDP at TP1/PP1")
    if checkpoint_path is not None:
        directory = Path(checkpoint_path).expanduser().resolve()
        if not (directory / "config.json").is_file():
            raise FileNotFoundError(f"GLM checkpoint config does not exist: {directory}")
        return HyperAutoModelForImageTextToText.from_pretrained(
            str(directory), attn_implementation="eager", model_factory=Glm5NextForConditionalGeneration,
            model_spec=MODEL_SPEC,
            local_files_only=True, config_overrides={
                "architectures": [TRAINING_ARCHITECTURE], "hp_mtp_weight": mtp_weight,
                "hp_ce_chunk_size": ce_chunk_size,
                "hp_indexer_loss_coeff": indexer_loss_coeff,
                "hp_query_chunk_size": query_chunk_size,
            }, **kwargs,
        )
    config = load_config(config_path, mtp_weight=mtp_weight, ce_chunk_size=ce_chunk_size,
                         indexer_loss_coeff=indexer_loss_coeff, query_chunk_size=query_chunk_size)
    return HyperAutoModelForImageTextToText.from_config(
        config, attn_implementation="eager", model_factory=Glm5NextForConditionalGeneration,
        model_spec=MODEL_SPEC, **kwargs,
    )
