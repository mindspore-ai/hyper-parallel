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
"""Kimi K3 training graph assembled directly from HyperParallel module families."""
from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from typing import Any, Optional

import torch
from torch import Tensor, nn
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from hyper_parallel.components.checkpoint import ConcatenateWithSections
from hyper_parallel.components.checkpoint.weight_conversion import WeightConverter, WeightRenaming
from hyper_parallel.components.modules import (
    AttentionResidual, CausalLMHead, GatedMultiLatentAttention, KimiDeltaAttention, MLP, RMSNorm,
)
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models.kimi_k3.components.latent_moe import KimiLatentMoE
from hyper_parallel.models.kimi_k3.components.spatial_patch_projection import SpatialPatchProjection
from hyper_parallel.models.kimi_k3.components.vision import TemporalVisionTransformer
from hyper_parallel.models.kimi_k3.packed_runtime import align_targets

Context = Optional[Mapping[str, Any]]


class KimiDecoderLayer(nn.Module):
    """Choose a token mixer and a feed-forward branch for one global layer index."""

    def __init__(self, config: Any, layer_idx: int, *, context: Context = None) -> None:
        """Build the attention, feed-forward and residual modules for this layer."""
        super().__init__()
        self.layer_idx = layer_idx
        self.is_linear_attn = config.is_kda_layer(layer_idx)
        width = config.hidden_size
        norm = {"hidden_size": width, "eps": config.rms_norm_eps, "context": context}
        if self.is_linear_attn:
            kda = config.linear_attn_config
            self.self_attn = KimiDeltaAttention(
                hidden_size=width, num_heads=kda["num_heads"], head_k_dim=kda["head_dim"],
                head_v_dim=kda["head_dim"], conv_kernel_size=kda["short_conv_kernel_size"],
                gate_lower_bound=kda["gate_lower_bound"], use_full_rank_gate=kda["use_full_rank_gate"],
                rms_norm_eps=config.rms_norm_eps, layer_idx=layer_idx, context=context, ulysses_degree=None,
            )
        else:
            if not (config.mla_use_nope and config.mla_use_output_gate):
                raise ValueError("K3 full attention requires output-gated NoPE MLA")
            mla = copy(config)
            mla.layer_idx = layer_idx
            mla.dtype = None
            # The released Q/KV bottlenecks use a fixed epsilon, independent of the decoder.
            mla.rms_norm_eps = 1e-6
            self.self_attn = GatedMultiLatentAttention(config=mla, context=context)

        self.is_moe = (config.num_experts is not None and layer_idx >= config.first_k_dense_replace
                       and layer_idx % getattr(config, "moe_layer_freq", 1) == 0)
        if self.is_moe:
            self.block_sparse_moe = KimiLatentMoE(config=config, context=context)
        else:
            self.mlp = MLP(config=config, context=context)
        self.input_layernorm = RMSNorm(**norm)
        self.post_attention_layernorm = RMSNorm(**norm)
        self.block_size = getattr(config, "attn_res_block_size", None)
        if self.block_size is not None:
            if self.block_size < 1:
                raise ValueError("K3 attn_res_block_size must be positive")
            self.self_attention_res = AttentionResidual(config=config, context=context)
            self.mlp_res = AttentionResidual(config=config, context=context)
            if layer_idx == 0:
                # The empty initial history bypasses these two checkpointed parameters.
                self.self_attention_res.requires_grad_(False)

    def forward(
        self, hidden_states: Tensor, *, block_residual: Tensor | None = None,
        attention_mask: Tensor | None = None, router_padding_mask: Tensor | None = None,
        packed_sequence_info: Any = None, cu_seq_lens_q: tuple[int, ...] | None = None,
        cu_seq_lens_k: tuple[int, ...] | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Update the prefix and carry differentiable block history across layer and PP cuts."""
        prefix = hidden_states
        if self.block_size is not None:
            if block_residual is None:
                raise ValueError("K3 AttnRes requires a history tensor")
            if block_residual.shape[2]:
                hidden_states = self.self_attention_res(prefix, block_residual)
            if self.layer_idx % self.block_size == 0:
                block_residual = torch.cat((block_residual, prefix.unsqueeze(2)), dim=2)
                prefix = None

        states = self.input_layernorm(hidden_states)
        if self.is_linear_attn:
            attention = self.self_attn(states, attention_mask=attention_mask, packed_sequence_info=packed_sequence_info)
        else:
            attention, _ = self.self_attn(states, attention_mask=attention_mask,
                                          cu_seq_lens_q=cu_seq_lens_q, cu_seq_lens_k=cu_seq_lens_k)
        prefix = attention if prefix is None else prefix + attention
        states = prefix
        if self.block_size is not None:
            states = self.mlp_res(prefix, block_residual)
        states = self.post_attention_layernorm(states)
        if self.is_moe:
            states = self.block_sparse_moe(states, padding_mask_T=router_padding_mask)
        else:
            states = self.mlp(states)
        return prefix + states, block_residual


class KimiLinearModel(nn.Module):
    """One decoder loop shared by local execution and contiguous pipeline stages."""

    def __init__(self, config: Any, *, context: Context = None) -> None:
        """Create the embedding, indexed decoder layers and final normalization."""
        super().__init__()
        self.config = config
        self.pipeline_partition = None
        self.gradient_checkpointing = False
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            KimiDecoderLayer(config, i, context=context) for i in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(hidden_size=config.hidden_size, eps=config.rms_norm_eps, context=context)
        self.use_attn_residuals = getattr(config, "attn_res_block_size", None) is not None
        if self.use_attn_residuals:
            self.output_attn_res = AttentionResidual(config=config, context=context)

    def forward(
        self, input_ids: Tensor | None = None, *, inputs_embeds: Tensor | None = None,
        pipeline_inputs: tuple[Tensor, ...] = (), **layer_inputs: Any,
    ) -> BaseModelOutputWithPast | tuple[Tensor, ...]:
        """Receive the local stage input and return activations or the normalized final hidden state."""
        partition = self.pipeline_partition
        first = partition is None or partition.is_first
        expected = 0 if first else 1 + int(self.use_attn_residuals)
        if len(pipeline_inputs) != expected:
            raise ValueError(f"K3 pipeline stage requires {expected} activation tensors")
        history = None
        if first:
            if (input_ids is None) == (inputs_embeds is None):
                raise ValueError("Provide exactly one of input_ids or inputs_embeds")
            hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            if self.use_attn_residuals:
                history = hidden.new_zeros(*hidden.shape[:2], 0, hidden.shape[-1])
        else:
            hidden = pipeline_inputs[0]
            if self.use_attn_residuals:
                # PP carries [B*S, N, H]. The family shards the explicit sequence axis.
                history = pipeline_inputs[1].unflatten(0, hidden.shape[:2])

        for layer in self.layers.children():
            hidden, history = layer(hidden, block_residual=history, **layer_inputs)
        if partition is not None and not partition.is_last:
            return (hidden, history.flatten(0, 1)) if self.use_attn_residuals else (hidden,)
        if self.use_attn_residuals:
            hidden = self.output_attn_res(hidden, history)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden))


class KimiLinearForCausalLM(nn.Module):
    """Language backbone, vocabulary projection and token-normalized causal objective."""

    def __init__(self, config: Any, *, context: Context = None) -> None:
        """Build the language stack and its vocabulary head."""
        super().__init__()
        self.config = config
        self.model = KimiLinearModel(config, context=context)
        self.lm_head = CausalLMHead(config=config, context=context)

    def forward(
        self, *, labels: Tensor | None = None, shift_labels: Tensor | None = None,
        attention_mask: Tensor | None = None, router_padding_mask: Tensor | None = None,
        packed_sequence_info: Any = None, cu_seq_lens_q: tuple[int, ...] | None = None,
        cu_seq_lens_k: tuple[int, ...] | None = None, **inputs: Any,
    ) -> CausalLMOutputWithPast | tuple[Tensor, ...]:
        """Use the same document boundaries for attention and unshifted targets."""
        if router_padding_mask is None and attention_mask is not None and attention_mask.ndim == 2:
            router_padding_mask = ~attention_mask.bool()
        offsets = packed_sequence_info.global_offsets if packed_sequence_info is not None else None
        body = self.model(
            **inputs, packed_sequence_info=packed_sequence_info, router_padding_mask=router_padding_mask,
            attention_mask=attention_mask if offsets is None else None,
            cu_seq_lens_q=offsets if cu_seq_lens_q is None else cu_seq_lens_q,
            cu_seq_lens_k=offsets if cu_seq_lens_k is None else cu_seq_lens_k,
        )
        if self.lm_head is None:
            return body
        if shift_labels is None and labels is not None:
            if offsets and (packed_sequence_info.start or packed_sequence_info.end != offsets[-1]):
                raise ValueError("CP requires shift_labels aligned before sequence sharding")
            shift_labels = align_targets(labels, offsets or ())
        logits = self.lm_head(body.last_hidden_state)
        loss = None
        if shift_labels is not None:
            loss = ForCausalLMLoss(logits, labels, self.config.vocab_size, shift_labels=shift_labels,
                                   num_items_in_batch=shift_labels.ne(-100).sum().clamp_min(1))
        return CausalLMOutputWithPast(logits=logits, loss=loss)


def _checkpoint_conversions(decoder: KimiLinearModel) -> list[WeightConverter | WeightRenaming]:
    """Map source projections and numbered experts to the directly constructed storage."""
    conversions = []
    if decoder.use_attn_residuals:
        for name in ("self_attention_res", "mlp_res", "output_attn_res"):
            for source, target in (("proj.weight", "projection"), ("norm.weight", "norm_weight")):
                rename = WeightRenaming(source_patterns=f"{name}_{source}", target_patterns=f"{name}.{target}")
                rename.scope_prefix = "language_model.model"
                conversions.append(rename)
    for index, layer in enumerate(decoder.layers):
        prefix = f"language_model.model.layers.{index}"
        if not layer.is_linear_attn:
            config = decoder.config
            sections = (config.q_lora_rank, config.kv_lora_rank + config.qk_rope_head_dim)
            converter = WeightConverter(
                source_patterns=["q_a_proj.weight", "kv_a_proj_with_mqa.weight"],
                target_patterns="linear_qkv.weight", operations=[ConcatenateWithSections(sections=sections, dim=0)],
            )
            converter.scope_prefix = f"{prefix}.self_attn"
            conversions.append(converter)
        if layer.is_moe:
            for converter in layer.block_sparse_moe.make_transforms():
                converter.scope_prefix = f"{prefix}.block_sparse_moe"
                conversions.append(converter)
    return conversions


class KimiK3ForConditionalGeneration(nn.Module):
    """K3 training model with a replicated temporal vision path and a partitionable language path."""

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> "KimiK3ForConditionalGeneration":
        """Build the registered model before HP resolves the job's parallel components.

        Args:
            config: K3 configuration with text and vision settings.
            **kwargs: Optional construction context and unused loader options.
        """
        return cls(config, context=kwargs.get("context"))

    def __init__(self, config: Any, *, context: Context = None) -> None:
        """Compose the temporal vision tower, projector and causal language model."""
        super().__init__()
        self.config = config
        text = copy(config.text_config)
        if text.hidden_act != "situ":
            raise ValueError("K3 requires SiTU feed-forward layers")
        text.dtype = None
        self.vision_tower = TemporalVisionTransformer(config=config, context=context)
        self.mm_projector = SpatialPatchProjection(config=config, context=context)
        self.language_model = KimiLinearForCausalLM(text, context=context)
        self._weight_conversions = _checkpoint_conversions(self.language_model.model)

    def get_input_embeddings(self) -> nn.Embedding:
        """Return the vocabulary embedding owned by the input stage."""
        return self.language_model.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        """Return the vocabulary projection owned by the final stage."""
        return self.language_model.lm_head

    @torch.no_grad()
    def initialize_weights(self) -> None:
        """Initialize ordinary leaves before HP resets family-owned parameters on their final shards."""
        std = self.config.text_config.initializer_range
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=std)
                padding_idx = module.padding_idx
                # TP localizes the forward index, while DTensor indexing uses global vocabulary rows.
                if isinstance(module.weight, DTensor) and module is self.get_input_embeddings():
                    padding_idx = self.config.text_config.pad_token_id
                if padding_idx is not None:
                    module.weight[padding_idx].zero_()
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _embed_packed_media(
        self, embeds: Tensor, pixels: Tensor | None, grid: Tensor | None, indices: Tensor,
    ) -> Tensor:
        """Use global image rows with the CP-local token-to-feature mapping."""
        if (pixels is None) != (grid is None):
            raise ValueError("K3 requires pixel_values and image_grid_thw together")
        if grid is None:
            # Text-only VLM ranks must participate in the same visual FSDP collectives.
            vision = self.config.vision_config
            height, width = vision.merge_kernel_size
            grid = torch.tensor([[1, height, width]], device="cpu")
            pixels = embeds.new_zeros((height * width, 3, vision.patch_size, vision.patch_size))
        dtype = self.vision_tower.patch_embed.proj.weight.dtype
        vision_features = self.vision_tower(pixels.to(dtype), grid.cpu())
        features = torch.cat(self.mm_projector(vision_features), dim=0)
        indices = indices.to(features.device)
        visual = features.index_select(0, indices.clamp_min(0).flatten()).view_as(embeds)
        return torch.where(indices.view(*embeds.shape[:2], 1) >= 0, visual.to(embeds.dtype), embeds)

    def forward(
        self, input_ids: Tensor | None = None, *, inputs_embeds: Tensor | None = None,
        pixel_values: Tensor | None = None, image_grid_thw: Tensor | None = None,
        image_feature_indices: Tensor | None = None, attention_mask: Tensor | None = None,
        router_padding_mask: Tensor | None = None, labels: Tensor | None = None, shift_labels: Tensor | None = None,
        packed_sequence_info: Any = None, cu_seq_lens_q: tuple[int, ...] | None = None,
        cu_seq_lens_k: tuple[int, ...] | None = None, pipeline_inputs: tuple[Tensor, ...] = (),
        use_cache: bool = False, past_key_values: Any = None, **_kwargs: Any,
    ) -> CausalLMOutputWithPast | tuple[Tensor, ...]:
        """Fuse pre-expanded image tokens on the input stage and run the language model."""
        if use_cache or past_key_values is not None:
            raise ValueError("K3 training does not support cached decoding")
        # Text-only ranks in a mixed batch also receive indices, all set to -1.
        if self.vision_tower is not None and (image_feature_indices is not None or pixel_values is not None):
            if image_feature_indices is None:
                raise ValueError("K3 images require expanded tokens and image_feature_indices from KimiK3PackedRuntime")
            if inputs_embeds is None:
                inputs_embeds = self.get_input_embeddings()(input_ids)
            inputs_embeds = self._embed_packed_media(
                inputs_embeds, pixel_values, image_grid_thw, image_feature_indices,
            )
            input_ids = None

        return self.language_model(
            input_ids=input_ids, inputs_embeds=inputs_embeds, labels=labels, shift_labels=shift_labels,
            pipeline_inputs=pipeline_inputs, attention_mask=attention_mask, router_padding_mask=router_padding_mask,
            packed_sequence_info=packed_sequence_info, cu_seq_lens_q=cu_seq_lens_q, cu_seq_lens_k=cu_seq_lens_k,
        )


def load_model(pretrained_model_name_or_path: str, **kwargs: Any) -> nn.Module:
    """Build K3 from a Hugging Face model ID or a local model directory.

    Args:
        pretrained_model_name_or_path: Hugging Face repository ID or local path.
        **kwargs: Trainer settings, including config_overrides and load_base_model.

    Returns:
        The registered K3 model with the requested training infrastructure.
    """
    return HyperAutoModelForCausalLM.from_pretrained(pretrained_model_name_or_path, **kwargs)
