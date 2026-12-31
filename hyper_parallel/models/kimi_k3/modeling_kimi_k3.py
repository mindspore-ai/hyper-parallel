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
from hyper_parallel.core.tensor_parallel.loss_parallel import is_loss_parallel_active
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderLocalInputs
from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelPlan
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models._transformers.loss_parallel import causal_lm_loss_parallel
from hyper_parallel.models.kimi_k3.components.encoder_parallel import merge_encoder_features, merge_mpipe_features
from hyper_parallel.models.kimi_k3.components.latent_moe import KimiLatentMoE
from hyper_parallel.models.kimi_k3.components.mtp import MTPInputs, build_k3_mtp
from hyper_parallel.models.kimi_k3.components.spatial_patch_projection import SpatialPatchProjection
from hyper_parallel.models.kimi_k3.components.vision import TemporalVisionTransformer, prepare_media_inputs, project_media
from hyper_parallel.models.kimi_k3.data.packed_runtime import (
    decoder_attention_inputs, expand_media_placeholders, supervised_targets,
)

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
            # Absent or empty keeps post-exchange convolution. A state-only request uses the family's degree 1.
            kda_cp = getattr(config, "kda_cp", None) or {"ulysses_degree": None}
            self.self_attn = KimiDeltaAttention(
                hidden_size=width, num_heads=kda["num_heads"], head_k_dim=kda["head_dim"],
                head_v_dim=kda["head_dim"], conv_kernel_size=kda["short_conv_kernel_size"],
                gate_lower_bound=kda["gate_lower_bound"], use_full_rank_gate=kda["use_full_rank_gate"],
                rms_norm_eps=config.rms_norm_eps, layer_idx=layer_idx, context=context, **kda_cp,
            )
        else:
            if not (config.mla_use_nope and config.mla_use_output_gate):
                raise ValueError("K3 full attention requires output-gated NoPE MLA")
            mla = copy(config)
            mla.layer_idx = layer_idx
            mla.dtype = None
            # The released Q/KV bottlenecks use a fixed epsilon, independent of the decoder.
            mla.rms_norm_eps = 1e-6
            mla_cp = getattr(config, "mla_cp", None) or {}
            self.self_attn = GatedMultiLatentAttention(config=mla, context=context, **mla_cp)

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


class KimiPredictionBlock(KimiDecoderLayer):
    """Expose the ordinary residual decoder's tensor output to MTPLayer."""

    def forward(self, hidden_states: Tensor, **kwargs: Any) -> Tensor:
        """The prediction block owns no AttnRes history."""
        return super().forward(hidden_states, **kwargs)[0]


class KimiLinearModel(nn.Module):
    """One decoder loop shared by local execution and contiguous pipeline stages."""

    def __init__(self, config: Any, *, context: Context = None) -> None:
        """Create the embedding, indexed decoder layers and final normalization."""
        super().__init__()
        self.config = config
        self.pipeline_partition = None
        self.carry_mtp_embeddings = False
        self.gradient_checkpointing = False
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            KimiDecoderLayer(config, i, context=context) for i in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(hidden_size=config.hidden_size, eps=config.rms_norm_eps, context=context)
        self.use_attn_residuals = getattr(config, "attn_res_block_size", None) is not None
        if self.use_attn_residuals:
            self.output_attn_res = AttentionResidual(config=config, context=context)

    def _stage_inputs(
        self, input_ids: Tensor | None, inputs_embeds: Tensor | None, pipeline_inputs: tuple[Tensor, ...],
    ) -> tuple[Tensor, Tensor | None]:
        """Build the initial states or unpack the previous pipeline stage's activations."""
        partition = self.pipeline_partition
        first = partition is None or partition.is_first
        expected = 0 if first else 1 + int(self.use_attn_residuals) + int(self.carry_mtp_embeddings)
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
        return hidden, history

    def forward(
        self, input_ids: Tensor | None = None, *, inputs_embeds: Tensor | None = None,
        pipeline_inputs: tuple[Tensor, ...] = (), output_hidden_states: bool = False,
        mtp_inputs: MTPInputs | None = None, **layer_inputs: Any,
    ) -> BaseModelOutputWithPast | tuple[Tensor, ...]:
        """Receive the local stage input and return activations or the normalized final hidden state."""
        partition = self.pipeline_partition
        if output_hidden_states and partition is not None:
            raise ValueError("K3 pipeline stages cannot return the complete hidden-state history")
        hidden, history = self._stage_inputs(input_ids, inputs_embeds, pipeline_inputs)
        embeddings = None
        if mtp_inputs is not None or self.carry_mtp_embeddings:
            embeddings = pipeline_inputs[-1] if pipeline_inputs else hidden
        states = [] if output_hidden_states else None
        for layer in self.layers.children():
            if states is not None:
                states.append(hidden)
            hidden, history = layer(hidden, block_residual=history, **layer_inputs)
        if partition is not None and not partition.is_last:
            outputs = (hidden, history.flatten(0, 1)) if self.use_attn_residuals else (hidden,)
            return (*outputs, embeddings) if self.carry_mtp_embeddings else outputs
        if self.use_attn_residuals:
            hidden = self.output_attn_res(hidden, history)
        if mtp_inputs is not None:
            mtp_inputs.embeddings, mtp_inputs.hidden = embeddings, hidden
        normalized = self.norm(hidden)
        return BaseModelOutputWithPast(
            last_hidden_state=normalized, hidden_states=None if states is None else (*states, normalized),
        )


class KimiLinearForCausalLM(nn.Module):
    """Language backbone, vocabulary projection and token-normalized causal objective."""

    def __init__(self, config: Any, *, context: Context = None) -> None:
        """Build the language stack and its vocabulary head."""
        super().__init__()
        self.config = config
        self.model = KimiLinearModel(config, context=context)
        self.lm_head = CausalLMHead(config.hidden_size, config.vocab_size, context=context)
        self.mtp = build_k3_mtp(config, KimiPredictionBlock, context)

    def forward(
        self, *, labels: Tensor | None = None, shift_labels: Tensor | None = None,
        supervision_mask: Tensor | None = None,
        attention_mask: Tensor | None = None, router_padding_mask: Tensor | None = None,
        packed_sequence_info: Any = None, cu_seq_lens_q: tuple[int, ...] | None = None,
        cu_seq_lens_k: tuple[int, ...] | None = None,
        return_dict: bool = True, output_hidden_states: bool = False, **inputs: Any,
    ) -> CausalLMOutputWithPast | tuple[Tensor, ...]:
        """Use the same document boundaries for attention and unshifted targets."""
        targets = shift_labels if shift_labels is not None else labels
        attention_inputs = decoder_attention_inputs(
            targets, attention_mask, router_padding_mask, packed_sequence_info, cu_seq_lens_q, cu_seq_lens_k,
        )
        capture = MTPInputs() if self.mtp is not None and targets is not None else None
        body = self.model(**inputs, **attention_inputs, output_hidden_states=output_hidden_states, mtp_inputs=capture)
        if self.lm_head is None:
            return body
        shift_labels = supervised_targets(
            labels, shift_labels, attention_inputs, supervision_mask,
            cp_sharded=self.mtp is not None and self.mtp.sequence.cp_mesh is not None,
        )
        logits = self.lm_head(body.last_hidden_state)
        loss = None
        if shift_labels is not None:
            loss_fn = causal_lm_loss_parallel if is_loss_parallel_active() else ForCausalLMLoss
            loss = loss_fn(logits, labels, self.config.vocab_size, shift_labels=shift_labels,
                           num_items_in_batch=shift_labels.ne(-100).sum().clamp_min(1))
            if capture is not None:
                loss = loss + self.mtp.auxiliary_loss(capture, self.lm_head, shift_labels, attention_inputs)
        output = CausalLMOutputWithPast(logits=logits, loss=loss, hidden_states=body.hidden_states)
        return output if return_dict else output.to_tuple()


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
    """K3 training model with an optional temporal vision path and a partitionable language path."""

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
        self.vision_enabled = getattr(config, "k3_vision_enabled", True)
        if not isinstance(self.vision_enabled, bool):
            raise ValueError("k3_vision_enabled must be a boolean")
        self.vision_tower = None
        self.mm_projector = None
        if self.vision_enabled:
            self.vision_tower = TemporalVisionTransformer(config=config, context=context)
            self.mm_projector = SpatialPatchProjection(config=config, context=context)
        self.language_model = KimiLinearForCausalLM(text, context=context)
        self._weight_conversions = _checkpoint_conversions(self.language_model.model)

    @property
    def mtp_weight(self) -> float:
        """Tell the common FSDP plan to keep the twice-used vocabulary head at the root."""
        branch = self.language_model.mtp
        return branch.loss_weight if branch is not None else 0.0

    def get_input_embeddings(self) -> nn.Embedding:
        """Return the vocabulary embedding owned by the input stage."""
        return self.language_model.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        """Return the vocabulary projection owned by the final stage."""
        return self.language_model.lm_head

    @torch.no_grad()
    def initialize_weights(self) -> None:
        """Apply the text initialization policy to embeddings and linear layers after family defaults."""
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

    def _encode_and_merge(
        self, input_ids: Tensor | None, embeds: Tensor | None,
        plan: EncoderParallelPlan, local_inputs: EncoderLocalInputs | None,
    ) -> Tensor:
        """Run the stage-local encoder and merge its routed features into decoder embeddings."""
        if local_inputs is None:
            raise ValueError("Active K3 encoder parallel plan requires local encoder inputs")
        records, anchor = plan.encode_and_route(local_inputs)
        if embeds is None:
            embeds = self.get_input_embeddings()(input_ids)
        layout = plan.decoder_layout
        layout.validate_hidden(embeds)
        return merge_encoder_features(embeds, records, layout.global_start, anchor)

    def _prepare_embeddings(
        self, input_ids: Tensor | None, embeds: Tensor | None, pipeline_inputs: tuple[Tensor, ...],
        pixels: Tensor | None, grid: Tensor | None, indices: Tensor | None,
        plan: EncoderParallelPlan | None, local_inputs: EncoderLocalInputs | None,
    ) -> tuple[Tensor | None, Tensor | None, tuple[Tensor, ...]]:
        """Fuse media once on the input stage, before the decoder captures MTP embeddings."""
        partition = self.language_model.model.pipeline_partition
        if partition is not None and not partition.is_first:
            return input_ids, embeds, pipeline_inputs

        mpipe = partition is not None and partition.mpipe
        if plan is not None and mpipe:
            features, = pipeline_inputs
            if embeds is None:
                embeds = self.get_input_embeddings()(input_ids)
            if plan.active:
                embeds = merge_mpipe_features(embeds, plan, features)
            return None, embeds, ()
        if plan is not None and plan.active:
            return None, self._encode_and_merge(input_ids, embeds, plan, local_inputs), pipeline_inputs

        if not mpipe and pixels is None and grid is None and indices is None:
            return input_ids, embeds, pipeline_inputs
        if indices is None:
            raise ValueError("K3 images require expanded tokens and image_feature_indices from the K3 runtime")
        if embeds is None:
            embeds = self.get_input_embeddings()(input_ids)
        if mpipe:
            features, = pipeline_inputs
            pipeline_inputs = ()
            if grid is None and not features.requires_grad:
                return None, embeds, pipeline_inputs
        else:
            pixels, grid = prepare_media_inputs(self.vision_tower, embeds, pixels, grid)
            features = project_media(self.vision_tower, self.mm_projector, pixels, grid)
        indices = indices.to(features.device)
        visual = features.index_select(0, indices.clamp_min(0).flatten()).view_as(embeds)
        fused = torch.where(indices.view(*embeds.shape[:2], 1) >= 0, visual.to(embeds.dtype), embeds)
        return None, fused, pipeline_inputs

    def forward(
        self, input_ids: Tensor | None = None, pixel_values: Tensor | list[Tensor] | None = None,
        grid_thws: Tensor | None = None, attention_mask: Tensor | None = None, position_ids: Tensor | None = None,
        past_key_values: Any = None, inputs_embeds: Tensor | None = None, labels: Tensor | None = None,
        use_cache: bool | None = None, output_attentions: bool | None = None, output_hidden_states: bool | None = None,
        return_dict: bool | None = None, *, image_grid_thw: Tensor | None = None,
        encoder_parallel_plan: EncoderParallelPlan | None = None,
        encoder_parallel_inputs: EncoderLocalInputs | None = None,
        image_feature_indices: Tensor | None = None,
        router_padding_mask: Tensor | None = None, shift_labels: Tensor | None = None,
        supervision_mask: Tensor | None = None,
        packed_sequence_info: Any = None, cu_seq_lens_q: tuple[int, ...] | None = None,
        cu_seq_lens_k: tuple[int, ...] | None = None, pipeline_inputs: tuple[Tensor, ...] = (),
        **_kwargs: Any,
    ) -> CausalLMOutputWithPast | tuple[Tensor, ...]:
        """Accept the HF training arguments or pre-expanded images from Omni."""
        del position_ids  # K3 uses NoPE and determines document boundaries from the packed layout.
        if output_attentions:
            raise ValueError("K3 training kernels do not return attention maps")
        if use_cache or past_key_values is not None:
            raise ValueError("K3 training does not support cached decoding")
        if not self.vision_enabled:
            encoder_active = encoder_parallel_plan is not None and encoder_parallel_plan.active
            if (pixel_values is not None or grid_thws is not None or image_grid_thw is not None
                    or encoder_active or encoder_parallel_inputs is not None):
                raise ValueError("K3 image inputs and encoder parallelism require k3_vision_enabled=true")
            # Omni also emits a placeholder index map for text-only batches.
            image_feature_indices = None
        if grid_thws is not None:
            expanded = (inputs_embeds, shift_labels, image_grid_thw, image_feature_indices, packed_sequence_info)
            if input_ids is None or pixel_values is None or any(value is not None for value in expanded):
                raise ValueError("Use grid_thws with unexpanded HF input_ids, pixel_values and optional labels")
            if isinstance(pixel_values, list):
                pixel_values = torch.cat(pixel_values)
            image_grid_thw = grid_thws
            input_ids, attention_mask, labels, image_feature_indices = expand_media_placeholders(
                input_ids, grid_thws, self.config, attention_mask, labels,
            )
        input_ids, inputs_embeds, pipeline_inputs = self._prepare_embeddings(
            input_ids, inputs_embeds, pipeline_inputs, pixel_values, image_grid_thw, image_feature_indices,
            encoder_parallel_plan, encoder_parallel_inputs,
        )
        return self.language_model(
            input_ids=input_ids, inputs_embeds=inputs_embeds, labels=labels, shift_labels=shift_labels,
            supervision_mask=supervision_mask,
            return_dict=getattr(self.config, "return_dict", True) if return_dict is None else return_dict,
            output_hidden_states=bool(output_hidden_states),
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
