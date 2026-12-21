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
"""Parallel Qwen4 Exp training with Transformers-compatible public interfaces."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers.cache_utils import Cache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
)
from transformers.modeling_outputs import (
    BaseModelOutputWithPooling,
    MoeModelOutputWithPast,
)
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpPreTrainedModel
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.output_capturing import capture_outputs

from hyper_parallel.models import HyperAutoModelForImageTextToText

from .components.checkpoint import Qwen4ExpCheckpointMixin
from .components.decoder import DecoderInitialization, Qwen4ExpTextDecoderLayer
from .components.encoder_parallel import fuse_vision_features
from .components.mtp import DraftInputs, Qwen4ExpMultiTokenPrediction
from .components.sequence import gather_optional_outputs, local_slice, sequence_context
from .components.vision import Qwen4ExpVisionPatchEmbed


class Qwen4ExpVisionModel(hf.Qwen4ExpVisionModel):
    """Retain the HF vision tower with a full-patch projection for Ascend backward."""

    def __init__(self, config: hf.Qwen4ExpVisionConfig, *args: Any, **kwargs: Any) -> None:
        """Keep the original five-dimensional weights, initialization and parameter names."""
        Qwen4ExpPreTrainedModel.__init__(self, config, *args, **kwargs)  # pylint: disable=non-parent-init-called
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size ** 2
        self.patch_embed = Qwen4ExpVisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings ** 0.5)
        self.interpolation_align_corners = True
        self.interpolation_mode = "bilinear"
        self.rotary_pos_emb = hf.Qwen4ExpVisionRotaryEmbedding(config)
        self.blocks = nn.ModuleList(hf.Qwen4ExpVisionBlock(config) for _ in range(config.depth))
        self.merger = hf.Qwen4ExpVisionPatchMerger(config)
        self.gradient_checkpointing = False
        self.post_init()


class Qwen4ExpTextModel(Qwen4ExpCheckpointMixin, DecoderInitialization, hf.Qwen4ExpTextModel):
    """Partition the decoder after global position, mask and media preparation."""

    def __init__(self, config: hf.Qwen4ExpTextConfig, *, context: dict | None = None) -> None:
        """Construct each decoder and its expert table once."""
        Qwen4ExpPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.cp = sequence_context(context)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            Qwen4ExpTextDecoderLayer(config, i, context) for i in range(config.num_hidden_layers)
        )
        self.rotary_emb = hf.Qwen4ExpTextRotaryEmbedding(config)
        self.hyper_connection_mixer = hf.Qwen4ExpTextGatedResidual(config, use_combine=False)
        self.gradient_checkpointing = False
        self.post_init()

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | dict | None = None,
        position_ids: Tensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: Tensor | None = None,
        use_cache: bool | None = None,
        ple_input_ids: Tensor | None = None,
        **kwargs: Any,
    ) -> MoeModelOutputWithPast | tuple:
        """Run an unpacked sequence and restore optional HF diagnostics to global order."""
        if cache is not None or use_cache:
            raise ValueError("Qwen4 Exp training requires use_cache=False")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        text_positions, positions = self._prepare_positions(position_ids, inputs_embeds)
        attention_mask = self._prepare_attention_mask(attention_mask, inputs_embeds, text_positions)
        conv_mask = attention_mask.get("linear_attention")
        ple_input_ids = self._resolve_ple_input_ids(input_ids, inputs_embeds, ple_input_ids, conv_mask)
        inputs_embeds, conv_mask = self._slice_for_cp(inputs_embeds, conv_mask)
        # HF has resolved global multimodal positions and PLE IDs. Only local rows need fusion.
        plan = kwargs.pop("encoder_parallel_plan", None)
        patches = kwargs.pop("encoder_parallel_inputs", None)
        if plan is not None and plan.active:
            if patches is None:
                raise ValueError("active Qwen4Exp encoder plan requires local patches")
            plan.decoder_layout.validate_hidden(inputs_embeds)
            records, anchor = plan.encode_and_route(patches)
            inputs_embeds = fuse_vision_features(inputs_embeds, plan.decoder_layout.global_start, records, anchor)
        outputs = self._decode(inputs_embeds, positions, attention_mask["indexed_attention"], conv_mask,
                               ple_input_ids, return_dict=True, **kwargs)
        gather_optional_outputs(outputs, self.cp)
        return outputs

    def _prepare_positions(
        self, position_ids: Tensor | None, inputs_embeds: Tensor
    ) -> tuple[Tensor | None, Tensor]:
        """Expand default positions and return text positions plus three-axis rotary positions."""
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
            position_ids = position_ids.expand(inputs_embeds.shape[:2])
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0)
        text_positions = position_ids[0] if position_ids.shape[0] in (1, 4) else None
        return text_positions, position_ids[-3:].expand(3, -1, -1)

    def _prepare_attention_mask(
        self, attention_mask: Tensor | dict | None, inputs_embeds: Tensor, text_positions: Tensor | None
    ) -> dict:
        """Build indexed and recurrent masks when the caller passes a tensor or None."""
        if isinstance(attention_mask, dict):
            return attention_mask
        # Transformers renamed the fourth mask argument from past_key_values to cache.
        mask_args = (self.config, inputs_embeds, attention_mask, None)
        return {
            "indexed_attention": create_causal_mask(
                *mask_args, position_ids=text_positions, allow_is_causal_skip=False
            ),
            "linear_attention": create_recurrent_attention_mask(*mask_args),
        }

    def _resolve_ple_input_ids(
        self,
        input_ids: Tensor | None,
        inputs_embeds: Tensor,
        ple_input_ids: Tensor | None,
        conv_mask: Tensor | None,
    ) -> Tensor | None:
        """Derive PLE ids from full inputs and restore EOS over padded positions."""
        if not self.config.ple_layer_ids:
            return ple_input_ids
        if ple_input_ids is None:
            ple_input_ids = input_ids if input_ids is not None else self.reverse_embedding(inputs_embeds)
        if conv_mask is None:
            return ple_input_ids
        eos = self.config.eos_token_id
        return torch.where(conv_mask.bool(), ple_input_ids, eos[0] if isinstance(eos, list) else eos)

    def _slice_for_cp(self, inputs_embeds: Tensor, conv_mask: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """Keep only the local sequence interval when context parallel is active."""
        if self.cp is None:
            return inputs_embeds, conv_mask
        inputs_embeds = local_slice(inputs_embeds, self.cp)
        if conv_mask is not None:
            conv_mask = local_slice(conv_mask, self.cp)
        return inputs_embeds, conv_mask

    @capture_outputs
    def _decode(
        self, embeddings, positions, mask, conv_mask, ple_input_ids, draft: DraftInputs | None = None, **kwargs
    ) -> MoeModelOutputWithPast:
        rope = self.rotary_emb(embeddings, positions)
        hidden = embeddings.repeat(1, 1, self.config.hc_count)
        for layer in self.layers:
            hidden = layer(hidden, position_embeddings=rope, attention_mask=mask, conv_mask=conv_mask,
                           ple_input_ids=ple_input_ids, **kwargs)
        if draft is not None:
            draft.streams, draft.positions, draft.mask = hidden, positions, mask
        hidden = self.hyper_connection_mixer(hidden)
        if self.cp is not None:
            hidden = self.cp.gather_sequence(hidden)[0]
        return MoeModelOutputWithPast(last_hidden_state=hidden)


class Qwen4ExpForCausalLM(Qwen4ExpCheckpointMixin, hf.Qwen4ExpForCausalLM):
    """Use the parallel text decoder with the HF causal LM head and loss."""

    def __init__(self, config: hf.Qwen4ExpTextConfig, *, context: dict | None = None) -> None:
        """Retain the HF tying and router contracts."""
        Qwen4ExpPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.model = Qwen4ExpTextModel(config, context=context)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.post_init()


class Qwen4ExpModel(Qwen4ExpCheckpointMixin, hf.Qwen4ExpModel):
    """Use HF image/video insertion and multimodal RoPE with the parallel decoder."""

    def __init__(self, config: hf.Qwen4ExpConfig, *, context: dict | None = None) -> None:
        """Build both encoders without first allocating a single-device model."""
        Qwen4ExpPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.visual = Qwen4ExpVisionModel(config.vision_config)
        self.language_model = Qwen4ExpTextModel(config.text_config, context=context)
        self.rope_deltas = None
        self.post_init()


class Qwen4ExpForConditionalGeneration(Qwen4ExpCheckpointMixin, hf.Qwen4ExpForConditionalGeneration):
    """HF conditional generation with an optional training-only draft loss."""

    def __init__(self, config: hf.Qwen4ExpConfig, *, context: dict | None = None) -> None:
        """Enable one shared-embedding draft layer only when explicitly requested."""
        Qwen4ExpPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        text = config.text_config
        self.model = Qwen4ExpModel(config, context=context)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.mtp_weight = getattr(config, "hp_mtp_loss_weight", 0.0)
        if self.mtp_weight:
            if getattr(text, "mtp_num_hidden_layers", 0) != 1 or text.mtp_use_dedicated_embeddings:
                raise ValueError("Qwen4 Exp MTP requires one draft layer with shared embeddings")
            self.mtp = Qwen4ExpMultiTokenPrediction(text, context=context)
        self.post_init()

    @classmethod
    def from_config(
        cls, config: hf.Qwen4ExpConfig, *, context: dict | None = None, **kwargs: Any,
    ) -> Qwen4ExpForConditionalGeneration:
        """Construct via the registered HyperAutoModel path.

        Args:
            config: Multimodal configuration.
            context: Job topology passed to all parallel components at construction.
            **kwargs: Extra arguments forwarded to Transformers.
        """
        return cls._from_config(config, context=context, **kwargs)

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: Tensor | None = None,
        labels: Tensor | None = None,
        pixel_values: Tensor | None = None,
        pixel_values_videos: Tensor | None = None,
        image_grid_thw: Tensor | None = None,
        video_grid_thw: Tensor | None = None,
        mm_token_type_ids: Tensor | None = None,
        output_router_logits: bool | None = None,
        logits_to_keep: int | Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Any,
    ) -> hf.Qwen4ExpCausalLMOutputWithPast | tuple:
        """Preserve the HF output contract and optionally supervise the next two tokens."""
        if cache is not None or kwargs.get("use_cache"):
            raise ValueError("Qwen4 Exp training requires use_cache=False")
        if kwargs.get("encoder_parallel_plan") is not None and (
            pixel_values is not None or pixel_values_videos is not None or mm_encoder_outputs is not None
        ):
            raise ValueError("encoder transport cannot be combined with raw or precomputed media")
        draft = None
        full_logits = isinstance(logits_to_keep, int) and logits_to_keep == 0
        if self.mtp_weight and full_logits and labels is not None and input_ids is not None and input_ids.shape[1] >= 3:
            draft = DraftInputs()
            kwargs["draft"] = draft
        result = super().forward(
            input_ids, attention_mask, position_ids, cache,
            inputs_embeds=inputs_embeds, labels=labels,
            pixel_values=pixel_values, pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw, mm_token_type_ids=mm_token_type_ids,
            output_router_logits=output_router_logits, logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs, return_dict=True, **kwargs,
        )
        if draft is not None:
            next_embeddings = self.get_input_embeddings()(F.pad(input_ids[:, 1:], (0, 1)))
            hidden = self.mtp(draft.streams, next_embeddings, draft.positions, draft.mask)
            logits = self.lm_head(hidden[:, :-2]).flatten(0, 1).float()
            targets = labels[:, 2:].reshape(-1)
            loss = F.cross_entropy(logits, targets, reduction="sum") / targets.ne(-100).sum().clamp_min(1)
            result.loss = result.loss + self.mtp_weight * loss
        return result


def build_model(config_path: str, mtp_loss_weight: float = 0.0, **kwargs: Any) -> Qwen4ExpForConditionalGeneration:
    """Build the training model from a local HF configuration and the Trainer job mesh.

    Args:
        config_path: Local HF configuration file or directory.
        mtp_loss_weight: Optional draft objective weight.
        **kwargs: HyperAutoModel initialization and distributed settings.
    """
    config = hf.Qwen4ExpConfig.from_pretrained(config_path, local_files_only=True)
    config.hp_mtp_loss_weight = mtp_loss_weight
    config.text_config.use_cache = False
    return HyperAutoModelForImageTextToText.from_config(
        config, model_factory=Qwen4ExpForConditionalGeneration, **kwargs
    )
