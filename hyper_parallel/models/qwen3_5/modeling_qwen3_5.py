# Copyright 2026 Huawei Technologies Co., Ltd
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
# ============================================================================
"""Qwen3.5 dense text model constructed from HyperParallel module families.

Upstream reference:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py

The native tree keeps the upstream decoder contract: a per-layer mixer chosen by
``config.layer_types``, two pre-norm residual stages, and one mask entry per
mixer kind. Only the mixer, MLP and normalization implementations come from
``hyper_parallel.components``; parameter names and the on-disk checkpoint layout
stay identical to Transformers.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass
from functools import wraps
from typing import Any

import torch
from torch import nn

from transformers import AutoConfig, initialization as init
from transformers.cache_utils import Cache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
)
from transformers.models.auto.modeling_auto import AutoModel
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5CausalLMOutputWithPast,
    Qwen3_5ModelOutputWithPast,
    Qwen3_5PreTrainedModel,
)
from transformers.processing_utils import Unpack
from transformers.utils import (
    TransformersKwargs,
    auto_docstring,
    can_return_tuple,
    torch_compilable_check,
)
from transformers.utils.generic import accepts_precomputed_kwargs, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from hyper_parallel.components.modules import (
    GatedDeltaNet,
    GatedGroupedQueryAttention,
    MLP,
    OffsetRMSNorm,
    RotaryEmbedding,
)
from hyper_parallel.components.modules.attention.gated_delta_net import GatedDeltaNetModule
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import resolve_packed_sequence
from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNormModule
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.distributed import inner_wrapper
from hyper_parallel.distributed._builder.forward_rewriter import _ForwardRewriteRequest
from hyper_parallel.models import HyperAutoModelForCausalLM, HyperAutoModelForImageTextToText
from hyper_parallel.models.materialization import register_rebuildable_buffer
from hyper_parallel.models.qwen3_5.components.initialization import GDN_A_LOG_INIT, copy_head_values


LINEAR_ATTENTION = "linear_attention"
FULL_ATTENTION = "full_attention"
LAYER_KINDS = (LINEAR_ATTENTION, FULL_ATTENTION)


@dataclass(frozen=True)
class _MLPConfig:
    """Qwen3.5 MLP dimensions and activation for the shared gated MLP family."""

    hidden_size: int
    intermediate_size: int
    hidden_act: str
    bias: bool = False


@dataclass(frozen=True)
class _RotaryConfig:
    """Qwen3.5 text position encoding settings for the shared RoPE family.

    ``dim`` already includes ``partial_rotary_factor``. A multimodal config
    declares three axis sections; upstream recomposes them interleaved, which is
    the shared family's ``mrope_interleaved`` layout.
    """

    dim: int
    base: float
    factor: float
    rope_type: str
    max_position_embeddings: int
    attention_factor: float
    rope_parameters: dict[str, Any]
    mrope_section: tuple[int, ...] = ()
    mrope_interleaved: bool = False


def _rope_parameters(config: Qwen3_5TextConfig) -> dict[str, Any]:
    """Return the RoPE parameter mapping declared by an upstream text config."""
    parameters = getattr(config, "rope_parameters", None)
    if not isinstance(parameters, Mapping):
        raise TypeError("Qwen3.5 text config requires a rope_parameters mapping")
    return dict(parameters)


def _rotary_config(config: Qwen3_5TextConfig) -> _RotaryConfig:
    """Translate the static RoPE variants supported by the Qwen3.5 text path."""
    parameters = _rope_parameters(config)
    rope_type = parameters.get("rope_type", "default")
    if rope_type not in ("default", "linear", "yarn"):
        raise ValueError(f"HP Qwen3.5 supports default, linear and YaRN RoPE, got {rope_type!r}")

    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    partial_rotary_factor = float(parameters.get("partial_rotary_factor", 1.0))
    if not 0.0 < partial_rotary_factor <= 1.0:
        raise ValueError(f"partial_rotary_factor must fall in (0, 1], got {partial_rotary_factor!r}")
    dim = int(head_dim * partial_rotary_factor)
    if dim <= 0 or dim % 2:
        raise ValueError(f"rotary dimension must be a positive even number, got {dim}")

    factor = 1.0 if rope_type == "default" else float(parameters.get("factor", 1.0))
    section = parameters.get("mrope_section")
    mrope_section: tuple[int, ...] = ()
    if section is not None:
        mrope_section = tuple(int(value) for value in section)
        if sum(mrope_section) != dim // 2:
            raise ValueError(
                f"mrope_section {mrope_section} must partition half the rotary dimension {dim // 2}"
            )
    return _RotaryConfig(
        dim=dim,
        base=float(parameters.get("rope_theta", 10000.0)),
        factor=factor,
        rope_type=rope_type,
        max_position_embeddings=int(config.max_position_embeddings),
        attention_factor=1.0,
        rope_parameters=parameters,
        mrope_section=mrope_section,
        mrope_interleaved=bool(mrope_section),
    )


def _mixer_config(config: Qwen3_5TextConfig, layer_idx: int) -> Any:
    """Return a per-layer copy so each mixer owns its own ``layer_idx``."""
    layer_config = copy(config)
    layer_config.layer_idx = layer_idx
    return layer_config


class Qwen35DecoderLayer(GradientCheckpointingLayer):
    """Run one Qwen3.5 mixer and MLP with pre-normalization and residuals."""

    def __init__(
        self, config: Qwen3_5TextConfig, layer_idx: int, *, context: Mapping[str, Any] | None = None,
    ) -> None:
        """Build the mixer named by ``config.layer_types[layer_idx]``.

        Args:
            config: Qwen3.5 text configuration.
            layer_idx: Decoder layer index, also selecting the mixer kind.
            context: HyperParallel model-build context with logical parallel degrees.
        """
        super().__init__()
        if not 0 <= layer_idx < len(config.layer_types):
            raise IndexError(f"layer index {layer_idx} is outside config.layer_types")
        self.hidden_size = config.hidden_size
        self.block_type = config.layer_types[layer_idx]

        if self.block_type == LINEAR_ATTENTION:
            # Native GDN exchanges whole head groups. The family validates the
            # selected degree against the live TP/CP mesh before binding.
            self.linear_attn = GatedDeltaNet(
                config=_mixer_config(config, layer_idx), context=context, ulysses_degree=None,
            )
            self.self_attn = None
        elif self.block_type == FULL_ATTENTION:
            attention_config = _mixer_config(config, layer_idx)
            # Upstream always applies per-head Q/K RMSNorm on gated attention.
            attention_config.qk_norm = True
            factors = ("ulysses_cp_size", "kv_cp_size", "ring_cp_size")
            if context and not any(hasattr(config, name) for name in factors):
                attention_config.ulysses_cp_size = context.get("cp_size", 1)
            # Keep the builder-selected parameter dtype independent of the checkpoint dtype.
            attention_config.dtype = None
            attention_config.sliding_window = getattr(config, "sliding_window", None)
            self.self_attn = GatedGroupedQueryAttention(config=attention_config, context=context)
            self.linear_attn = None
        else:
            raise ValueError(
                f"unsupported Qwen3.5 layer kind {self.block_type!r}; expected one of {list(LAYER_KINDS)}"
            )

        self.mlp = MLP(
            config=_MLPConfig(config.hidden_size, config.intermediate_size, config.hidden_act),
            context=context,
        )
        # Upstream normalizes with zero-centred weights: ``x * (1 + weight)``.
        norm_options = {"dim": config.hidden_size, "eps": config.rms_norm_eps, "context": context}
        self.input_layernorm = OffsetRMSNorm(**norm_options)
        self.post_attention_layernorm = OffsetRMSNorm(**norm_options)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        """Apply the selected mixer, then the MLP, each inside its own residual."""
        if kwargs.get("packed_sequence_info") is not None:
            if past_key_values is not None or use_cache or kwargs.get("cache") is not None:
                raise ValueError("Packed Qwen attention requires training without recurrent cache.")
            _check_packed_mixer(self)
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if self.block_type == LINEAR_ATTENTION:
            hidden_states = self.linear_attn(
                hidden_states=hidden_states,
                cache_params=past_key_values,
                attention_mask=attention_mask,
                use_cache=use_cache,
                **kwargs,
            )
        else:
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

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


@auto_docstring
class Qwen35PreTrainedModel(Qwen3_5PreTrainedModel):
    """Keep the upstream loading contract for the native Qwen3.5 text tree."""

    config: Qwen3_5TextConfig
    _hp_owns_rotary_buffers = True
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen35DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Apply Qwen's special rules to the native local and CP module types."""
        if isinstance(module, GatedDeltaNetModule):
            init.ones_(module.dt_bias)
            if not getattr(module.A_log, "_is_hf_initialized", False):
                values = torch.empty(module.A_log.numel(), device=module.A_log.device)
                values.uniform_(GDN_A_LOG_INIT.low, GDN_A_LOG_INIT.high).log_()
                copy_head_values(module.A_log, values)
        elif isinstance(module, OffsetRMSNormModule):
            # The fused Q/K norms store direct scales and use the default value of one.
            init.zeros_(module.weight)
        else:
            super()._init_weights(module)

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> Any:
        """Instantiate through the framework's native-model construction API.

        Transformers 5 no longer exposes ``from_config`` on ``PreTrainedModel``,
        but the custom-model loader in ``model_builder`` still calls it on the
        registered class, so every native model has to forward it explicitly.
        """
        return cls._from_config(config, **kwargs)


@auto_docstring
class Qwen35TextModel(Qwen35PreTrainedModel):
    """Qwen3.5 text backbone built directly from HyperParallel families."""

    def __init__(self, config: Qwen3_5TextConfig, *, context: Mapping[str, Any] | None = None) -> None:
        """Construct embeddings, the mixer stack, final norm and RoPE.

        Args:
            config (`Qwen3_5TextConfig`):
                Qwen3.5 text configuration.
            context (`Mapping[str, Any]`, *optional*):
                HyperParallel model-build context with logical parallel degrees.
        """
        super().__init__(config)
        if len(config.layer_types) != config.num_hidden_layers:
            raise ValueError("Qwen3.5 requires one layer type per decoder layer")
        if context:
            if context.get("ep_size", 1) != 1:
                raise ValueError("Qwen3.5 Dense has no experts to partition, use ep_size=1")
            tp = context.get("tp_size", 1)
            if isinstance(tp, bool) or not isinstance(tp, int) or tp < 1:
                raise ValueError("tp_size must be a positive integer")
            if config.intermediate_size % tp:
                raise ValueError("intermediate_size must be divisible by TP")

        # HyperParallel's mixer kernels never consult Hugging Face's attention
        # implementation flag; they consume a materialized mask. Asking
        # Transformers for eager mask construction keeps causality and padding
        # explicit instead of silently depending on a dispatch setting that no
        # kernel in this model reads.
        config._attn_implementation = "eager"
        config.use_cache = False
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            Qwen35DecoderLayer(config, layer_idx, context=context)
            for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = OffsetRMSNorm(dim=config.hidden_size, eps=config.rms_norm_eps, context=context)
        # Follow the parameters' construction device, including offline materialization.
        with torch.device(self.embed_tokens.weight.device):
            self.rotary_emb = RotaryEmbedding(config=_rotary_config(config), context=context)
        self.gradient_checkpointing = False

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
        r"""Run the decoder stack over tokens or pre-computed embeddings."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache or past_key_values is not None:
            raise ValueError("Qwen3.5 training requires use_cache=False and no past key values")

        # Multimodal RoPE carries one row per axis (text, temporal, height,
        # width). The bare text path has no axis sections and keeps one row.
        has_mrope = bool(getattr(self.rotary_emb, "mrope_section", ()))
        if position_ids is None:
            text_positions = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
            if has_mrope:
                position_ids = text_positions.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
            else:
                position_ids = text_positions.unsqueeze(0)
        elif position_ids.ndim == 2 and has_mrope:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            rope_position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids if position_ids.ndim == 2 else None
            rope_position_ids = position_ids

        packed = kwargs.get("packed_sequence_info")
        if packed is not None:
            if attention_mask is not None:
                raise ValueError("Packed Qwen attention cannot also receive an explicit attention mask.")
            if kwargs.get("cache") is not None:
                raise ValueError("Packed Qwen attention requires training without recurrent cache.")
            # GDN and GQA must agree on document boundaries even on a local CP shard.
            length = packed.length
            resolve_packed_sequence(
                kwargs, length, cp_rank=packed.start // length, cp_size=packed.global_offsets[-1] // length,
            )
            kwargs["cu_seq_lens_q"] = kwargs["cu_seq_lens_k"] = packed.global_offsets
            causal_mask_mapping = {FULL_ATTENTION: None, LINEAR_ATTENTION: None}
        elif isinstance(attention_mask, dict):
            causal_mask_mapping = attention_mask
        else:
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": text_position_ids,
            }
            causal_mask_mapping = {
                FULL_ATTENTION: create_causal_mask(**mask_kwargs),
                LINEAR_ATTENTION: create_recurrent_attention_mask(**mask_kwargs),
            }

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, rope_position_ids)

        for i, decoder_layer in enumerate(self.layers):
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=None,
        )


@auto_docstring
class Qwen35ForCausalLM(Qwen35PreTrainedModel):
    """Qwen3.5 dense causal language model with a native HyperParallel decoder."""

    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config: Qwen3_5TextConfig, *, context: Mapping[str, Any] | None = None) -> None:
        """Construct the decoder and the untied LM head.

        Args:
            config (`Qwen3_5TextConfig`):
                Qwen3.5 text configuration.
            context (`Mapping[str, Any]`, *optional*):
                HyperParallel model-build context with logical parallel degrees.
        """
        super().__init__(config)
        self.model = Qwen35TextModel(config, context=context)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Select module_build鈥檚 per-instance conversions instead of HF architecture defaults.
        self.config_class = None
        self._weight_conversions = _build_checkpoint_conversion_mapping(config)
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
    ) -> CausalLMOutputWithPast:
        r"""Return logits and the shifted causal LM loss for the decoder output."""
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


@auto_docstring
class Qwen35Model(Qwen35PreTrainedModel):
    """Qwen3.5 vision-language backbone: upstream vision tower plus the native text model."""

    accepts_loss_kwargs = False
    input_modalities = ("image", "video", "text")
    _no_split_modules = ["Qwen35DecoderLayer", "Qwen3_5VisionBlock"]

    def __init__(self, config: Qwen3_5Config, *, context: Mapping[str, Any] | None = None) -> None:
        """Build the vision tower and the native text decoder.

        Args:
            config (`Qwen3_5Config`):
                Multimodal Qwen3.5 configuration.
            context (`Mapping[str, Any]`, *optional*):
                HyperParallel model-build context with logical parallel degrees.
        """
        super().__init__(config)
        self.visual = AutoModel.from_config(config.vision_config)
        rotary = self.visual.rotary_pos_emb
        with torch.device("cpu"):
            if hasattr(rotary, "compute_axial_rope_parameters"):
                frequencies, _ = rotary.compute_axial_rope_parameters(config.vision_config)
            else:
                frequencies = type(rotary)(rotary.dim, rotary.theta).inv_freq
        for name in ("inv_freq", "original_inv_freq"):
            if hasattr(rotary, name):
                register_rebuildable_buffer(rotary, name, value=frequencies.to(dtype=getattr(rotary, name).dtype))
        self.language_model = Qwen35TextModel(config.text_config, context=context)
        self.post_init()

    def get_vision_position_ids(
        self,
        start_position: int,
        grid_thw: list[int, int, int] | torch.Tensor,
        temp_merge_size: int = 1,
        spatial_merge_size: int = 1,
        time_interval: float | torch.Tensor = 1.0,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Compute the temporal/height/width indices of one image or video grid."""
        llm_grid_t, llm_grid_h, llm_grid_w = (
            grid_thw[0].item() // temp_merge_size,
            grid_thw[1].item() // spatial_merge_size,
            grid_thw[2].item() // spatial_merge_size,
        )

        position_temporal = (torch.arange(llm_grid_t, device=device) * time_interval).long()
        position_height = torch.arange(llm_grid_h, device=device) + start_position
        position_width = torch.arange(llm_grid_w, device=device) + start_position

        t_grid, h_grid, w_grid = torch.meshgrid(position_temporal, position_height, position_width, indexing="ij")
        vision_position_ids = torch.stack([t_grid, h_grid, w_grid], dim=0).reshape(3, -1)
        vision_position_ids[0] += start_position  # must be after time_interval multiply
        return vision_position_ids

    def get_rope_index(
        self,
        input_ids: torch.LongTensor,
        mm_token_type_ids: torch.IntTensor,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build per-axis positions from the modality token runs declared by the processor."""
        del kwargs
        # Videos are split per frame because timestamps separate them upstream.
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw[:, 0] = 1
        spatial_merge_size = self.config.vision_config.spatial_merge_size

        mrope_position_deltas = []
        position_ids = torch.zeros(
            (3, input_ids.shape[0], input_ids.shape[1]),
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        grid_iters = {
            1: iter(image_grid_thw) if image_grid_thw is not None else None,
            2: iter(video_grid_thw) if video_grid_thw is not None else None,
        }

        for batch_idx, current_input_ids in enumerate(input_ids):
            input_token_type = mm_token_type_ids[batch_idx]
            if attention_mask is not None:
                keep = attention_mask[batch_idx].bool()
                current_input_ids = current_input_ids[keep]
                input_token_type = input_token_type[keep]

            input_type_group = []
            for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda item: item[1]):
                group = list(group)
                input_type_group.append((key, group[0][0], group[-1][0] + 1))

            current_pos = 0
            llm_pos_ids_list = []
            for modality_type, start_idx, end_idx in input_type_group:
                if modality_type == 0:  # text
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos
                    )
                    current_pos += text_len
                else:  # image == 1, video == 2
                    grid_thw = next(grid_iters[modality_type])
                    vision_position_ids = self.get_vision_position_ids(
                        current_pos, grid_thw, 1, spatial_merge_size, device=input_ids.device
                    )
                    llm_pos_ids_list.append(vision_position_ids)
                    current_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size
            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            if attention_mask is not None:
                position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(position_ids.device)
            else:
                position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))
        mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
        return position_ids, mrope_position_deltas

    @accepts_precomputed_kwargs(modality="video")
    @can_return_tuple
    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        """Encode videos through the shared image path."""
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    @accepts_precomputed_kwargs(modality="image")
    @can_return_tuple
    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        """Encode image patches and split the merged features per input image."""
        pixel_values = pixel_values.type(self.visual.dtype)
        vision_outputs = self.visual(pixel_values, grid_thw=image_grid_thw, **kwargs)
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        vision_outputs.pooler_output = torch.split(vision_outputs.pooler_output, split_sizes)
        return vision_outputs

    def get_placeholder_mask(
        self,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.Tensor,
        image_features: torch.Tensor | None = None,
        video_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Locate the modality placeholder tokens and check the feature counts match."""
        if input_ids is None:
            special_image_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.image_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_image_mask = special_image_mask.all(-1)
            special_video_mask = inputs_embeds == self.get_input_embeddings()(
                torch.full((), self.config.video_token_id, dtype=torch.long, device=inputs_embeds.device)
            )
            special_video_mask = special_video_mask.all(-1)
        else:
            special_image_mask = input_ids == self.config.image_token_id
            special_video_mask = input_ids == self.config.video_token_id

        n_image_tokens = special_image_mask.sum()
        special_image_mask = special_image_mask.unsqueeze(-1).to(inputs_embeds.device)
        if image_features is not None:
            torch_compilable_check(
                n_image_tokens * inputs_embeds.shape[-1] == image_features.numel(),
                f"Image features and image tokens do not match, tokens: {n_image_tokens}, "
                f"features: {image_features.shape[0]}",
            )

        n_video_tokens = special_video_mask.sum()
        special_video_mask = special_video_mask.unsqueeze(-1).to(inputs_embeds.device)
        if video_features is not None:
            torch_compilable_check(
                n_video_tokens * inputs_embeds.shape[-1] == video_features.numel(),
                f"Video features and video tokens do not match, tokens: {n_video_tokens}, "
                f"features: {video_features.shape[0]}",
            )
        return special_image_mask, special_video_mask

    def compute_3d_position_ids(
        self,
        input_ids: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
    ) -> torch.Tensor | None:
        """Compute multimodal positions for the current training batch."""
        has_multimodal = image_grid_thw is not None or video_grid_thw is not None
        if has_multimodal and mm_token_type_ids is None and input_ids is not None:
            raise ValueError(
                "Multimodal data was passed (via `image_grid_thw` or `video_grid_thw`) but `mm_token_type_ids` is "
                "missing. Pass `mm_token_type_ids` so multimodal RoPE can be computed correctly."
            )
        can_compute_mrope = input_ids is not None and mm_token_type_ids is not None and has_multimodal

        if not can_compute_mrope:
            return None
        position_ids, _ = self.get_rope_index(
            input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            mm_token_type_ids=mm_token_type_ids,
        )
        return position_ids

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Qwen3_5ModelOutputWithPast:
        r"""Merge encoder features into the token stream, then run the native text decoder."""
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

        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
            )

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        return Qwen3_5ModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


@auto_docstring
class Qwen35ForConditionalGeneration(Qwen35PreTrainedModel):
    """Qwen3.5 multimodal causal LM with a native HyperParallel language decoder."""

    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    accepts_loss_kwargs = False
    input_modalities = ("image", "video", "text")
    _keys_to_ignore_on_load_unexpected = [r"^mtp.*"]

    def __init__(self, config: Qwen3_5Config, *, context: Mapping[str, Any] | None = None) -> None:
        """Build the multimodal backbone and the untied LM head.

        Args:
            config (`Qwen3_5Config`):
                Multimodal Qwen3.5 configuration.
            context (`Mapping[str, Any]`, *optional*):
                HyperParallel model-build context with logical parallel degrees.
        """
        super().__init__(config)
        self.model = Qwen35Model(config, context=context)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()
        # Select module_build鈥檚 per-instance conversions instead of HF architecture defaults.
        self.config_class = None
        self._weight_conversions = _build_checkpoint_conversion_mapping(
            config.text_config, prefix="model.language_model."
        )

    @auto_docstring
    def get_video_features(
        self,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""Encode videos through the shared vision path."""
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)

    @auto_docstring
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        r"""Encode image patches into merged visual features."""
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Qwen3_5CausalLMOutputWithPast:
        r"""Return multimodal logits and the shifted causal LM loss."""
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
            mm_token_type_ids=mm_token_type_ids,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None or kwargs.get("shift_labels") is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab_size,
                **kwargs,
            )

        return Qwen3_5CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


def _check_packed_mixer(layer: nn.Module) -> None:
    """Require a mixer that consumes document boundaries before omitting the dense mask."""
    attention = getattr(layer, "linear_attn", None)
    if attention is None:
        attention = getattr(layer, "self_attn", None)
    family = get_family_build_info(attention) if attention is not None else None
    if family is None or family.resolved.family.name not in ("gated_delta_net", "gated_grouped_query_attention"):
        raise RuntimeError("Packed Qwen requires packed-capable GDN and GQA module families in every decoder.")


@inner_wrapper
def qwen3_5_linear_attention_decoder_wrapper(
    target_module: nn.Module,
    mesh: Any,
    tp_mesh: Any,
    cp_mesh: Any,
    ep_mesh: Any,
) -> _ForwardRewriteRequest:
    """Forward explicit per-invocation sample metadata through a linear decoder.

    Install on linear-attention decoder layers in addition to the GDN core rule.
    Full-attention decoders already forward kwargs and need their existing
    packed-capable attention backend. No parameters or module FQNs are changed.

    Args:
        target_module: Source-model module receiving the compatibility adapter.
        mesh: Root device mesh supplied by the legacy adapter interface.
        tp_mesh: Tensor-parallel mesh; linear-attention CP requires compatible ownership.
        cp_mesh: Sequence-ordered CP device mesh.
        ep_mesh: Expert-parallel mesh supplied by the legacy adapter interface.
    """
    del mesh, tp_mesh, cp_mesh, ep_mesh
    required = ("linear_attn", "input_layernorm", "post_attention_layernorm", "mlp")
    block_type = getattr(target_module, "block_type", getattr(target_module, "layer_type", None))
    if block_type != "linear_attention" or any(
        not hasattr(target_module, name) for name in required
    ):
        raise TypeError("Packed decoder wrapper requires a Qwen3.5 linear-attention decoder.")
    if isinstance(target_module, Qwen35DecoderLayer):
        return _ForwardRewriteRequest(target_module, target_module.forward)
    original_forward = target_module.forward

    @wraps(original_forward)
    def packed_forward(
        hidden_states: torch.Tensor,
        position_embeddings: Any = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Keep metadata local to this invocation, including checkpoint replay.

        Args:
            hidden_states: Local hidden activations in BSH or flat TH layout.
            position_embeddings: Source decoder positional embeddings forwarded unchanged.
            attention_mask: Optional source-model mask; packed boundaries carry document resets.
            position_ids: Source decoder position indices forwarded unchanged.
            past_key_values: Source-model inference cache; training-family execution requires None.
        """
        packed = any(
            kwargs.get(key) is not None
            for key in ("packed_sequence_info", "cu_seq_lens", "cu_seqlens", "cu_seq_lens_q", "cu_seq_lens_k")
        )
        if not packed:
            return original_forward(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                **kwargs,
            )
        if past_key_values is not None or kwargs.get("use_cache", False):
            raise NotImplementedError("Packed linear attention supports training without recurrent cache.")
        family = get_family_build_info(target_module.linear_attn)
        if family is None or family.resolved.family.name != "gated_delta_net":
            raise RuntimeError(
                "Select the GDN module family before installing packed decoder metadata forwarding.")
        residual = hidden_states
        hidden_states = target_module.input_layernorm(hidden_states)
        hidden_states = target_module.linear_attn(
            hidden_states=hidden_states, cache_params=None, attention_mask=attention_mask, **kwargs
        )
        hidden_states = residual + hidden_states
        return hidden_states + target_module.mlp(target_module.post_attention_layernorm(hidden_states))

    return _ForwardRewriteRequest(target_module, packed_forward)


@inner_wrapper
def qwen3_5_packed_model_wrapper(
    target_module: nn.Module,
    mesh: Any,
    tp_mesh: Any,
    cp_mesh: Any,
    ep_mesh: Any,
) -> _ForwardRewriteRequest:
    """Delegate packed causal masking to the selected attention families.

    Install on the text model's forward with packed-capable GDN and GQA
    replacements. Their global document offsets define the causal mask;
    HF must not construct a second mask from only the local CP interval.

    Args:
        target_module: Text decoder model with packed-capable attention families.
        mesh: Framework mesh, unused by this metadata adapter.
        tp_mesh: Tensor-parallel mesh, unused by this metadata adapter.
        cp_mesh: Context-parallel mesh, unused by this metadata adapter.
        ep_mesh: Expert-parallel mesh, unused by this metadata adapter.

    Returns:
        Forward rewrite that delegates causal masking to the attention families.
    """
    del mesh, tp_mesh, cp_mesh, ep_mesh
    if not hasattr(target_module, "layers") or not hasattr(target_module, "rotary_emb"):
        raise TypeError("Packed model wrapper requires a Qwen3.5 text decoder model.")
    if isinstance(target_module, Qwen35TextModel):
        return _ForwardRewriteRequest(target_module, target_module.forward)
    for layer in target_module.layers:
        _check_packed_mixer(layer)
    original_forward = target_module.forward

    @wraps(original_forward)
    def packed_forward(
        input_ids: torch.Tensor | None = None,
        attention_mask: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Preserve ordinary calls; use document metadata for packed calls.

        Args:
            input_ids: Token IDs accepted by the source text model.
            attention_mask: Source mask for ordinary, unpacked calls.
            **kwargs: Source forward arguments, including packed document metadata.

        Returns:
            Unmodified output from the source text-model forward.
        """
        if kwargs.get("packed_sequence_info") is not None:
            if attention_mask is not None:
                raise ValueError("Packed Qwen attention cannot also receive an explicit attention mask.")
            if (
                kwargs.get("past_key_values") is not None
                or kwargs.get("cache") is not None
                or kwargs.get("use_cache", False)
            ):
                raise NotImplementedError("Packed Qwen attention requires training without recurrent cache.")
            attention_mask = {"full_attention": None, "linear_attention": None}
        return original_forward(input_ids=input_ids, attention_mask=attention_mask, **kwargs)

    return _ForwardRewriteRequest(target_module, packed_forward)


def _build_checkpoint_conversion_mapping(
    config: Qwen3_5TextConfig, *, prefix: str = "model."
) -> list[Any]:
    """Build source-to-native conversions for the parameters we regroup.

    Two parameter families keep their upstream names but not their upstream row
    order: the Gated DeltaNet fused QKV projection (and its depthwise
    convolution, whose channels follow the same order) and the gated attention
    Q/K/V projections, which are fused into one grouped projection.

    The fused gated attention also builds direct-scale Q/K norms, while the
    upstream checkpoint stores zero-centred ones, so those two weights need a
    unit offset instead of a row permutation.

    Args:
        config: Qwen3.5 text configuration providing the head geometry.
        prefix: Checkpoint prefix holding the text decoder. The multimodal
            wrapper places it under ``model.language_model.``, the text-only
            model directly under ``model.``.

    Returns:
        Transformers weight transforms scoped to the whole model, or an empty
        list when Transformers does not expose the conversion API.
    """
    try:
        from transformers.core_model_loading import WeightConverter  # pylint: disable=C0415
    except ImportError:
        return []

    from hyper_parallel.components.checkpoint import (  # pylint: disable=C0415
        AddScalar,
        InterleaveGateQKV,
        InterleaveQKV,
    )

    key_heads = config.linear_num_key_heads
    value_heads = config.linear_num_value_heads
    if value_heads % key_heads:
        raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")
    value_groups = value_heads // key_heads
    key_dim = config.linear_key_head_dim
    value_dim = config.linear_value_head_dim

    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    if num_heads % num_kv_heads:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    query_groups = num_heads // num_kv_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // num_heads

    # One key head plus every value head sharing it, matching ``_qkv_conversion``.
    linear = InterleaveQKV(key_heads, 1, key_dim, value_groups * value_dim, source_is_fused=True)
    gated = InterleaveGateQKV(num_kv_heads, query_groups, head_dim, head_dim)
    # The loader resolves every transform to concrete target keys before it
    # matches checkpoint entries, so emit one converter per layer instead of a
    # capture-group pattern shared by all layers.
    mapping = []
    for layer_idx, kind in enumerate(config.layer_types):
        layer_prefix = f"{prefix}layers.{layer_idx}."
        if kind == LINEAR_ATTENTION:
            for name in ("in_proj_qkv", "conv1d"):
                key = f"{layer_prefix}linear_attn.{name}.weight"
                mapping.append(WeightConverter(source_patterns=key, target_patterns=key, operations=[linear]))
            continue
        if kind != FULL_ATTENTION:
            raise ValueError(
                f"unsupported Qwen3.5 layer kind {kind!r}; expected one of {list(LAYER_KINDS)}"
            )
        mapping.append(WeightConverter(
            source_patterns=[f"{layer_prefix}self_attn.{name}.weight" for name in ("q_proj", "k_proj", "v_proj")],
            target_patterns=f"{layer_prefix}self_attn.linear_qkv.weight",
            operations=[gated],
        ))
        # The fused gated attention builds direct-scale Q/K norms, while the
        # upstream checkpoint stores zero-centred (``1 + weight``) parameters.
        for name in ("q_norm", "k_norm"):
            key = f"{layer_prefix}self_attn.{name}.weight"
            mapping.append(WeightConverter(source_patterns=key, target_patterns=key, operations=[AddScalar(1.0)]))
    return mapping


__all__ = [
    "FULL_ATTENTION",
    "LAYER_KINDS",
    "LINEAR_ATTENTION",
    "Qwen35DecoderLayer",
    "Qwen35ForCausalLM",
    "Qwen35ForConditionalGeneration",
    "Qwen35Model",
    "Qwen35PreTrainedModel",
    "Qwen35TextModel",
    "load_model",
    "qwen3_5_linear_attention_decoder_wrapper",
    "qwen3_5_packed_model_wrapper",
]


def load_model(
    pretrained_model_name_or_path: str, *, force_hf: bool = False, **kwargs: Any,
) -> nn.Module:
    """Build the optimized or native Qwen3.5 model through the shared loader.

    Args:
        pretrained_model_name_or_path: Hugging Face model ID or local checkpoint directory.
        force_hf: Select the original Transformers Qwen3.5 implementation.
        **kwargs: Trainer-supplied topology, precision, and model build options.

    Returns:
        Qwen3.5 with the requested implementation and training infrastructure.
    """
    config_options = {key: kwargs[key] for key in (
        "cache_dir", "local_files_only", "revision", "subfolder", "token", "trust_remote_code",
    ) if key in kwargs}
    config = AutoConfig.from_pretrained(pretrained_model_name_or_path, **config_options)
    if getattr(config, "vision_config", None) is None:
        loader = HyperAutoModelForCausalLM
        factory = Qwen35ForCausalLM
    else:
        loader = HyperAutoModelForImageTextToText
        factory = Qwen35ForConditionalGeneration
    if not force_hf:
        kwargs.setdefault("model_factory", factory)
    return loader.from_pretrained(pretrained_model_name_or_path, force_hf=force_hf, **kwargs)
