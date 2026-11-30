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
"""Single-device reference implementation for modeling_openpangu_vl."""

# Portions Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import Any, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn
from transformers.generation import GenerationMixin
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import ModelOutput
from transformers.modeling_utils import PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import can_return_tuple, is_torchdynamo_compiling

from .configuration_openpangu_v2vl import OpenPanguV2VLConfig, OpenPanguV2VLVisionConfig
from .components.loss import compute_mtp_loss
from .components.vision import (
    OpenPanguLayerNorm, OpenPanguV2VLPatchMerger, OpenPanguVisionPatchEmbedding, OpenPanguVisionProjection,
)
from .components.vision_rotary import OpenPanguVideoRotaryEmbedding3D, OpenPanguVisionRotaryEmbedding
from .components.vision_parallel import OpenPanguVisionAttention, OpenPanguVisionMLP
from .modeling_openpangu_v2 import OpenPanguV2Model


def _shared_vision_config(config: Any) -> Any:
    """Select the shared vision-module behavior without changing the caller's config."""
    config = copy(config)
    config.bias = config.mlp_bias
    config.is_causal = False
    config.num_attention_heads = config.num_heads
    config.num_key_value_heads = config.num_heads
    return config


def _shared_vl_config(config: Any) -> Any:
    """Adapt vision fields while retaining the caller's text configuration."""
    config = copy(config)
    config.vision_config = _shared_vision_config(config.vision_config)
    return config


def _insert_video_features_by_row(inputs_embeds, video_mask, video_embeds):
    """Insert validated feature rows in token order without an expanded mask."""
    row_count = video_mask.numel()
    rows = torch.arange(row_count, device=video_mask.device, dtype=torch.long)
    keys = torch.where(video_mask.reshape(-1), rows, rows + row_count)
    video_rows = torch.topk(keys, k=video_embeds.shape[0], largest=False, sorted=True).indices
    return inputs_embeds.flatten(0, 1).index_copy(0, video_rows, video_embeds).reshape_as(inputs_embeds)


def calculate_pangu_masks(
    input_ids: torch.Tensor,
    reset_ids: Any = None,
    actual_seq_len: Any = None,
    mask_compress: bool = False,
    apply_mome: bool = False,
    swa_layers: int = 0,
    swa_sliding_window: int = 3,
    swa_attention_sink: int = 0,
    param_sink_number: int = 0
) -> Any:
    """
    Three-in-one mask calculation logic extracted from PanGu Sophon.
    Does not depend on PanGu global args and dataset collator, can be used independently for transformers adaptation.

    Note: In the output masks, True represents Mask (invisible/blocked), False represents Attend (visible/attention).
    """
    batch_size, seq_length = input_ids.size()
    device = input_ids.device

    attention_mask = None
    swa_mask = None
    mome_mask = None

    # ==========================================
    # 1. Calculate Attention Mask (Causal & EOD Reset)
    # ==========================================
    if mask_compress:
        # Compress mode: fixed 2048x2048 upper triangular matrix
        attention_mask = torch.triu(torch.ones([2048, 2048], dtype=torch.bool, device=device), diagonal=1)
    else:
        # Normal mode: [B, 1, S, S] causal upper triangular matrix
        attention_mask = torch.triu(
            torch.ones((batch_size, seq_length, seq_length), dtype=torch.bool, device=device), diagonal=1
        ).unsqueeze(1)

        # Block cross-document attention when concatenating multiple documents using reset_ids
        if reset_ids is not None:
            # reset_ids is expected to be a list or tensor containing absolute position indices of EOD tokens in each
            # batch
            for b in range(batch_size):
                # Filter invalid positions if passed a padded tensor
                eod_indices = reset_ids[b] if isinstance(reset_ids, list) else reset_ids[b].tolist()
                for index in eod_indices:
                    # Mask: tokens after current EOD cannot see current EOD and tokens before it
                    if 0 <= index < seq_length - 1:
                        attention_mask[b, 0, (index + 1):, :(index + 1)] = True

    # ==========================================
    # 2. Calculate SWA (Sliding Window Attention) Mask
    # ==========================================
    if swa_layers > 0:
        if mask_compress:
            swa_mask = attention_mask
        else:
            if swa_attention_sink == 0 or seq_length <= swa_attention_sink:
                general_swa_mask = (
                    torch.triu(torch.ones(seq_length, seq_length, device=device), 1) +
                    torch.tril(torch.ones(seq_length, seq_length, device=device), -swa_sliding_window - 1)
                ).bool()
            else:
                general_swa_mask = (
                    torch.triu(torch.ones(seq_length, seq_length, device=device), 1) +
                    torch.tril(torch.cat([
                        torch.zeros(seq_length, swa_attention_sink, device=device),
                        torch.ones(seq_length, seq_length - swa_attention_sink, device=device)
                    ], dim=1), -(swa_sliding_window - swa_attention_sink) - 1)
                ).bool()

            general_swa_mask = general_swa_mask.expand_as(attention_mask)
            # Apply SWA restrictions on top of the base attention_mask (which already includes EOD blocking)
            swa_mask = torch.logical_or(attention_mask, general_swa_mask)

    # ==========================================
    # 3. Calculate MOME (Memory-Optimized Masked Expansion) Mask
    # ==========================================
    if apply_mome and actual_seq_len is not None:
        num_tokens = batch_size * seq_length
        mome_list = list(actual_seq_len)  # Assume the input is a list of valid lengths/EOD positions

        for i in range(1, swa_sliding_window - 1):
            mome_list.extend([each + i for each in actual_seq_len])

        mome_list.extend([0, 1])
        mome_list.sort()

        mome_tensor = torch.tensor(mome_list, dtype=torch.long, device=device)
        valid_mask = (mome_tensor < num_tokens)
        mome_tensor = mome_tensor[valid_mask]

        # Initialize all True (all Masked), then scatter False at computed keep positions
        mome_mask_flat = torch.ones(num_tokens, dtype=torch.bool, device=device)
        mome_mask_flat.scatter_(0, mome_tensor, False)
        mome_mask = mome_mask_flat.view(batch_size, seq_length)

    # ==========================================
    # 4. Param Sink dimension concatenation padding (only in non-Compress mode)
    # ==========================================
    if param_sink_number > 0 and not mask_compress:
        add_mask_dim_2 = torch.zeros(
            (batch_size, 1, param_sink_number, attention_mask.size(3)),
            dtype=torch.bool, device=device
        )
        add_mask_dim_3 = torch.triu(torch.ones(
            (batch_size, 1, attention_mask.size(2) + param_sink_number, param_sink_number),
            dtype=torch.bool, device=device
        ), 1)

        attention_mask = torch.cat([add_mask_dim_2, attention_mask], dim=2)
        attention_mask = torch.cat([add_mask_dim_3, attention_mask], dim=3)

        if swa_layers > 0:
            swa_mask = torch.cat([add_mask_dim_2, swa_mask], dim=2)
            swa_mask = torch.cat([add_mask_dim_3, swa_mask], dim=3)

    return attention_mask, swa_mask, mome_mask


class OpenPanguV2VLVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config: Any, attn_implementation: str = "sdpa") -> None:
        """Initialize the module using the configuration described by its class."""
        del attn_implementation
        super().__init__()
        self.input_layernorm = OpenPanguLayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_mlp_layernorm = OpenPanguLayerNorm(config.hidden_size, eps=config.rms_norm_eps)
        config = _shared_vision_config(config)
        self.attn = OpenPanguVisionAttention(config=config)
        self.mlp = OpenPanguVisionMLP(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Run vision attention with True meaning visible in a boolean mask.

        The outer vision encoder uses SBH; the shared attention module uses BSH.
        Sequence boundaries isolate frames while allowing bidirectional attention.
        """
        del rotary_pos_emb
        token_indices = torch.arange(hidden_states.shape[0], device=hidden_states.device)
        segments = torch.bucketize(token_indices, cu_seqlens[1:].to(hidden_states.device), right=True)
        allowed = (segments[:, None] == segments[None, :])[None, None]
        if attention_mask is None:
            attention_mask = allowed
        elif attention_mask.dtype == torch.bool:
            attention_mask = attention_mask & allowed
        else:
            attention_mask = attention_mask.masked_fill(~allowed, float("-inf"))
        attn_output, _ = self.attn(
            self.input_layernorm(hidden_states).transpose(0, 1),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            **kwargs,
        )
        hidden_states = hidden_states + attn_output.transpose(0, 1)
        mlp_output = self.mlp(self.pre_mlp_layernorm(hidden_states).transpose(0, 1))
        return hidden_states + mlp_output.transpose(0, 1)


class OpenPanguPreTrainedModel(PreTrainedModel):
    config_class = OpenPanguV2VLConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = [
        "OpenPanguV2TextDecoderLayer",
        "MTPLayer",
        "OpenPanguV2VLVisionBlock",
    ]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_cache_class = True
    _supports_static_cache = True
    _supports_attention_backend = True


class OpenPanguVisionTransformerPretrainedModel(OpenPanguPreTrainedModel):
    config_class = OpenPanguV2VLVisionConfig
    _no_split_modules = ["OpenPanguV2VLVisionBlock"]

    def __init__(self, config: Any, *inputs: Any, **kwargs: Any) -> None:
        """Initialize the module using the configuration described by its class."""
        config = _shared_vision_config(config)
        super().__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.fullatt_block_indexes = config.fullatt_block_indexes
        self.window_size = config.window_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size
        self.patch_embed = OpenPanguVisionPatchEmbedding(config=config)
        self.layernorm_pre = OpenPanguLayerNorm(config.hidden_size, eps=config.norm_pre_eps)
        head_dim = config.hidden_size // config.num_heads

        self.position_embedding_type = config.position_embedding_type
        mrope_section_str = config.mrope_section
        mrope_section = [int(x) for x in mrope_section_str.split(',')] if isinstance(mrope_section_str,
                                                                                     str) else mrope_section_str
        rope_theta = config.rope_theta

        if self.position_embedding_type == '3d_rope':
            self.rotary_pos_emb = OpenPanguVideoRotaryEmbedding3D(
                kv_channels=head_dim,
                rotary_base=rope_theta,
                mrope_section=mrope_section,
            )
        else:
            self.rotary_pos_emb = OpenPanguVisionRotaryEmbedding(head_dim // 2, theta=rope_theta)

        self.blocks = nn.ModuleList([OpenPanguV2VLVisionBlock(config) for _ in range(config.depth)])
        self.select_layer = config.mm_unit_vision_select_layer
        self.select_index = [config.depth + i for i in self.select_layer]
        self.select_index = self.select_index[::-1]
        self.select_layer = [-1 * (i + 1) for i in range(len(self.select_index))]
        self.use_gatedmerger = config.use_gatedmerger
        if config.use_gatedmerger:
            self.merger = OpenPanguV2VLPatchMerger(
                dim=config.out_hidden_size,
                context_dim=config.hidden_size,
                spatial_merge_size=config.spatial_merge_size,
                use_gatedmerger=True
            )
        else:
            self.merger = nn.ModuleList(
                [
                    OpenPanguV2VLPatchMerger(
                        dim=config.out_hidden_size,
                        context_dim=config.hidden_size,
                        spatial_merge_size=config.spatial_merge_size,
                    )
                    for i in range(len(self.select_layer))
                ]
            )
        self.gradient_checkpointing = False
        self.take_indices = self.select_index

    def rot_pos_emb(self, grid_thw: Any) -> Any:
        """Rot pos emb."""
        pos_ids = []
        for t, h, w in grid_thw:
            hpos_ids = torch.arange(h).unsqueeze(1).expand(-1, w)
            hpos_ids = hpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            hpos_ids = hpos_ids.permute(0, 2, 1, 3)
            hpos_ids = hpos_ids.flatten()

            wpos_ids = torch.arange(w).unsqueeze(0).expand(h, -1)
            wpos_ids = wpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            wpos_ids = wpos_ids.permute(0, 2, 1, 3)
            wpos_ids = wpos_ids.flatten()
            pos_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
        pos_ids = torch.cat(pos_ids, dim=0)
        max_grid_size = grid_thw[:, 1:].max()
        rotary_pos_emb_full = self.rotary_pos_emb(max_grid_size)
        rotary_pos_emb = rotary_pos_emb_full[pos_ids].flatten(1)
        return rotary_pos_emb

    def get_window_index(self, grid_thw: Any) -> Any:
        """Return window index."""
        window_index: list = []
        cu_window_seqlens: list = [0]
        window_index_id = 0
        vit_merger_window_size = self.window_size // self.spatial_merge_size // self.patch_size

        for grid_t, grid_h, grid_w in grid_thw:
            llm_grid_h, llm_grid_w = (
                grid_h // self.spatial_merge_size,
                grid_w // self.spatial_merge_size,
            )
            index = torch.arange(grid_t * llm_grid_h * llm_grid_w).reshape(grid_t, llm_grid_h, llm_grid_w)
            pad_h = vit_merger_window_size - llm_grid_h % vit_merger_window_size
            pad_w = vit_merger_window_size - llm_grid_w % vit_merger_window_size
            num_windows_h = (llm_grid_h + pad_h) // vit_merger_window_size
            num_windows_w = (llm_grid_w + pad_w) // vit_merger_window_size
            index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
            index_padded = index_padded.reshape(
                grid_t,
                num_windows_h,
                vit_merger_window_size,
                num_windows_w,
                vit_merger_window_size,
            )
            index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(
                grid_t,
                num_windows_h * num_windows_w,
                vit_merger_window_size,
                vit_merger_window_size,
            )
            seqlens = (index_padded != -100).sum([2, 3]).reshape(-1)
            index_padded = index_padded.reshape(-1)
            index_new = index_padded[index_padded != -100]
            window_index.append(index_new + window_index_id)
            cu_seqlens_tmp = seqlens.cumsum(0) * self.spatial_merge_unit + cu_window_seqlens[-1]
            cu_window_seqlens.extend(cu_seqlens_tmp.tolist())
            window_index_id += (grid_t * llm_grid_h * llm_grid_w).item()
        window_index = torch.cat(window_index, dim=0)

        return window_index, cu_window_seqlens

    def _compute_pos_ids_3d(self, grid_thw: torch.Tensor) -> torch.Tensor:
        """Compute 3D RoPE position coordinates (with spatial_merge rearrangement)"""
        pos_ids = []
        for t_val, h, w in grid_thw:
            t_val, h, w = int(t_val), int(h), int(w)
            ms = self.spatial_merge_size

            tpos_ids = torch.arange(t_val).repeat_interleave(h * w)

            hpos_ids = torch.arange(h).unsqueeze(1).expand(-1, w)
            hpos_ids = hpos_ids.reshape(h // ms, ms, w // ms, ms).permute(0, 2, 1, 3).flatten()

            wpos_ids = torch.arange(w).unsqueeze(0).expand(h, -1)
            wpos_ids = wpos_ids.reshape(h // ms, ms, w // ms, ms).permute(0, 2, 1, 3).flatten()

            hw_ids = torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t_val, 1)
            thw_ids = torch.cat([tpos_ids.unsqueeze(-1), hw_ids], dim=-1)
            pos_ids.append(thw_ids)

        return torch.cat(pos_ids, dim=0)

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                The final hidden states of the model.
            grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image in LLM.

        Returns:
            `torch.Tensor`: hidden_states.
        """
        hidden_states = self.patch_embed(hidden_states)
        hidden_states = self.layernorm_pre(hidden_states)
        hidden_states = hidden_states.unsqueeze(1)  # [S, H] -> [S, 1, H] match megatron SBH

        # Compute RoPE freqs
        device = hidden_states.device
        if self.position_embedding_type == '3d_rope':
            rot_pos_ids = self._compute_pos_ids_3d(grid_thw).to(device)
            rotary_pos_emb = self.rotary_pos_emb.forward_from_positions(
                rot_pos_ids.unsqueeze(0)
            ).squeeze(0)  # [seq_len, head_dim/2]
        else:
            rotary_pos_emb = self.rot_pos_emb(grid_thw)  # [seq_len, head_dim/2]

        frequencies = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1).unsqueeze(0)
        position_embeddings = (
            frequencies.cos().to(hidden_states.dtype),
            frequencies.sin().to(hidden_states.dtype),
        )

        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0,
            dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
        intermediates = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            if layer_num in self.take_indices:
                intermediates.append(hidden_states)

        hidden_states = hidden_states.transpose(0, 1)  # [S, 1, H] -> [1, S, H] match megatron BSH
        if self.use_gatedmerger:
            hidden_states = self.merger(hidden_states)
        else:
            image_embeddings_list = []
            for idx, sl in enumerate(self.select_layer):
                image_embeddings_list.append(self.merger[idx](intermediates[sl].transpose(0, 1)))
            hidden_states = sum(image_embeddings_list)

        return hidden_states


@dataclass
class OpenPanguV2VLModelOutputWithPast(ModelOutput):
    r"""
    past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when
        `config.use_cache=True`):
        Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of shape
        `(batch_size, num_heads, sequence_length, embed_size_per_head)`)

        Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
        `past_key_values` input) to speed up sequential decoding.
    rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
        The rope index difference between sequence length and multimodal rope.
    """

    last_hidden_state: torch.FloatTensor = None
    past_key_values: Optional[list[torch.FloatTensor]] = None
    hidden_states: Optional[tuple[torch.FloatTensor]] = None
    attentions: Optional[tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.LongTensor] = None
    router_logits: Optional[tuple[torch.FloatTensor]] = None


class KwargsForCausalLM(FlashAttentionKwargs):
    ...


class OpenPanguV2VLTextModel(OpenPanguV2Model):
    """Text backbone facade for the multimodal architecture."""


class OpenPanguV2VLModel(OpenPanguPreTrainedModel):
    base_model_prefix = ""
    _checkpoint_conversion_mapping = {"^model": "language_model"}
    config_class = OpenPanguV2VLConfig
    _no_split_modules = [
        "OpenPanguV2TextDecoderLayer",
        "MTPLayer",
        "OpenPanguV2VLVisionBlock",
    ]

    def __init__(self, config: Any) -> None:
        """Initialize the module using the configuration described by its class."""
        config = _shared_vl_config(config)
        super().__init__(config)
        self.visual = OpenPanguVisionTransformerPretrainedModel._from_config(config.vision_config)
        self.language_model = OpenPanguV2VLTextModel(config.text_config)
        self.rope_deltas = None  # cache rope_deltas here
        self.use_mhc = self.config.text_config.use_mhc
        self.mhc_num_stream = self.config.text_config.mhc_num_stream
        self.visual.vision_projection = OpenPanguVisionProjection(config=config)

        # Initialize weights and apply final processing
        self.post_init()
        # delete parse_preprocess_params because it's useless

    def get_input_embeddings(self) -> Any:
        """Return input embeddings."""
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value: torch.Tensor) -> Any:
        """Set input embeddings."""
        self.language_model.set_input_embeddings(value)

    def set_decoder(self, decoder: Any) -> Any:
        """Set decoder."""
        self.language_model = decoder

    def get_decoder(self) -> Any:
        """Return decoder."""
        return self.language_model

    def get_rope_index(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            image_grid_thw: Optional[torch.LongTensor] = None,
            video_grid_thw: Optional[torch.LongTensor] = None,
            second_per_grid_ts: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return rope index."""
        del second_per_grid_ts
        spatial_merge_size = self.config.vision_config.spatial_merge_size
        image_token_id = self.config.image_token_id
        video_token_id = self.config.video_token_id
        vision_start_token_id = self.config.vision_start_token_id
        vision_end_token_id = self.config.vision_end_token_id
        tokens_per_second = self.config.vision_config.tokens_per_second
        mrope_position_deltas = []
        if input_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
            total_input_ids = input_ids
            if attention_mask is None:
                attention_mask = torch.ones_like(total_input_ids)
            position_ids = torch.ones(
                3,
                input_ids.shape[0],
                input_ids.shape[1],
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            video_idx = 0
            image_idx = 0
            attention_mask = attention_mask.to(total_input_ids.device)
            for i, sample_input_ids in enumerate(total_input_ids):
                sample_input_ids = sample_input_ids[attention_mask[i] == 1]
                input_tokens = sample_input_ids.tolist()
                src_item = input_tokens
                new_src_item: list[int] = []
                llm_pos_ids_list: list[torch.Tensor] = []

                idx = 0
                while idx < len(src_item):
                    new_src_item_len = len(new_src_item)
                    start_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    if src_item[idx] not in [video_token_id, image_token_id]:
                        new_src_item.append(src_item[idx])
                        llm_pos_ids = torch.tensor([start_idx], dtype=torch.long).expand(3, -1)
                        llm_pos_ids_list.append(llm_pos_ids.to(position_ids.device))
                    elif src_item[idx] == image_token_id:
                        grid_t = image_grid_thw[image_idx][0]
                        grid_hs = image_grid_thw[:, 1]
                        grid_ws = image_grid_thw[:, 2]
                        t_index = (torch.arange(grid_t) * 1 * tokens_per_second).long()
                        llm_pos_ids = self._get_llm_pos_ids_for_vision(
                            start_idx, image_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                        )
                        llm_pos_ids_list.append(llm_pos_ids.to(position_ids.device))
                        vision_seqlen = image_grid_thw[image_idx].prod() // (spatial_merge_size ** 2)
                        new_src_item.extend([image_token_id] * vision_seqlen)
                        image_idx += 1
                    else:
                        # Get the grid information of the current video
                        T = video_grid_thw[video_idx][0].item()
                        H = video_grid_thw[video_idx][1].item()
                        W = video_grid_thw[video_idx][2].item()
                        llm_H = H // spatial_merge_size
                        llm_W = W // spatial_merge_size
                        tokens_per_frame = llm_H * llm_W
                        # Get timestamps (one t value per frame)
                        t_index_all = (torch.arange(T)).long()
                        # Calculate the current starting position
                        start_pos = llm_pos_ids_list[-1].max().item() + 1 if llm_pos_ids_list else 0
                        current_pos = start_pos
                        # frame by frame processing
                        final_frame_time = T - 1  # Record the order of the last frame
                        for t in range(T):
                            # 1. Calculate the left placeholder position of the first frame, skip
                            if t != 0:
                                new_src_item.append(vision_start_token_id)  # For loop counting
                                bot_pos = torch.full((3, 1), current_pos, dtype=torch.long)
                                llm_pos_ids_list.append(bot_pos.to(position_ids.device))
                                current_pos += 1
                            # 2. Video tokens for frame t
                            # Construct a single frame of (t, h, w)
                            grid_h = torch.arange(llm_H).view(-1, 1).expand(-1, llm_W).flatten()
                            grid_w = torch.arange(llm_W).view(1, -1).expand(llm_H, -1).flatten()
                            # Here we don't add current_pos to h/w, just keep the original (t, h, w)
                            frame_pos = torch.stack(
                                [
                                    torch.full_like(grid_h, 0, dtype=torch.long),  # t
                                    grid_h,  # h
                                    grid_w  # w
                                ]
                            )  # shape: (3, tokens_per_frame)
                            frame_pos_with_offset = frame_pos + current_pos  # Current frame position offset
                            new_src_item.extend([video_token_id] * tokens_per_frame)  # For loop counting
                            llm_pos_ids_list.append(frame_pos_with_offset.to(position_ids.device))
                            current_pos += max(llm_H, llm_W)
                            # 3. Calculate the right placeholder position of the last frame and skip it
                            if t != final_frame_time:
                                new_src_item.append(vision_end_token_id)  # For loop counting
                                eot_pos = torch.full((3, 1), current_pos, dtype=torch.long)
                                llm_pos_ids_list.append(eot_pos.to(position_ids.device))
                                current_pos += 1
                        video_idx += 1
                    # Move to the next token
                    idx += len(new_src_item) - new_src_item_len
                llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
                position_ids[..., i, attention_mask[i] == 1] = llm_positions.to(position_ids.device)
                mrope_position_delta = llm_positions.max() + 1 - len(total_input_ids[i])
                mrope_position_deltas.append(mrope_position_delta)
            mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
            return position_ids, mrope_position_deltas
        if attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(attention_mask.device)
            max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
            mrope_position_deltas = max_position_ids + 1 - attention_mask.shape[-1]
        else:
            position_ids = (
                torch.arange(input_ids.shape[1], device=input_ids.device)
                .view(1, 1, -1)
                .expand(3, input_ids.shape[0], -1)
            )
            mrope_position_deltas = torch.zeros(
                [input_ids.shape[0], 1],
                device=input_ids.device,
                dtype=input_ids.dtype,
            )

        return position_ids, mrope_position_deltas

    def _get_llm_pos_ids_for_vision(
            self,
            start_idx: int,
            vision_idx: int,
            spatial_merge_size: int,
            t_index: list[int],
            grid_hs: torch.Tensor,
            grid_ws: torch.Tensor,
    ) -> torch.Tensor:
        llm_pos_ids_list = []
        llm_grid_h = grid_hs[vision_idx] // spatial_merge_size
        llm_grid_w = grid_ws[vision_idx] // spatial_merge_size
        h_index = (
            torch.arange(llm_grid_h)
            .to(llm_grid_h.device)
            .view(1, -1, 1)
            .expand(len(t_index), -1, llm_grid_w)
            .flatten()
        )
        w_index = (
            torch.arange(llm_grid_w)
            .to(llm_grid_h.device)
            .view(1, 1, -1)
            .expand(len(t_index), llm_grid_h, -1)
            .flatten()
        )
        t_index_tensor = (
            torch.Tensor(t_index)
            .to(llm_grid_h.device)
            .view(-1, 1)
            .expand(-1, llm_grid_h * llm_grid_w)
            .long()
            .flatten()
        )
        _llm_pos_ids = torch.stack([t_index_tensor, h_index, w_index])
        llm_pos_ids_list.append(_llm_pos_ids + start_idx)
        llm_pos_ids = torch.cat(llm_pos_ids_list, dim=1)
        return llm_pos_ids

    def get_video_features(
            self,
            pixel_values_videos: torch.FloatTensor,
            video_grid_thw: Optional[torch.LongTensor] = None,
    ) -> Any:
        """
        Encodes videos into continuous embeddings that can be forwarded to the language model.

        Args:
            pixel_values_videos (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
                The tensors corresponding to the input videos.
            video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
                The temporal, height and width of feature shape of each video in LLM.
        """
        pixel_values_videos = pixel_values_videos.type(self.visual.dtype)
        video_embeds = self.visual(pixel_values_videos, grid_thw=video_grid_thw)

        video_embeds = self.visual.vision_projection(video_embeds)
        video_embeds = video_embeds.squeeze(0)
        split_sizes = (video_grid_thw.prod(-1) // self.visual.spatial_merge_size ** 2).tolist()
        video_embeds = torch.split(video_embeds, split_sizes)
        return video_embeds

    def get_image_features(
            self,
            pixel_values: torch.FloatTensor,
            image_grid_thw: Optional[torch.LongTensor] = None,
    ) -> Any:
        """
        Encodes images into continuous embeddings that can be forwarded to the language model.

        Args:
            pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
                The tensors corresponding to the input images.
            image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
                The temporal, height and width of feature shape of each image in LLM.
        """
        pixel_values = pixel_values.type(self.visual.dtype)
        image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
        image_embeds = self.visual.vision_projection(image_embeds)
        image_embeds = image_embeds.squeeze(0)
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size ** 2).tolist()
        image_embeds = torch.split(image_embeds, split_sizes)
        return image_embeds

    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            mome_mask: Optional[torch.Tensor] = None,
            swa_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[list[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            pixel_values: Optional[torch.Tensor] = None,
            pixel_values_videos: Optional[torch.FloatTensor] = None,
            image_grid_thw: Optional[torch.LongTensor] = None,
            video_grid_thw: Optional[torch.LongTensor] = None,
            rope_deltas: Optional[torch.LongTensor] = None,
            cache_position: Optional[torch.LongTensor] = None,
            second_per_grid_ts: Optional[torch.Tensor] = None,
            direct_input: bool = False,
            actual_seq_len: Any = None,
            input_dump_dir: Any = None,
            mask_dump_dir: Any = None,
            global_input_ids: Optional[torch.LongTensor] = None,
            cp_rank: int = 0,
            cp_size: int = 1,
            **kwargs: Unpack[KwargsForCausalLM],
    ) -> Union[tuple, OpenPanguV2VLModelOutputWithPast]:
        r"""
        pixel_values_videos (`torch.FloatTensor` of shape `(seq_length,
            num_channels * temporal_size * image_size * image_size)):
            The tensors corresponding to the input videos. Pixel values can be obtained using
            [`AutoImageProcessor`]. See [`OpenPanguV2VLImageProcessor.__call__`] for details. [`OpenPanguV2VLProcessor`]
                uses
            [`OpenPanguV2VLImageProcessor`] for processing videos.
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
            The rope index difference between sequence length and multimodal rope.
        second_per_grid_ts (`torch.Tensor` of shape `(num_videos)`, *optional*):
            The time interval (in seconds) for each grid along the temporal dimension in the 3D position IDs.
        """
        del direct_input, input_dump_dir, mask_dump_dir
        if cp_size < 1 or not 0 <= cp_rank < cp_size:
            raise ValueError("Invalid decoder CP rank or size")
        if global_input_ids is not None:
            input_ids = global_input_ids
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        # Multimodal inputs are replicated before language-model tensor sharding.
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)  # input_ids: Replicate -> inputs_embeds(Replicate)

            # 封装module：当前视觉输入统一走 video 分支。
            if pixel_values is not None:
                raise ValueError("pixel_values must be None; use the video branch")
            if image_grid_thw is not None:
                raise ValueError("image_grid_thw must be None; use the video branch")
            if pixel_values_videos is not None:
                video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
                video_embeds = torch.cat(video_embeds, dim=0)
                video_mask = input_ids == self.config.video_token_id
                if not is_torchdynamo_compiling() and video_mask.sum() != video_embeds.shape[0]:
                    raise ValueError(
                        f"Video features and video tokens do not match: "
                        f"tokens: {video_mask.sum()}, features: {video_embeds.shape[0]}"
                    )
                video_mask = video_mask.to(inputs_embeds.device)
                video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = _insert_video_features_by_row(inputs_embeds, video_mask, video_embeds)

        if actual_seq_len is None and attention_mask is None:
            if position_ids is None:
                actual_seq_len = [inputs_embeds.shape[1] * (index + 1) for index in range(inputs_embeds.shape[0])]
            else:
                if position_ids.ndim != 2 or position_ids.shape[0] != 1:
                    raise ValueError("Packed position_ids must have shape (1, sequence_length)")
                total_seq_len = position_ids.shape[-1]
                flat_pos_id = position_ids.view(-1)
                zero_idx = torch.where(flat_pos_id == 0)[0]
                actual_seq_len = zero_idx[1:].tolist()
                actual_seq_len.append(total_seq_len)

        # Postpone repeat operation
        if self.use_mhc:
            inputs_embeds = inputs_embeds.repeat(1, 1, self.mhc_num_stream)

        if input_ids is not None and (position_ids is None or position_ids.ndim == 2):
            position_ids, rope_deltas = self.get_rope_index(
                input_ids.cpu(),
                image_grid_thw.cpu() if image_grid_thw is not None else None,
                video_grid_thw.cpu() if video_grid_thw is not None else None,
                second_per_grid_ts,
                attention_mask.cpu() if attention_mask is not None else None
            )
            self.rope_deltas = rope_deltas.to(device=input_ids.device)
            position_ids = position_ids.to(device=input_ids.device)

        # Shared attention consumes the caller's mask and packed boundaries directly.
        # DSA accepts packed boundaries only; its validation rejects explicit masks.
        swa_mask = mome_mask = None

        # Construct future-token embeddings on the global packed sequence.
        # The existing CP and TP wrappers then slice every stream together,
        # preserving tokens that cross a CP/TP shard boundary.
        num_mtp_layers = self.config.text_config.num_nextn_predict_layers
        mtp_prepacked = num_mtp_layers > 0
        if mtp_prepacked:
            sequence_length = inputs_embeds.size(1)
            single_stream = inputs_embeds[..., :self.config.text_config.hidden_size]
            padded = F.pad(single_stream, (0, 0, 0, num_mtp_layers), value=0)
            mtp_streams = [
                padded[:, offset:offset + sequence_length]
                for offset in range(1, num_mtp_layers + 1)
            ]
            inputs_embeds = torch.cat([inputs_embeds, *mtp_streams], dim=-1)

        if attention_mask is not None and attention_mask.ndim == 2:
            if attention_mask.shape != inputs_embeds.shape[:2]:
                raise ValueError("Video-text padding mask must cover the complete fused sequence")
            valid = attention_mask.bool()
            attention_mask = valid[:, None, :, None] & valid[:, None, None, :]

        if cp_size > 1:
            sequence_length = inputs_embeds.shape[1]
            if sequence_length % cp_size:
                raise ValueError("Fused video-text sequence must be divisible by CP degree")
            local_length = sequence_length // cp_size
            start = cp_rank * local_length
            inputs_embeds = inputs_embeds.narrow(1, start, local_length).contiguous()
            if position_ids is not None:
                position_ids = position_ids.narrow(-1, start, local_length).contiguous()

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            swa_mask=swa_mask,
            mome_mask=mome_mask,
            actual_seq_len=actual_seq_len,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            mtp_prepacked=mtp_prepacked,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            direct_input=kwargs.pop('direct_input', False),
            **kwargs,
        )

        output = OpenPanguV2VLModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
            router_logits=outputs.router_logits,
        )
        return output if return_dict else output.to_tuple()


@dataclass
class OpenPanguV2VLCausalLMOutputWithPast(ModelOutput):
    r"""
    loss (`torch.FloatTensor` of shape `(1,)`, *optional*, returned when `labels` is provided):
        Language modeling loss (for next-token prediction).
    logits (`torch.FloatTensor` of shape `(batch_size, sequence_length, config.vocab_size)`):
        Prediction scores of the language modeling head (scores for each vocabulary token before SoftMax).
    past_key_values (`tuple(tuple(torch.FloatTensor))`, *optional*, returned when `use_cache=True` is passed or when
        `config.use_cache=True`):
        Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of shape
        `(batch_size, num_heads, sequence_length, embed_size_per_head)`)

        Contains pre-computed hidden-states (key and values in the self-attention blocks) that can be used (see
        `past_key_values` input) to speed up sequential decoding.
    rope_deltas (`torch.LongTensor` of shape `(batch_size, )`, *optional*):
        The rope index difference between sequence length and multimodal rope.
    """

    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[list[torch.FloatTensor]] = None
    hidden_states: Optional[tuple[torch.FloatTensor]] = None
    attentions: Optional[tuple[torch.FloatTensor]] = None
    rope_deltas: Optional[torch.LongTensor] = None
    aux_loss: Optional[torch.FloatTensor] = None


class OpenPanguV2VL(OpenPanguPreTrainedModel, GenerationMixin):
    _checkpoint_conversion_mapping = {
        "^visual": "model.visual",
        r"^model(?!\.(language_model|visual|lm_head))": "model.language_model",
    }

    @classmethod
    def from_config(cls, config: OpenPanguV2VLConfig, **kwargs: Any) -> "OpenPanguV2VL":
        """Construct the multimodal architecture through the public HyperAutoModel factory."""
        del kwargs
        return cls(config)

    def __init__(self, config: Any) -> None:
        """Initialize the module using the configuration described by its class."""
        config = _shared_vl_config(config)
        super().__init__(config)
        self.model = OpenPanguV2VLModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> Any:
        """Return input embeddings."""
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value: torch.Tensor) -> Any:
        """Set input embeddings."""
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self) -> Any:
        """Return output embeddings."""
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: Any) -> Any:
        """Set output embeddings."""
        self.lm_head = new_embeddings

    def set_decoder(self, decoder: Any) -> Any:
        """Set decoder."""
        self.model.set_decoder(decoder)

    def get_decoder(self) -> Any:
        """Return decoder."""
        return self.model.get_decoder()

    def get_video_features(
            self,
            pixel_values_videos: torch.FloatTensor,
            video_grid_thw: Optional[torch.LongTensor] = None,
    ) -> Any:
        """Return video features."""
        return self.model.get_video_features(pixel_values_videos, video_grid_thw)

    def get_image_features(
            self,
            pixel_values: torch.FloatTensor,
            image_grid_thw: Optional[torch.LongTensor] = None,
    ) -> Any:
        """Return image features."""
        return self.model.get_image_features(pixel_values, image_grid_thw)

    # Make modules available throught conditional class for BC
    @property
    def language_model(self) -> Any:
        """Language model."""
        return self.model.language_model

    @property
    def visual(self) -> Any:
        """Visual."""
        return self.model.visual

    def _compute_mtp_loss(self, logits, labels, num_mtp_streams, **kwargs):
        """Shift and mask all MTP targets globally before selecting the local CP interval."""
        global_labels = kwargs.pop("global_labels", None)
        cp_rank, cp_size = kwargs.pop("cp_rank", 0), kwargs.pop("cp_size", 1)
        target_start, target_length = 0, None
        if global_labels is not None:
            labels = global_labels
            kwargs.pop("shift_labels", None)
            target_length = logits.shape[1]
            if labels.shape[-1] != target_length * cp_size:
                raise ValueError("Global MTP labels must cover every CP query interval")
            target_start = cp_rank * target_length
        return compute_mtp_loss(logits, labels, num_mtp_streams, self.config.text_config.vocab_size,
                                self.loss_function, getattr(self.config.text_config, "mtp_loss_weight", 1.0),
                                target_start=target_start, target_length=target_length, **kwargs)

    @can_return_tuple
    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[list[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            pixel_values: Optional[torch.Tensor] = None,
            pixel_values_videos: Optional[torch.FloatTensor] = None,
            image_grid_thw: Optional[torch.LongTensor] = None,
            video_grid_thw: Optional[torch.LongTensor] = None,
            rope_deltas: Optional[torch.LongTensor] = None,
            cache_position: Optional[torch.LongTensor] = None,
            second_per_grid_ts: Optional[torch.Tensor] = None,
            **kwargs: Unpack[KwargsForCausalLM],
    ) -> Union[tuple, OpenPanguV2VLCausalLMOutputWithPast]:
        """Execute the single-device forward contract."""
        del rope_deltas
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs[0]
        num_mtp_streams = self.config.text_config.num_nextn_predict_layers + 1
        mtp_aux_loss = None
        if num_mtp_streams > 1:
            hidden_states = torch.cat(
                hidden_states.chunk(num_mtp_streams, dim=-1), dim=0
            )
        # Keep vocab-shard gradients in FP32 until their TP sum is complete.
        # Casting after this autograd boundary would round each shard to BF16
        # before summation in backward, unlike Megatron's FP32 lm head.
        hidden_states = hidden_states.float()

        logits = self.lm_head(hidden_states)
        loss = None
        if labels is not None:
            if num_mtp_streams > 1:
                mtp_loss_function = getattr(self, "_mtp_loss_function", None)
                if mtp_loss_function is None:
                    loss = self._compute_mtp_loss(logits, labels, num_mtp_streams, **kwargs)
                else:
                    mtp_aux_loss = mtp_loss_function(
                        logits=logits,
                        labels=labels,
                        num_mtp_streams=num_mtp_streams,
                        vocab_size=self.config.text_config.vocab_size,
                        mtp_loss_weight=getattr(self.config.text_config, "mtp_loss_weight", 1.0),
                    )
            else:
                loss = self.loss_function(
                    logits=logits,
                    labels=labels,
                    vocab_size=self.config.text_config.vocab_size,
                    **kwargs,
                )

        # PPO log-prob and entropy consume the main stream only. The caller
        # explicitly adds aux_loss to the actor objective.
        if num_mtp_streams > 1:
            main_batch_size = logits.shape[0] // num_mtp_streams
            logits = logits[:main_batch_size]

        return OpenPanguV2VLCausalLMOutputWithPast(
            loss=loss,
            aux_loss=mtp_aux_loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=outputs.rope_deltas,
        )

    def prepare_inputs_for_generation(
            self,
            input_ids: torch.Tensor,
            past_key_values: Any = None,
            attention_mask: torch.Tensor | None = None,
            inputs_embeds: torch.Tensor | None = None,
            cache_position: Any = None,
            position_ids: torch.Tensor | None = None,
            use_cache: bool = True,
            pixel_values: torch.Tensor | None = None,
            pixel_values_videos: torch.Tensor | None = None,
            image_grid_thw: torch.Tensor | None = None,
            video_grid_thw: torch.Tensor | None = None,
            second_per_grid_ts: Any = None,
            **kwargs: Any,
    ) -> Any:
        # Overwritten -- in specific circumstances we don't want to forward image inputs to the model
        """Prepare inputs for generation."""
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            use_cache=use_cache,
            **kwargs,
        )

        # OpenPangu-VL position_ids are prepareed with rope_deltas in forward
        model_inputs["position_ids"] = None

        if cache_position[0] != 0:
            model_inputs["pixel_values"] = None
            model_inputs["pixel_values_videos"] = None

        return model_inputs

    def _get_image_nums_and_video_nums(
            self,
            input_ids: Optional[torch.LongTensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        image_token_id = self.config.image_token_id
        video_token_id = self.config.video_token_id
        vision_start_token_id = self.config.vision_start_token_id

        vision_start_mask = input_ids == vision_start_token_id
        vision_first_mask = torch.roll(vision_start_mask, shifts=1, dims=1)
        image_mask = input_ids == image_token_id
        video_mask = input_ids == video_token_id
        image_nums = torch.sum(vision_first_mask & image_mask, dim=1)
        video_nums = torch.sum(vision_first_mask & video_mask, dim=1)

        return image_nums, video_nums

    def _expand_inputs_for_generation(
            self,
            expand_size: int = 1,
            is_encoder_decoder: bool = False,
            input_ids: Optional[torch.LongTensor] = None,
            **model_kwargs,
    ) -> tuple[torch.LongTensor, dict[str, Any]]:
        # Overwritten -- Support for expanding tensors without a batch size dimension
        # e.g., pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw, second_per_grid_t
        # pixel_values.shape[0] is sum(seqlen_images for samples)
        # image_grid_thw.shape[0] is sum(num_images for samples)

        if expand_size == 1:
            return input_ids, model_kwargs

        visual_keys = [
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "second_per_grid_ts",
        ]

        def _expand_dict_for_generation_visual(dict_to_expand):
            image_grid_thw = model_kwargs.get("image_grid_thw", None)
            video_grid_thw = model_kwargs.get("video_grid_thw", None)
            image_nums, video_nums = self._get_image_nums_and_video_nums(input_ids)

            def _repeat_interleave_samples(x, lengths, repeat_times):
                samples = torch.split(x, lengths)
                repeat_args = [repeat_times] + [1] * (x.dim() - 1)
                result = torch.cat([sample.repeat(*repeat_args) for sample in samples], dim=0)
                return result

            for key in dict_to_expand:
                if key == "pixel_values":
                    # split images into samples
                    samples = torch.split(image_grid_thw, list(image_nums))
                    # compute the sequence length of images for each sample
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "image_grid_thw":
                    # get the num of images for each sample
                    lengths = list(image_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "pixel_values_videos":
                    samples = torch.split(video_grid_thw, list(video_nums))
                    lengths = [torch.prod(sample, dim=1).sum() for sample in samples]
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "video_grid_thw":
                    lengths = list(video_nums)
                    dict_to_expand[key] = _repeat_interleave_samples(
                        dict_to_expand[key], lengths=lengths, repeat_times=expand_size
                    )
                elif key == "second_per_grid_ts":
                    if not isinstance(dict_to_expand[key], list):
                        raise TypeError(
                            f"Expected value for key '{key}' to be a list,but got {type(dict_to_expand[key])} instead."
                        )
                    tensor = torch.tensor(dict_to_expand[key])
                    lengths = list(video_nums)
                    tensor = _repeat_interleave_samples(tensor, lengths=lengths, repeat_times=expand_size)
                    dict_to_expand[key] = tensor.tolist()
            return dict_to_expand

        def _expand_dict_for_generation(dict_to_expand):
            for key in dict_to_expand:
                if key != "cache_position":
                    if (
                            dict_to_expand[key] is not None
                            and isinstance(dict_to_expand[key], torch.Tensor)
                            and key not in visual_keys
                    ):
                        dict_to_expand[key] = dict_to_expand[key].repeat_interleave(expand_size, dim=0)
            return dict_to_expand

        # input_ids is required for expanding visual inputs
        # If input_ids is unavailable, visual inputs will not be used;
        # therefore, there is no need to expand visual inputs.
        if input_ids is not None and input_ids.numel() != 0:
            model_kwargs = _expand_dict_for_generation_visual(model_kwargs)

        if input_ids is not None:
            input_ids = input_ids.repeat_interleave(expand_size, dim=0)

        model_kwargs = _expand_dict_for_generation(model_kwargs)

        if is_encoder_decoder:
            if model_kwargs.get("encoder_outputs") is None:
                raise ValueError("If `is_encoder_decoder` is True, make sure that `encoder_outputs` is defined.")
            model_kwargs["encoder_outputs"] = _expand_dict_for_generation(model_kwargs["encoder_outputs"])

        return input_ids, model_kwargs
