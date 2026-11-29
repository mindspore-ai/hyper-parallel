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
"""OpenPangu text model assembled from shared HyperParallel modules."""

# Portions Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from __future__ import annotations

import math
from copy import copy
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers.cache_utils import Cache
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (MoeCausalLMOutputWithPast,
                                           MoeModelOutputWithPast)
from transformers.modeling_utils import PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, can_return_tuple
from transformers.utils.generic import check_model_inputs

from hyper_parallel.components.modules import (
    MHCPost,
    MHCPre,
    MhcPreModule,
    MTPLayer,
    RMSNorm,
    SwiGLUMLP,
)
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsModule
from hyper_parallel.components.modules.moe.shared_expert import SharedExpertModule
from hyper_parallel.core.dtensor.dtensor import DTensor, distribute_tensor

from .checkpoint_mapping import register_openpangu_checkpoint_mapping
from .components.loss import compute_mtp_loss
from .components.attention import OpenPanguV2MultiLatentAttention, OpenPanguV2DeepseekSparseAttention
from .components.moe import OpenPanguV2MoE
from .components.rotary import MultimodalRotaryEmbedding
from .configuration_openpangu_v2vl import OpenPanguV2VLTextConfig
from .components import (
    OpenPanguV2MhcPostProcess, OpenPanguV2MhcPostProcessModule, OpenPanguV2Scale,
)

register_openpangu_checkpoint_mapping()

PANGU_ATTENTION_CLASSES = {"mla": OpenPanguV2MultiLatentAttention, "dsa": OpenPanguV2DeepseekSparseAttention}


def _layer_numbers(layers: Any, offset: int = 0) -> set[int]:
    """Resolve legacy string layer numbers or offset iterable layer indices."""
    if not layers:
        return set()
    if isinstance(layers, str):
        return set(map(int, layers.split(","))) if layers.strip() else set()
    return {int(layer) + offset for layer in layers}


def openpangu_v2_bias_dropout_add(x_with_bias: Any, residual: torch.Tensor, prob: float, training: Any,
                                  fp32_residual_connection: bool = False) -> Any:
    """Bias-dropout-add: add bias (if present), apply dropout, add residual."""
    x, bias = x_with_bias
    if not fp32_residual_connection:
        residual = residual.to(x.dtype)
    if bias is not None:
        x = x + bias
    out = F.dropout(x, p=prob, training=training)
    return residual + out


class OpenPanguV2TextDecoderLayer(GradientCheckpointingLayer):
    """Base class for standalone transformer layers.

    Contains the decoder logic (residual connections, normalization,
    and MHC integration) used by regular transformer layers. MTP layers compose
    this module instead of inheriting from it.
    """

    def __init__(self, config: OpenPanguV2VLTextConfig, layer_idx: int) -> None:
        """Initialize the module using the configuration described by its class."""
        super().__init__()
        if config.hidden_act not in ("silu", "swiglu") or not config.gated_linear_unit:
            raise ValueError("OpenPangu text MLP requires a gated SiLU/SwiGLU activation")
        self.config = config
        self.layer_idx = layer_idx
        self.layer_number = layer_idx + 1  # Legacy 1-based internal numbering.
        self.is_mtp = layer_idx >= config.num_hidden_layers
        self.hidden_dropout = config.hidden_dropout
        self.fp32_residual_connection = config.fp32_residual_connection

        self.use_sandwich_norm = config.sandwich_norm
        self.ffn_pre_norm_scale = config.ffn_pre_norm_scale
        self.attn_pre_norm_scale = config.attn_pre_norm_scale

        # --- Input layernorm ---
        self.input_layernorm = RMSNorm(hidden_size=config.hidden_size, eps=config.rms_norm_eps)
        if config.perform_initialization:
            with torch.no_grad():
                if self.attn_pre_norm_scale != 1.0:
                    self.input_layernorm.weight.data *= self.attn_pre_norm_scale

        # --- Self attention ---
        if self.layer_number in _layer_numbers(config.dsa_layers, offset=1):
            attention_type = "dsa"
        elif config.use_mla:
            attention_type = "mla"
        else:
            raise ValueError("[GQA Error] OpenPangu V2 does not support vanilla GQA attention.")
        self.self_attention = PANGU_ATTENTION_CLASSES[attention_type](
            config=config, layer_idx=layer_idx,
        )

        # --- Sandwich norm for attention ---
        if self.use_sandwich_norm:
            if config.use_sandwich_post_scale:
                self.post_self_attn_layernorm = OpenPanguV2Scale(
                    dim=config.hidden_size,
                    scale=config.attn_post_norm_scale,
                )
            else:
                self.post_self_attn_layernorm = RMSNorm(hidden_size=config.hidden_size, eps=config.rms_norm_eps)
                if config.perform_initialization:
                    with torch.no_grad():
                        scale_val = config.attn_post_norm_scale
                        if scale_val is not None and scale_val != 1.0:
                            self.post_self_attn_layernorm.weight.data *= scale_val

        # --- Pre-MLP layernorm ---
        self.pre_mlp_layernorm = RMSNorm(hidden_size=config.hidden_size, eps=config.rms_norm_eps)
        if config.perform_initialization:
            with torch.no_grad():
                if self.ffn_pre_norm_scale != 1.0:
                    self.pre_mlp_layernorm.weight.data *= self.ffn_pre_norm_scale

        # --- MLP or MoE ---
        if self._should_use_moe():
            self.mlp = OpenPanguV2MoE(config)
        else:
            self.mlp = SwiGLUMLP(config=config)

        # --- Sandwich norm for MLP ---
        if self.use_sandwich_norm:
            if config.use_sandwich_post_scale:
                self.post_mlp_layernorm = OpenPanguV2Scale(
                    dim=config.hidden_size,
                    scale=config.ffn_post_norm_scale,
                )
            else:
                self.post_mlp_layernorm = RMSNorm(hidden_size=config.hidden_size, eps=config.rms_norm_eps)
                if config.perform_initialization:
                    with torch.no_grad():
                        scale_val = config.ffn_post_norm_scale
                        if scale_val is not None and scale_val != 1.0:
                            self.post_mlp_layernorm.weight.data *= scale_val

        # --- Post norm ---
        if config.post_norm_layers:
            self.use_post_norm = (self.layer_number - 1) in config.post_norm_layers
        else:
            self.use_post_norm = False

        if self.use_post_norm:
            # When use_mhc and not MTP, hidden_size is expanded by mhc_num_stream
            if config.use_mhc and not self.is_mtp:
                block_ln_hidden_size = config.hidden_size * config.mhc_num_stream
            else:
                block_ln_hidden_size = config.hidden_size
            self.block_post_layernorm = RMSNorm(
                hidden_size=block_ln_hidden_size, eps=config.rms_norm_eps,
            )
            if config.perform_initialization:
                with torch.no_grad():
                    self.block_post_layernorm.weight.data *= config.post_norm_scale
        else:
            self.block_post_layernorm = nn.Identity()

        # --- MHC modules ---
        if config.use_mhc and not self.is_mtp:
            mhc_config = copy(config)
            mhc_config.backend = config.mhc_backend
            mhc_config.num_stream = config.mhc_num_stream
            mhc_config.sinkhorn_iters = config.mhc_recur_norm
            mhc_config.norm_eps = getattr(config, "norm_eps", config.hc_eps)
            mhc_config.use_gamma = config.mhc_use_gamma
            self.attn_mhc_pre_module = MHCPre(config=mhc_config)
            # Native model initialization owns the stream-specific branch coefficients.
            self.attn_mhc_pre_module._hp_reset_after_materialization = False
            self.attn_mhc_pre_module._pangu_init_stream = self.layer_number % config.mhc_num_stream
            self.attn_mhc_pre_module.phi._pangu_init_role = "input"
            if config.perform_initialization:
                config._standalone_init_weights(self.attn_mhc_pre_module.phi)
            self.attn_mhc_post_module = MHCPost(config=mhc_config)
            self.mlp_mhc_pre_module = MHCPre(config=mhc_config)
            self.mlp_mhc_pre_module._hp_reset_after_materialization = False
            self.mlp_mhc_pre_module._pangu_init_stream = self.layer_number % config.mhc_num_stream
            self.mlp_mhc_pre_module.phi._pangu_init_role = "input"
            if config.perform_initialization:
                config._standalone_init_weights(self.mlp_mhc_pre_module.phi)
            self.mlp_mhc_post_module = MHCPost(config=mhc_config)

        # --- Merge MHC module (conditional) ---
        if config.use_mhc and self.layer_number == config.num_hidden_layers and not self.is_mtp:
            self.merge_mhc_module = OpenPanguV2MhcPostProcess(
                config=config,
                layer_number=self.layer_number,
            )

    def _should_use_moe(self):
        """Determine whether this layer should use MoE instead of dense MLP."""
        if self.config.n_routed_experts is None or self.config.n_routed_experts <= 1:
            return False
        # Layers in moe_layers_replaced_as_dense use dense MLP instead of MoE
        moe_layers_replaced_as_dense = list(range(self.config.first_k_dense_replace))
        if (self.layer_number - 1) in moe_layers_replaced_as_dense:
            return False
        return True

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: Any = None,
        actual_seq_len: Any = None,
        mome_mask: torch.Tensor | None = None,
        kv_reuse_states: Any = None,
    ) -> Any:
        """Run attention, MLP/MoE, residual, normalization, and optional MHC processing."""
        del mome_mask, kv_reuse_states
        use_mhc = self.config.use_mhc

        # ===== Attention block =====
        residual = hidden_states
        if use_mhc and not self.is_mtp:
            hidden_states, h_post, h_res, fused_residual = self.attn_mhc_pre_module(hidden_states)
            if fused_residual is not None:
                residual = fused_residual

        # Input layernorm
        input_layernorm_output = self.input_layernorm(hidden_states)

        # Self attention
        attention_output, _ = self.self_attention(
            input_layernorm_output,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            actual_seq_len=actual_seq_len,
        )
        attention_output_with_bias = attention_output, None

        # Sandwich norm for attention
        if self.use_sandwich_norm:
            attention_output, attention_bias = attention_output_with_bias
            if attention_bias is not None:
                attention_output = attention_output + attention_bias
            attention_output_with_bias = (
                self.post_self_attn_layernorm(attention_output), None
            )

        # MHC post for attention (or bias_dropout_add)
        if use_mhc and not self.is_mtp:
            hidden_states = self.attn_mhc_post_module(
                attention_output_with_bias[0],
                residual=residual,
                h_post=h_post,
                h_res=h_res,
            )
        else:
            hidden_states = openpangu_v2_bias_dropout_add(
                attention_output_with_bias,
                residual,
                self.hidden_dropout,
                self.training,
                self.fp32_residual_connection,
            )

        # ===== MLP block =====

        residual = hidden_states
        if use_mhc and not self.is_mtp:
            hidden_states, h_post, h_res, fused_residual = self.mlp_mhc_pre_module(hidden_states)
            if fused_residual is not None:
                residual = fused_residual

        # Pre-MLP layernorm
        pre_mlp_layernorm_output = self.pre_mlp_layernorm(hidden_states)

        # Shared dense and MoE modules both return a Tensor with bias already applied.
        # FP32 routing weights may promote MoE outputs; norms and MHC consume the activation dtype.
        mlp_output_with_bias = self.mlp(pre_mlp_layernorm_output).to(pre_mlp_layernorm_output.dtype), None

        # Sandwich norm for MLP
        if self.use_sandwich_norm:
            mlp_output, mlp_bias = mlp_output_with_bias
            if mlp_bias is not None:
                mlp_output = mlp_output + mlp_bias
            mlp_output_with_bias = (
                self.post_mlp_layernorm(mlp_output), None
            )

        # MHC post for MLP (or bias_dropout_add)
        if use_mhc and not self.is_mtp:
            hidden_states = self.mlp_mhc_post_module(
                mlp_output_with_bias[0],
                residual=residual,
                h_post=h_post,
                h_res=h_res,
            )
        else:
            hidden_states = openpangu_v2_bias_dropout_add(
                mlp_output_with_bias,
                residual,
                self.hidden_dropout,
                self.training,
                self.fp32_residual_connection,
            )

        # Block post layernorm
        hidden_states = self.block_post_layernorm(hidden_states)

        # Merge MHC module (conditional)
        if use_mhc and self.layer_number == self.config.num_hidden_layers and not self.is_mtp:
            hidden_states = self.merge_mhc_module(hidden_states)

        # make_viewless_tensor replacement: passthrough
        return hidden_states


class OpenPanguV2PreTrainedModel(PreTrainedModel):
    config: OpenPanguV2VLTextConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["OpenPanguV2TextDecoderLayer", "MTPLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": OpenPanguV2TextDecoderLayer,
    }

    def _init_weights(self, module, init_role=None):
        init_role = init_role or getattr(module, "_pangu_init_role", None)
        num_layers = self.config.num_hidden_layers + self.config.num_nextn_predict_layers
        if getattr(module, "_pangu_embedding_init", False):
            std = self.config.hidden_size ** -0.5
            torch.nn.init.trunc_normal_(
                module.weight, mean=0.0, std=std, a=-2 * std, b=2 * std
            )
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()
            return
        if isinstance(module, nn.Parameter):
            std = self.config.initializer_range
            if init_role == "output":
                std /= math.sqrt(2.0 * num_layers)
            elif init_role != "input":
                raise ValueError(f"Unknown Pangu initialization role: {init_role}")
            torch.nn.init.normal_(module, mean=0.0, std=std)
            return
        initialize_linear = isinstance(module, nn.Linear) and init_role is not None
        if (
            initialize_linear
            and self.config.perform_initialization
            and not getattr(module, "_pangu_role_init_applied", False)
        ):
            std = self.config.initializer_range
            if init_role == "output":
                std /= math.sqrt(2.0 * num_layers)
            elif init_role != "input":
                raise ValueError(f"Unknown Pangu initialization role: {init_role}")
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
            module._pangu_role_init_applied = True
        elif isinstance(module, (MhcPreModule, OpenPanguV2MhcPostProcessModule)):
            with torch.no_grad():
                if not getattr(module.branch_alpha, "_is_hf_initialized", False):
                    module.branch_alpha.fill_(self.config.mhc_init_alpha)
                if not getattr(module.branch_beta, "_is_hf_initialized", False):
                    beta = torch.zeros(module.branch_beta.shape, device=module.branch_beta.device,
                                       dtype=module.branch_beta.dtype)
                    if isinstance(module, MhcPreModule):
                        beta[module._pangu_init_stream] = 1
                        beta[2 * module.num_stream:].copy_(torch.eye(
                            module.num_stream, device=beta.device, dtype=beta.dtype,
                        ).flatten())
                    if isinstance(module.branch_beta, DTensor):
                        layout = module.branch_beta.layout
                        beta = distribute_tensor(beta, layout.mesh, layout.alias_placements, src_data_rank=None)
                    module.branch_beta.copy_(beta)
                if (getattr(module, "norm_gamma", None) is not None
                        and not getattr(module.norm_gamma, "_is_hf_initialized", False)):
                    module.norm_gamma.fill_(self.config.mhc_init_gamma)
        elif isinstance(module, OpenPanguV2Scale):
            if not getattr(module.weight, "_is_hf_initialized", False):
                with torch.no_grad():
                    module.weight.fill_(module.init_scale)
        elif isinstance(module, OpenPanguV2MoE):
            torch.nn.init.normal_(module.router.gate.weight, std=self.config.moe_init_method_std)
            module.expert_bias.zero_()
            module.tokens_per_expert.zero_()
        elif isinstance(module, GroupedExpertsModule):
            torch.nn.init.normal_(module.gate_up_proj, std=self.config.moe_init_method_std)
            torch.nn.init.normal_(module.down_proj, std=self.config.moe_init_method_std / math.sqrt(2.0 * num_layers))
        elif isinstance(module, SharedExpertModule):
            torch.nn.init.normal_(module.linear_fc1.weight, std=self.config.moe_init_method_std)
            torch.nn.init.normal_(
                module.linear_fc2.weight, std=self.config.moe_init_method_std / math.sqrt(2.0 * num_layers),
            )
        else:
            super()._init_weights(module)

    config_class = OpenPanguV2VLTextConfig


class OpenPanguV2Model(OpenPanguV2PreTrainedModel):
    def __init__(self, config: OpenPanguV2VLTextConfig) -> None:
        """Initialize the module using the configuration described by its class."""
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        config._attn_implementation = "eager"
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.embed_tokens._pangu_embedding_init = True
        self.rotary_emb = MultimodalRotaryEmbedding(kv_channels=config.qk_rope_head_dim,
                                                    rotary_interleaved=config.rope_interleaved,
                                                    qk_rope_head_dim=config.qk_rope_head_dim,
                                                    rotary_base=config.rope_theta,
                                                    mrope_section=(config.rope_scaling or {}).get(
                                                        "mrope_section", None),
                                                    mrope_ids_interleaved=True,
                                                    )
        self._init_weights(self.embed_tokens)
        del self.embed_tokens._pangu_embedding_init
        self.num_mtp_layers = config.num_nextn_predict_layers
        config._standalone_init_weights = self._init_weights
        try:
            self.layers = nn.ModuleList(self.build_layers())
        finally:
            del config._standalone_init_weights
        self.final_layernorm = RMSNorm(hidden_size=config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.use_mhc = config.use_mhc
        if self.use_mhc:
            # align with config name "mhc_num_stream"
            self.mhc_num_stream = config.mhc_num_stream

        # Initialize weights and apply final processing
        self.post_init()

    def _build_mtp_norm(self, hidden_size: int) -> nn.Module:
        """Construct each independent MTP norm through the shared family."""
        return RMSNorm(hidden_size=hidden_size, eps=self.config.rms_norm_eps)

    def build_layers(self) -> list[nn.Module]:
        """Compose the shared MTPLayer around model-owned decoder blocks."""
        layers = [
            OpenPanguV2TextDecoderLayer(self.config, layer_idx)
            for layer_idx in range(self.config.num_hidden_layers)
        ]
        for depth in range(self.num_mtp_layers):
            decoder = OpenPanguV2TextDecoderLayer(self.config, self.config.num_hidden_layers + depth)
            decoder.block_post_layernorm = nn.Identity()
            layer = MTPLayer(
                self.config.hidden_size, decoder, rms_norm_eps=self.config.rms_norm_eps,
                norm_factory=self._build_mtp_norm,
            )
            layer.eh_proj._pangu_init_role = "input"
            layers.append(layer)
        return layers

    @check_model_inputs
    def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            mome_mask: torch.Tensor | None = None,
            swa_mask: torch.Tensor | None = None,
            actual_seq_len: Any = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values: Cache | None = None,
            inputs_embeds: torch.FloatTensor | None = None,
            mtp_prepacked: bool = False,
            use_cache: bool | None = None,
            cache_position: torch.LongTensor | None = None,
            **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        """Execute the single-device forward contract."""
        del swa_mask, kwargs
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

            if self.use_mhc:
                inputs_embeds = torch.cat([inputs_embeds] * self.mhc_num_stream, dim=-1)

        if use_cache or past_key_values is not None:
            raise NotImplementedError("OpenPangu MLA/DSA KV cache is not implemented; use use_cache=False")

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = position_ids[0]

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(position_ids)

        mtp_active = self.num_mtp_layers > 0
        mtp_inputs = []
        if mtp_prepacked and not mtp_active:
            raise ValueError("Prepacked MTP embeddings require num_nextn_predict_layers > 0")
        if mtp_active:
            if self.config.mtp_apply_separate_embedding:
                raise NotImplementedError(
                    "Explicit MTP inputs for mtp_apply_separate_embedding=True are not supported yet."
                )
            if mtp_prepacked:
                main_width = self.config.hidden_size * (
                    self.mhc_num_stream if self.use_mhc else 1
                )
                expected_width = main_width + self.num_mtp_layers * self.config.hidden_size
                if hidden_states.size(-1) != expected_width:
                    raise ValueError(
                        "Prepacked MTP embedding width does not match the model: "
                        f"actual={hidden_states.size(-1)}, expected={expected_width}"
                    )
                mtp_inputs = [
                    hidden_states[..., main_width + i * self.config.hidden_size:
                                  main_width + (i + 1) * self.config.hidden_size]
                    for i in range(self.num_mtp_layers)
                ]
                hidden_states = hidden_states[..., :main_width]
            else:
                seq_length = hidden_states.size(1)
                single_stream = hidden_states[..., :self.config.hidden_size]
                padded = torch.nn.functional.pad(
                    single_stream, (0, 0, 0, self.num_mtp_layers), value=0
                )
                mtp_inputs = [
                    padded[:, offset:offset + seq_length]
                    for offset in range(1, self.num_mtp_layers + 1)
                ]

        mtp_start_idx = self.config.num_hidden_layers
        mtp_hidden_states = []
        previous_hidden_state = None
        for layer_idx, layer in enumerate(self.layers):
            if layer_idx < mtp_start_idx:
                hidden_states = layer(
                    hidden_states.clone() if mtp_active else hidden_states,
                    attention_mask=attention_mask,
                    position_embeddings=position_embeddings,
                    actual_seq_len=actual_seq_len,
                    mome_mask=mome_mask,
                )
                continue

            if previous_hidden_state is None:
                previous_hidden_state = hidden_states
                mtp_hidden_states.append(self.final_layernorm(hidden_states))
            mtp_layer_idx = layer_idx - mtp_start_idx
            previous_hidden_state = layer(
                inputs_embeds=mtp_inputs[mtp_layer_idx],
                hidden_states=previous_hidden_state,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                actual_seq_len=actual_seq_len,
                mome_mask=mome_mask,
            )
            mtp_hidden_states.append(previous_hidden_state)

        if mtp_active:
            hidden_states = torch.concat(mtp_hidden_states, dim=-1)
        else:
            hidden_states = self.final_layernorm(hidden_states)
        return MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


class OpenPanguV2ForCausalLM(OpenPanguV2PreTrainedModel, GenerationMixin):
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    @classmethod
    def from_config(cls, config: OpenPanguV2VLTextConfig, **kwargs: Any) -> "OpenPanguV2ForCausalLM":
        """Construct the custom architecture through HyperAutoModel's public factory.

        Args:
            config: Complete text-model configuration.
            **kwargs: Construction options owned by the surrounding build pipeline.

        Returns:
            The configured causal language model with randomly initialized parameters.
        """
        del kwargs
        return cls(config)

    def __init__(self, config: Any) -> None:
        """Initialize the module using the configuration described by its class."""
        super().__init__(config)
        self.model = OpenPanguV2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values: Cache | None = None,
            inputs_embeds: torch.FloatTensor | None = None,
            labels: torch.LongTensor | None = None,
            use_cache: bool | None = None,
            cache_position: torch.LongTensor | None = None,
            logits_to_keep: int | torch.Tensor = 0,
            **kwargs: Unpack[TransformersKwargs],
    ) -> MoeCausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, OpenPanguV2ForCausalLM

        >>> model = OpenPanguV2ForCausalLM.from_pretrained("meta-open_pangu_v2/OpenPanguV2-2-7b-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("meta-open_pangu_v2/OpenPanguV2-2-7b-hf")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        outputs: MoeModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        streams = self.config.num_nextn_predict_layers + 1
        if streams > 1:
            hidden_states = torch.cat(hidden_states.chunk(streams, dim=-1), dim=0)
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            if streams > 1:
                loss = compute_mtp_loss(logits, labels, streams, self.config.vocab_size,
                                        self.loss_function, self.config.mtp_loss_weight, **kwargs)
            else:
                loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        if streams > 1:
            logits = logits[:logits.shape[0] // streams]

        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )
