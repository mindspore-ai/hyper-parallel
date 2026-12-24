# Copyright 2026 Huawei Technologies Co., Ltd
# Copyright 2025 The Qwen team, Alibaba Group and The HuggingFace Inc. team. All rights reserved.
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
"""Qwen3.5-MoE text decoder constructed from configuration with HyperParallel module families.

Upstream: https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/
qwen3_5_moe/modeling_qwen3_5_moe.py
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass
from math import log
from typing import Any

import torch
from torch import nn

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
try:
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
except ImportError:  # Transformers releases without the recurrent mask helper.
    from transformers.masking_utils import create_causal_mask

    def create_recurrent_attention_mask(  # type: ignore[misc]
        config: Any, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None,
        past_key_values: Any = None, **kwargs: Any,
    ) -> torch.Tensor | None:
        """Return the 2D padding mask for linear-attention layers on older releases.

        Args:
            config: Model configuration (unused).
            inputs_embeds: Local embeddings defining the current sequence length.
            attention_mask: 2D padding mask for the batch.
            past_key_values: Cache state (unused).
            **kwargs: Ignored for compatibility.

        Returns:
            The trimmed 2D mask, or None when masking would be a no-op.
        """
        del config, past_key_values, kwargs
        if attention_mask is None or attention_mask.ndim != 2:
            return None
        if inputs_embeds.shape[1] == 1:
            return None
        if not torch.compiler.is_compiling() and bool(torch.all(attention_mask == 1)):
            return None
        return attention_mask[:, -inputs_embeds.shape[1]:].contiguous()
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeCausalLMOutputWithPast
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeModelOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

from hyper_parallel.components.checkpoint.conversion_ops import InterleaveGateQKV, InterleaveQKV
from hyper_parallel.components.checkpoint.weight_conversion import WeightConverter
from hyper_parallel.components.losses.aux_loss import token_choice_load_balancing_loss
from hyper_parallel.components.modules import (
    GatedDeltaNet,
    Gate,
    GroupedExperts,
    OffsetRMSNorm,
    RotaryEmbedding,
)
from hyper_parallel.components.modules.attention.gated_grouped_query_attention import (
    GatedGroupedQueryAttention,
)
from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNormModule
from hyper_parallel.components.modules.attention.gated_delta_net.gated_delta_net import (
    GatedDeltaNetModule,
    GatedDeltaNetRMSNorm,
)
from hyper_parallel.components.modules.attention.gated_grouped_query_attention.gated_grouped_query_attention import (
    GatedGroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.moe.router import GateModule
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig,
    GroupedExpertsModule,
)
from hyper_parallel.models import HyperAutoModelForCausalLM


@dataclass(frozen=True)
class _RotaryConfig:
    """Qwen3.5-MoE position encoding settings for the RoPE family."""

    dim: int
    base: float
    factor: float
    rope_type: str
    max_position_embeddings: int
    attention_factor: float
    rope_parameters: dict[str, Any]
    mrope_section: tuple[int, ...] = ()
    mrope_interleaved: bool = False


def _rotary_config(config: Qwen3_5MoeTextConfig) -> _RotaryConfig:
    """Translate the static RoPE variant supported by the Qwen3.5-MoE training path."""
    parameters = config.rope_parameters
    rope_type = parameters["rope_type"]
    if rope_type not in ("default", "linear", "yarn"):
        raise ValueError(f"HP Qwen3.5-MoE supports default, linear and YaRN RoPE, got {rope_type!r}")

    factor = parameters["factor"] if rope_type != "default" else 1.0
    attention_factor = 1.0
    # Qwen3.5 applies its partial rotary factor in every rope mode, including
    # the default one: only the leading ``dim`` channels of each head rotate.
    dim = int(config.head_dim * parameters.get("partial_rotary_factor", 1.0))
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


@dataclass
class _RouterConfig:
    """Qwen3.5-MoE routing facts for the Gate family, matching the native TopK router."""

    hidden_size: int
    num_experts: int
    top_k: int
    scoring_func: str = "softmax"
    routed_scaling_factor: float = 1.0
    normalize_topk: bool = True
    initializer_range: float = 0.02


class _SharedExpertMLP(nn.Module):
    """SwiGLU feed-forward with the source ``gate_proj``/``up_proj``/``down_proj`` names."""

    def __init__(self, config: Qwen3_5MoeTextConfig, intermediate_size: int) -> None:
        """Create the shared-expert projections from the text configuration."""
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the gated activation of the shared expert."""
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


# Forward fields that carry packed document boundaries for the GDN layers.
_PACKED_BOUNDARY_FIELDS = (
    "cu_seq_lens", "cu_seqlens", "cu_seq_lens_q", "cu_seq_lens_k", "packed_sequence_info",
)


class Qwen3_5MoeSparseMoeBlock(nn.Module):  # pylint: disable=invalid-name
    """Route tokens with the Gate family and add the sigmoid-gated shared expert."""

    def __init__(
        self, config: Qwen3_5MoeTextConfig, *, context: Mapping[str, Any] | None = None,
    ) -> None:
        """Construct router, routed experts and the shared expert branch.

        Args:
            config: Qwen3.5-MoE text configuration.
            context: HyperParallel model-build context with logical parallel degrees.
        """
        super().__init__()
        self._collect_router_logits = False
        self.last_router_logits = None
        self.gate = Gate(
            config=_RouterConfig(
                hidden_size=config.hidden_size,
                num_experts=config.num_experts,
                top_k=config.num_experts_per_tok,
                initializer_range=config.initializer_range,
            ),
            context=context,
        )
        self.experts = GroupedExperts(
            config=GroupedExpertsConfig(
                num_experts=config.num_experts,
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size,
                num_layers=config.num_hidden_layers,
                top_k=config.num_experts_per_tok,
            ),
            context=context,
        )
        self.shared_expert = _SharedExpertMLP(config, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the combined expert output and the router logits.

        Args:
            hidden_states: Layer activations ``[batch, sequence, hidden_size]``.

        Returns:
            The combined routed-plus-shared output and the router logits.
        """
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        tokens = hidden_states.reshape(-1, hidden_dim)
        shared_expert_output = self.shared_expert(tokens)
        router_logits, routing_weights, selected_experts = self.gate(tokens)
        # Drop the previous graph when this forward does not collect logits.
        self.last_router_logits = router_logits if self._collect_router_logits else None
        expert_output = self.experts(tokens, selected_experts, routing_weights)
        shared_expert_output = torch.sigmoid(self.shared_expert_gate(tokens)) * shared_expert_output
        expert_output = (expert_output + shared_expert_output).reshape(
            batch_size, sequence_length, hidden_dim)
        return expert_output, router_logits


def _gdn_ulysses_degree(config: Qwen3_5MoeTextConfig) -> int | None:
    """Return the GDN Ulysses degree, or ``None`` for pure Ulysses.

    Unset keeps degree 1 (state context parallelism, valid for every CP size);
    ``gdn_ulysses_degree: null`` under ``model.config_overrides`` selects pure Ulysses.

    Args:
        config: Qwen3.5-MoE text configuration.

    Returns:
        The Ulysses degree, or ``None`` for pure Ulysses.
    """
    return getattr(config, "gdn_ulysses_degree", 1)


def _gdn_state_backend(config: Qwen3_5MoeTextConfig) -> str | None:
    """Return the GDN CP state backend, defaulting to Ascend C."""
    return getattr(config, "gdn_state_backend", "ascendc")


def _full_attention_config(
    config: Qwen3_5MoeTextConfig, layer_idx: int, context: Mapping[str, Any] | None,
) -> Qwen3_5MoeTextConfig:
    """Copy the text config for one full-attention layer, defaulting CP to pure Ulysses.

    The GQA family requires the ``ulysses_cp_size * kv_cp_size * ring_cp_size`` product to
    equal ``cp_size``, so an unset config cannot build under CP. A factor supplied through
    ``model.config_overrides`` is left for the family to validate.

    Args:
        config: Qwen3.5-MoE text configuration.
        layer_idx: Index of the full-attention layer.
        context: HyperParallel model-build context with logical parallel degrees.

    Returns:
        The per-layer attention configuration.
    """
    attention_config = copy(config)
    attention_config.layer_idx = layer_idx
    attention_config.qk_norm = True
    # Use the builder's parameter dtype, independently of the checkpoint dtype.
    attention_config.dtype = None
    cp_size = int(context.get("cp_size", 1)) if context is not None else 1
    factors = ("ulysses_cp_size", "kv_cp_size", "ring_cp_size")
    if cp_size > 1 and all(getattr(attention_config, name, None) is None for name in factors):
        attention_config.ulysses_cp_size = cp_size
    return attention_config


def _rows_are_independent(boundaries: torch.Tensor, batch_size: int) -> bool:
    """Return whether no row of the batch packs more than one document offset.

    ``boundaries`` are global leading-zero offsets over the whole batch, with equal
    stride per row. The loader places one interior offset before right padding, so a
    single interior offset per row is accepted; two or more mean several documents are
    packed into one row, which needs the single-row packed path. A real second document
    cannot be told apart from padding here, so corpora used with ``micro_batch_size > 1``
    must keep each row above half of the sequence budget.

    Args:
        boundaries: Cumulative document offsets over the batch.
        batch_size: Number of rows in the batch.

    Returns:
        True when no row packs more than one interior document offset.
    """
    values = boundaries.detach().flatten().to("cpu", torch.int64).tolist()
    if values[0] != 0 or values[-1] <= 0 or values[-1] % batch_size:
        return False
    stride = values[-1] // batch_size
    if values != sorted(values) or any(value < 0 for value in values):
        return False
    interiors = [value // stride for value in values[1:-1] if value % stride]
    return len(interiors) == len(set(interiors))


class Qwen3_5MoeDecoderLayer(GradientCheckpointingLayer):  # pylint: disable=invalid-name
    """Run the Qwen3.5-MoE token mixer and MoE feed-forward with pre-normalization."""

    def __init__(
        self, config: Qwen3_5MoeTextConfig, layer_idx: int, *,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        """Construct the decoder layer against the requested topology.

        Args:
            config: Qwen3.5-MoE text configuration.
            layer_idx: Layer index selecting the token mixer type.
            context: HyperParallel model-build context with logical parallel degrees.
        """
        super().__init__()
        self.hidden_size = config.hidden_size
        self.block_type = config.layer_types[layer_idx]

        if self.block_type == "linear_attention":
            attention_config = copy(config)
            attention_config.layer_idx = layer_idx
            self.linear_attn = GatedDeltaNet(
                config=attention_config, context=context, chunk_size=64,
                ulysses_degree=_gdn_ulysses_degree(config),
                state_backend=_gdn_state_backend(config))
        elif self.block_type == "full_attention":
            self.self_attn = GatedGroupedQueryAttention(
                config=_full_attention_config(config, layer_idx, context), context=context)
            # Qwen3.5 stores one-centered norm offsets (1 + weight); the GQA
            # family constructs direct-scale norms. Keep the source semantics
            # and the checkpoint's ``weight`` parameter names.
            for name in ("q_norm", "k_norm"):
                setattr(self.self_attn, name, OffsetRMSNorm(
                    hidden_size=config.head_dim, eps=config.rms_norm_eps, context=context))
        else:
            raise ValueError(f"Unsupported Qwen3.5-MoE layer type: {self.block_type!r}")

        self.mlp = Qwen3_5MoeSparseMoeBlock(config, context=context)
        norm_options = {
            "hidden_size": config.hidden_size, "eps": config.rms_norm_eps, "context": context,
        }
        self.input_layernorm = OffsetRMSNorm(**norm_options)
        self.post_attention_layernorm = OffsetRMSNorm(**norm_options)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        **kwargs: Any,
    ) -> torch.FloatTensor:
        """Execute one decoder layer.

        Args:
            hidden_states: Layer input activations ``[batch, sequence, hidden_size]``.
            position_embeddings: Rotary cos/sin pair from the model-level RoPE.
            attention_mask: Mask prepared for this layer type.
            position_ids: Global token positions required by context parallelism.
            past_key_values: Optional generation cache.
            **kwargs: Remaining Transformers arguments.

        Returns:
            The layer output activations.
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        if self.block_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states=hidden_states,
                cache_params=past_key_values,
                attention_mask=attention_mask,
                **kwargs,
            )
        else:
            # Document boundaries stay with the linear-attention layers. Full
            # attention keeps its BNSD path with the four-dimensional document
            # mask, so it never switches to the TND varlen kernel.
            attention_kwargs = {
                key: value for key, value in kwargs.items()
                if key not in _PACKED_BOUNDARY_FIELDS
            }
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                position_embeddings=position_embeddings,
                **attention_kwargs,
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states, _ = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


# Family modules whose post-materialization reset would overwrite _init_weights.
_HP_OWNED_INITIALIZATION = (
    GatedDeltaNetModule,
    GatedGroupedQueryAttentionModule,
    GroupedExpertsModule,
    GateModule,
    OffsetRMSNormModule,
)


class Qwen3_5MoePreTrainedModel(PreTrainedModel):  # pylint: disable=invalid-name
    """Base class holding Qwen3.5-MoE checkpoint metadata for the HP construction."""

    # Declared explicitly: with postponed annotations the base class would derive
    # config_class from the unevaluated string annotation.
    config_class = Qwen3_5MoeTextConfig
    config: Qwen3_5MoeTextConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3_5MoeDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _keys_to_ignore_on_load_unexpected = [r"^mtp.*", r"^model.visual.*"]

    _can_compile_fullgraph = True

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Mirror the released Qwen3.5-MoE initialization for the HP module families.

        Args:
            module: One module visited by ``PreTrainedModel.initialize_weights``.
        """
        # Linear/Embedding/Conv* follow config.initializer_range in the base class.
        super()._init_weights(module)
        if isinstance(module, GatedDeltaNetRMSNorm):
            # The GDN output norm is a direct scale, so one is its identity.
            nn.init.ones_(module.weight)
        elif isinstance(module, GatedDeltaNetModule):
            nn.init.ones_(module.dt_bias)
            # Lower bound kept away from 0 so log(A) never becomes -inf.
            module.A_log.copy_(torch.empty_like(module.A_log).uniform_(0.01, 16).log_())
        elif isinstance(module, OffsetRMSNormModule):
            # A zero offset keeps the one-centered RMSNorm identity.
            nn.init.zeros_(module.weight)
        elif isinstance(module, GroupedExpertsModule):
            # The released checkpoint initializes both projections with the same
            # std; the family default applies Megatron depth scaling instead.
            nn.init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            nn.init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, Qwen3_5MoeSparseMoeBlock):
            module.gate.reset_parameters()

    def initialize_weights(self) -> None:
        """Keep this model's initialization authoritative over family resets.

        The builder re-runs ``reset_parameters()`` on every family module flagged
        ``_hp_reset_after_materialization`` right after this call, which would
        replace the released initialization with PyTorch defaults. Modules whose
        initialization is owned by ``_init_weights`` therefore opt out of that
        second pass; every other family module keeps its own contract.
        """
        super().initialize_weights()
        for module in self.modules():
            if isinstance(module, _HP_OWNED_INITIALIZATION):
                module._hp_reset_after_materialization = False  # pylint: disable=protected-access


class Qwen3_5MoeTextModel(Qwen3_5MoePreTrainedModel):  # pylint: disable=invalid-name
    """Qwen3.5-MoE backbone built from HP module families with source parameter names."""

    def __init__(
        self, config: Qwen3_5MoeTextConfig, *, context: Mapping[str, Any] | None = None,
    ) -> None:
        """Construct the backbone with HP decoder layers and rotary embedding.

        Args:
            config: Qwen3.5-MoE text configuration.
            context: HyperParallel model-build context with logical parallel degrees.
        """
        super().__init__(config)
        self.context_parallel = context is not None and context.get("cp_size", 1) > 1
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            Qwen3_5MoeDecoderLayer(config, layer_idx, context=context)
            for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = OffsetRMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, context=context)
        # Follow the parameters' construction device, including offline Codegen's meta device.
        with torch.device(self.embed_tokens.weight.device):
            self.rotary_emb = RotaryEmbedding(config=_rotary_config(config), context=context)
        self.gradient_checkpointing = False
        self.post_init()

    def _prepare_inputs(
        self,
        input_ids: torch.LongTensor | None,
        inputs_embeds: torch.FloatTensor | None,
        position_ids: torch.LongTensor | None,
    ) -> tuple[torch.FloatTensor, torch.LongTensor | None]:
        """Validate and embed inputs while enforcing global positions under context parallelism."""
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if self.context_parallel and position_ids is None:
            raise ValueError(
                "Qwen3.5-MoE context parallelism requires global position_ids for each local token.")
        return inputs_embeds, position_ids

    def _prepare_cache(
        self, use_cache: bool | None, past_key_values: Cache | None,
    ) -> Cache | None:
        """Reject KV caching for linear-attention layers and lazily create an empty cache."""
        if use_cache and any(
            block_type == "linear_attention"
            for block_type in self.config.layer_types[: self.config.num_hidden_layers]
        ):
            raise ValueError(
                "Qwen3.5-MoE linear-attention layers do not support KV cache; pass use_cache=False")
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        return past_key_values

    @staticmethod
    def _default_position_ids(
        past_key_values: Cache | None, inputs_embeds: torch.Tensor,
    ) -> torch.LongTensor:
        """Derive global position IDs from the cache length when none were provided."""
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        position_ids = position_ids + past_seen_tokens
        return position_ids.unsqueeze(0)

    def _normalize_packed_boundaries(
        self, inputs_embeds: torch.Tensor, kwargs: dict[str, Any],
    ) -> tuple[dict[str, Any], bool, bool]:
        """Normalize packed boundaries and report whether documents are batched as rows."""
        has_boundaries = any(kwargs.get(name) is not None for name in _PACKED_BOUNDARY_FIELDS)
        batched_documents = False
        if has_boundaries and inputs_embeds.shape[0] != 1:
            boundaries = kwargs.get("cu_seq_lens")
            if boundaries is None or not _rows_are_independent(boundaries, inputs_embeds.shape[0]):
                raise ValueError(
                    "Packed linear attention requires batch dimension one: train with "
                    "micro_batch_size=1 or flatten the packed batch first."
                )
            # No row packs several documents: rows are independent in the batch dimension.
            kwargs = {name: value for name, value in kwargs.items() if name not in _PACKED_BOUNDARY_FIELDS}
            has_boundaries = False
            batched_documents = True
        return kwargs, has_boundaries, batched_documents

    def _validate_packed_attention_mask(self, attention_mask: Any, has_boundaries: bool) -> None:
        """Require a document-isolating mask for packed full-attention layers."""
        if not has_boundaries:
            return
        if not any(
            block_type == "full_attention"
            for block_type in self.config.layer_types[: self.config.num_hidden_layers]
        ):
            return
        isolates_documents = isinstance(attention_mask, dict) or (
            isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 4
        )
        if not isolates_documents:
            raise ValueError(
                "Packed documents need a document-isolating mask for the full-attention "
                "layers: pass a four-dimensional mask (or a mask mapping), otherwise "
                "later documents can attend to earlier ones."
            )

    def _build_attention_mask_mapping(
        self, attention_mask: Any, has_boundaries: bool, batched_documents: bool,
        inputs_embeds: torch.Tensor, past_key_values: Cache | None, position_ids: torch.Tensor,
    ) -> Any:
        """Validate the mask mode and build per-layer masks when no mapping was passed."""
        if isinstance(attention_mask, dict):
            return attention_mask
        if attention_mask is not None and attention_mask.ndim != 2 and not (
                has_boundaries or batched_documents):
            # A document-isolating mask hides packed boundaries from the
            # linear-attention layers, which would silently mix documents.
            raise ValueError(
                "Qwen3.5-MoE linear-attention layers need packed document boundaries: pass "
                "cu_seq_lens (or packed_sequence_info), or train with one document per row "
                "and create_attention_mask_in_dataloader=false."
            )
        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
        return {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }

    def _run_decoder_layers(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor, attention_mask: Any,
        past_key_values: Cache | None, output_router_logits: bool, kwargs: dict[str, Any],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        """Run the configured decoder layers and collect router logits when requested."""
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        router_logits = () if output_router_logits else None
        for decoder_layer in self.layers:
            decoder_layer.mlp._collect_router_logits = bool(output_router_logits)  # pylint: disable=protected-access
        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask[self.config.layer_types[i]],
                position_ids=position_ids,
                past_key_values=past_key_values,
                **kwargs,
            )
            if output_router_logits:
                router_logits = (*router_logits, decoder_layer.mlp.last_router_logits)
        return hidden_states, router_logits

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        output_router_logits: bool = False,
        **kwargs: Any,
    ) -> Qwen3_5MoeModelOutputWithPast:
        """Run the decoder stack and collect router logits for the MoE objective.

        Args:
            input_ids: Token IDs ``[batch, sequence]``.
            attention_mask: Optional padding mask.
            position_ids: Global token positions required by context parallelism.
            past_key_values: Optional generation cache.
            inputs_embeds: Pre-computed input embeddings.
            use_cache: Whether to expose the generation cache.
            output_router_logits: Collect per-layer router logits on the output.
            **kwargs: Remaining Transformers arguments.

        Returns:
            Backbone outputs with the final hidden state and optional router logits.
        """
        inputs_embeds, position_ids = self._prepare_inputs(
            input_ids, inputs_embeds, position_ids)
        past_key_values = self._prepare_cache(use_cache, past_key_values)
        if position_ids is None:
            position_ids = self._default_position_ids(past_key_values, inputs_embeds)
        kwargs, has_boundaries, batched_documents = self._normalize_packed_boundaries(
            inputs_embeds, kwargs)
        self._validate_packed_attention_mask(attention_mask, has_boundaries)
        causal_mask_mapping = self._build_attention_mask_mapping(
            attention_mask, has_boundaries, batched_documents,
            inputs_embeds, past_key_values, position_ids)
        hidden_states, router_logits = self._run_decoder_layers(
            inputs_embeds, position_ids, causal_mask_mapping, past_key_values,
            bool(output_router_logits), kwargs)

        hidden_states = self.norm(hidden_states)
        return Qwen3_5MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            router_logits=router_logits,
        )


def load_balancing_aux_loss(
    router_logits: tuple[torch.Tensor, ...], num_experts: int, top_k: int,
    attention_mask: torch.Tensor | None, token_valid_mask: torch.Tensor | None = None,
    forward_kwargs: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """Apply the same per-token router mask to native and chunked text losses."""
    mask = _aux_loss_mask(attention_mask, token_valid_mask)
    if mask is None and forward_kwargs and any(forward_kwargs.get(key) is not None for key in _PACKED_BOUNDARY_FIELDS):
        raise ValueError("Packed router auxiliary loss requires token_valid_mask or a 2D attention_mask.")
    return token_choice_load_balancing_loss(router_logits, num_experts, top_k, mask)


def _aux_loss_mask(
    attention_mask: torch.Tensor | None, token_valid_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    """Intersect per-token masks, ignoring 4D document masks and CE label masking."""
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
        attention_mask = None
    if not isinstance(token_valid_mask, torch.Tensor) or token_valid_mask.ndim != 2:
        return attention_mask
    if attention_mask is None:
        return token_valid_mask
    return attention_mask.float() * token_valid_mask.to(device=attention_mask.device, dtype=torch.float32)


def _family_weight_conversions(config: Qwen3_5MoeTextConfig) -> list[WeightConverter]:
    """Declare the source-checkpoint conversions for every fused family module.

    The released Qwen3.5-MoE checkpoint keeps the source layout while the HP
    modules own fused or packed rows: routed experts are saved as individual
    ``experts.{i}`` projections, GDN interleaves Q/K/V per key head, and the
    full-attention layer fuses the gated Q/K/V rows into one projection. The
    custom model class is skipped by the Transformers conversion registry, so
    the model itself declares every transform the shared loader must apply.

    Args:
        config: Qwen3.5-MoE text configuration.

    Returns:
        Reversible conversions, scoped to each layer's named parameters.
    """
    from transformers.conversion_mapping import (  # pylint: disable=C0415
        Concatenate,
        MergeModulelist,
    )

    conversions: list[WeightConverter] = []
    num_kv_groups = config.num_attention_heads // config.num_key_value_heads
    value_groups = config.linear_num_value_heads // config.linear_num_key_heads
    for layer_idx, block_type in enumerate(config.layer_types):
        experts = f"model.layers.{layer_idx}.mlp.experts"
        conversions.append(WeightConverter(
            source_patterns=[f"{experts}.*.gate_proj.weight", f"{experts}.*.up_proj.weight"],
            target_patterns=f"{experts}.gate_up_proj",
            operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
        ))
        conversions.append(WeightConverter(
            source_patterns=f"{experts}.*.down_proj.weight",
            target_patterns=f"{experts}.down_proj",
            operations=[MergeModulelist(dim=0)],
        ))
        if block_type == "linear_attention":
            gdn = InterleaveQKV(
                config.linear_num_key_heads, 1, config.linear_key_head_dim,
                value_groups * config.linear_value_head_dim, source_is_fused=True,
            )
            conversions.append(WeightConverter(
                source_patterns=f"model.layers.{layer_idx}.linear_attn.in_proj_qkv.weight",
                target_patterns=f"model.layers.{layer_idx}.linear_attn.in_proj_qkv.weight",
                operations=[gdn],
            ))
            conversions.append(WeightConverter(
                source_patterns=f"model.layers.{layer_idx}.linear_attn.conv1d.weight",
                target_patterns=f"model.layers.{layer_idx}.linear_attn.conv1d.weight",
                operations=[gdn],
            ))
        elif block_type == "full_attention":
            attention = f"model.layers.{layer_idx}.self_attn"
            conversions.append(WeightConverter(
                source_patterns=[
                    f"{attention}.q_proj.weight",
                    f"{attention}.k_proj.weight",
                    f"{attention}.v_proj.weight",
                ],
                target_patterns=f"{attention}.linear_qkv.weight",
                operations=[InterleaveGateQKV(
                    config.num_key_value_heads, num_kv_groups,
                    config.head_dim, config.head_dim,
                )],
            ))
            if config.attention_bias:
                conversions.append(WeightConverter(
                    source_patterns=[
                        f"{attention}.q_proj.bias",
                        f"{attention}.k_proj.bias",
                        f"{attention}.v_proj.bias",
                    ],
                    target_patterns=f"{attention}.linear_qkv.bias",
                    operations=[InterleaveGateQKV(
                        config.num_key_value_heads, num_kv_groups,
                        config.head_dim, config.head_dim,
                    )],
                ))
    return conversions


class Qwen3_5MoeForCausalLM(Qwen3_5MoePreTrainedModel, GenerationMixin):  # pylint: disable=invalid-name
    """Qwen3.5-MoE causal LM assembled from HyperParallel module families."""

    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(
        self, config: Qwen3_5MoeTextConfig, *, context: Mapping[str, Any] | None = None,
    ) -> None:
        """Construct the decoder and LM head with the shared topology.

        Args:
            config: Qwen3.5-MoE text configuration.
            context: HyperParallel model-build context with logical parallel degrees.
        """
        if getattr(config, "text_config", None) is not None:
            raise ValueError(
                "Qwen3.5-MoE text training needs a text checkpoint "
                "(model_type='qwen3_5_moe_text'). The supplied configuration is the "
                "multimodal wrapper: use the VLM recipe (recipe/qwen3_5_moe_vlm.yaml, "
                "run.sh --vlm) or export the text tower first."
            )

        super().__init__(config)
        self.model = Qwen3_5MoeTextModel(config, context=context)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        # Select module_build's per-instance conversions instead of HF architecture defaults.
        self.config_class = None
        # The family modules own fused/grouped projection rows; the released
        # checkpoint stores the source layout. The shared loader applies these
        # reversible conversions while reading pretrained weights.
        self._weight_conversions = _family_weight_conversions(config)
        # Marks the native decoder so its export reverses exactly these layouts.
        self._hp_qwen3_5_moe_native = True
        self.post_init()

    @classmethod
    def from_config(cls, config: Qwen3_5MoeTextConfig, **kwargs: Any) -> "Qwen3_5MoeForCausalLM":
        """Construct the text decoder from the HF configuration.

        Args:
            config: Qwen3.5-MoE text configuration.
            **kwargs: Unused HF construction options; the pipeline context flows
                through ``construct_family_model`` instead.

        Returns:
            The HP-native Qwen3.5-MoE causal LM.
        """
        del kwargs
        return cls(config)

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_router_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        token_valid_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> MoeCausalLMOutputWithPast:
        """Run the backbone, project logits and compute the MoE training loss.

        Args:
            input_ids: Token IDs ``[batch, sequence]``.
            attention_mask: Optional padding mask.
            position_ids: Global token positions required by context parallelism.
            past_key_values: Optional generation cache.
            inputs_embeds: Pre-computed input embeddings.
            labels: Optional next-token labels for the causal LM loss.
            use_cache: Whether to expose the generation cache.
            output_router_logits: Collect router logits and the auxiliary loss.
            logits_to_keep: Slice logits to the trailing positions.
            token_valid_mask: Optional real-token mask; padding is excluded from
                the router auxiliary loss even when CE labels cannot mark it.
            **kwargs: Remaining Transformers arguments.

        Returns:
            The MoE causal LM outputs including the optional auxiliary loss.
        """
        output_router_logits = (
            output_router_logits if output_router_logits is not None
            else self.config.output_router_logits)

        outputs: Qwen3_5MoeModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = (
            slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep)
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, self.vocab_size, **kwargs)

        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_aux_loss(
                outputs.router_logits, self.num_experts, self.num_experts_per_tok,
                attention_mask, token_valid_mask, kwargs)
            if labels is not None:
                loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)

        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )


__all__ = [
    "Qwen3_5MoeForCausalLM",
    "Qwen3_5MoePreTrainedModel",
    "Qwen3_5MoeTextModel",
    "Qwen3_5MoeDecoderLayer",
    "Qwen3_5MoeSparseMoeBlock",
    "load_model",
]




def load_model(
    pretrained_model_name_or_path: str, *, force_hf: bool = False, **kwargs: Any,
) -> nn.Module:
    """Build the optimized or native Qwen3.5-MoE through the shared checkpoint loader.

    Args:
        pretrained_model_name_or_path: Hugging Face model ID or local checkpoint directory.
        force_hf: Select the original Transformers Qwen3.5-MoE implementation.
        **kwargs: Trainer-supplied topology, precision, and model build options.

    Returns:
        Qwen3.5-MoE with the requested implementation and training infrastructure.
    """
    return HyperAutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path, force_hf=force_hf,
        model_factory=None if force_hf else Qwen3_5MoeForCausalLM, **kwargs,
    )
