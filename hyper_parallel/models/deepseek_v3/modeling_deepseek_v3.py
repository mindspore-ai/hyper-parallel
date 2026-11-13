# Copyright 2026 Huawei Technologies Co., Ltd
# Copyright 2025 bzantium and the HuggingFace Inc. team. All rights reserved.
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

"""DeepSeek-V3 constructed from configuration with HyperParallel module families.

Upstream source
https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass
from math import log
from typing import Any

import torch
from torch import nn
from transformers.conversion_mapping import register_checkpoint_conversion_mapping
from transformers.core_model_loading import Concatenate, MergeModulelist
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from transformers.utils import can_return_tuple
from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Config,
    DeepseekV3PreTrainedModel as HFDeepseekV3PreTrainedModel,
    DeepseekV3TopkRouter,
)

from hyper_parallel.components.checkpoint import ConcatenateWithSections
from hyper_parallel.components.checkpoint.weight_conversion import ConversionOps, WeightConverter
from hyper_parallel.components.modules import (
    GroupedExperts,
    MLP,
    MultiLatentAttention,
    RMSNorm,
    RotaryEmbedding,
    SharedExpert,
)
from hyper_parallel.components.modules.moe.chunked_moe import chunked_moe, validate_chunk_config
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsConfig,
    GroupedExpertsModule,
)
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models.deepseek_v3.deepseek_v3_spec import MODEL_SPEC


@dataclass(frozen=True)
class _RotaryConfig:
    """Static settings consumed by the public rotary embedding family."""

    dim: int
    base: float
    factor: float
    rope_type: str
    max_position_embeddings: int
    attention_factor: float
    rope_parameters: dict[str, Any]
    mrope_section: tuple[int, ...] = ()
    mrope_interleaved: bool = False


def _rotary_config(config: DeepseekV3Config) -> _RotaryConfig:
    """Translate HF static RoPE settings to the public rotary module family.

    Args:
        config: Model configuration containing the authoritative RoPE dimensions and scaling.

    Returns:
        Static default, linear or YaRN settings with the HF attention multiplier.
    """
    parameters = dict(config.rope_parameters)
    rope_type = parameters["rope_type"]
    if rope_type not in ("default", "linear", "yarn"):
        raise ValueError(f"Native DeepSeek supports default, linear and YaRN RoPE, got {rope_type!r}")
    dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    factor = parameters.get("factor", 1.0) if rope_type != "default" else 1.0
    if rope_type != "default":
        dim = int(dim * parameters.get("partial_rotary_factor", 1.0))
    attention_factor = 1.0
    if rope_type == "yarn":
        if factor is None:
            factor = config.max_position_embeddings / parameters["original_max_position_embeddings"]
        attention_factor = parameters.get("attention_factor")
        if attention_factor is None:
            scale = 0.1 * log(max(factor, 1.0))
            mscale, mscale_all_dim = parameters.get("mscale"), parameters.get("mscale_all_dim")
            attention_factor = ((1 + scale * mscale) / (1 + scale * mscale_all_dim)
                                if mscale and mscale_all_dim else 1 + scale)
    return _RotaryConfig(
        dim=dim, base=parameters["rope_theta"], factor=factor, rope_type=rope_type,
        max_position_embeddings=config.max_position_embeddings, attention_factor=attention_factor,
        rope_parameters=parameters,
    )


class _LatentProjection(ConversionOps):
    """Resolve the Q and KV sizes per model because Transformers shares registered rules."""

    def __init__(self, *, split: bool = False) -> None:
        self.split = split

    def convert(
        self, input_dict: dict[str, torch.Tensor | list[torch.Tensor]], source_patterns: list[str],
        target_patterns: list[str], *, config: DeepseekV3Config, **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Fuse or split the latent projections using the active checkpoint's dimensions."""
        sections = (config.q_lora_rank, config.kv_lora_rank + config.qk_rope_head_dim)
        concat = ConcatenateWithSections(dim=0, sections=sections)
        operation = concat.reverse_op if self.split else concat
        return operation.convert(input_dict, source_patterns, target_patterns, **kwargs)

    @property
    def reverse_op(self) -> _LatentProjection:
        """Reverse the direction while deferring section sizes until conversion."""
        return _LatentProjection(split=not self.split)


def build_weight_conversions() -> list[WeightConverter]:
    """Map official individual experts and latent projections to the native tree.

    Returns:
        Reversible rules for stacked experts and the fused latent projection.
    """
    rules = [
        WeightConverter(
            source_patterns=["mlp.experts.*.gate_proj.weight", "mlp.experts.*.up_proj.weight"],
            target_patterns="mlp.experts.gate_up_proj",
            operations=[MergeModulelist(dim=0), Concatenate(dim=1)],
        ),
        WeightConverter(
            source_patterns="mlp.experts.*.down_proj.weight",
            target_patterns="mlp.experts.down_proj", operations=[MergeModulelist(dim=0)],
        ),
    ]
    for suffix in ("weight", "bias"):
        rules.append(WeightConverter(
            source_patterns=[f"self_attn.q_a_proj.{suffix}", f"self_attn.kv_a_proj_with_mqa.{suffix}"],
            target_patterns=f"self_attn.linear_qkv.{suffix}",
            operations=[_LatentProjection()],
        ))
    return rules


@dataclass(frozen=True)
class MLPConfig:
    """Bias-free SwiGLU settings for dense layers."""

    hidden_size: int
    intermediate_size: int
    hidden_act: str
    bias: bool = False
    activation_dtype: str = "input"


@dataclass(frozen=True)
class _SharedExpertConfig:
    """Keep the shared projection layout and initialization consistent with the model."""

    hidden_size: int
    intermediate_size: int
    hidden_act: str
    num_layers: int
    init_method_std: float
    bias: bool = False
    activation_dtype: str = "input"
    return_bias_tuple: bool = False


class DeepseekV3MoE(nn.Module):
    """Compose the HF grouped router and public routed/shared expert families."""

    def __init__(self, config: DeepseekV3Config, *, context: Mapping[str, Any] | None = None) -> None:
        """Keep the HF correction buffer and select local or EP experts from context."""
        super().__init__()
        self.config = config
        self.chunk_size = getattr(config, "moe_chunk_size", None)
        self.chunk_overlap = getattr(config, "moe_chunk_overlap", "none")
        self.chunk_overlap_grad = getattr(config, "moe_chunk_overlap_grad", False)
        self.chunk_return_overlap = getattr(config, "moe_chunk_return_overlap", "none")
        self.chunk_cache_bytes = getattr(config, "moe_chunk_cache_bytes", 0)
        validate_chunk_config(self.chunk_size, self.chunk_overlap, chunk_overlap_grad=self.chunk_overlap_grad,
                              chunk_return_overlap=self.chunk_return_overlap, chunk_cache_bytes=self.chunk_cache_bytes)
        self.gate = DeepseekV3TopkRouter(config)
        self.experts = GroupedExperts(config=GroupedExpertsConfig(
            num_experts=config.n_routed_experts, hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size, routing_weight_mode="output",
            init_method_std=config.initializer_range, num_layers=config.num_hidden_layers,
            top_k=config.num_experts_per_tok,
        ), context=context, overlap_shared_expert=self.chunk_overlap in ("forward", "both"))
        # TP-extended EP assigns different tokens to each rank, even without sequence parallelism.
        self.shared_experts = SharedExpert(
            config=_SharedExpertConfig(
                config.hidden_size, config.moe_intermediate_size * config.n_shared_experts, config.hidden_act,
                num_layers=config.num_hidden_layers, init_method_std=config.initializer_range,
            ),
            context=context,
            preserve_source_layout=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply grouped routing and add the shared expert in the original token order.

        Args:
            hidden_states: Token activations with the model width on the last axis.

        Returns:
            Combined expert outputs with the input shape.
        """
        shape = hidden_states.shape
        _, weights, indices = self.gate(hidden_states)
        if self.training and self.chunk_size is not None:
            return chunked_moe(self, hidden_states, indices, weights)
        routed = self.experts(hidden_states.reshape(-1, shape[-1]), indices, weights)
        return routed.reshape(shape) + self.shared_experts(hidden_states)


class DeepseekV3DecoderLayer(GradientCheckpointingLayer):
    """Pre-normalized attention and dense or sparse feed-forward residual block."""

    def __init__(self, config: DeepseekV3Config, layer_idx: int,
                 *, context: Mapping[str, Any] | None = None) -> None:
        """Build layer roles from the complete model configuration."""
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        attention_config = copy(config)
        # Use the builder's parameter dtype independently of checkpoint metadata.
        attention_config.dtype = None
        # HF fixes latent-projection normalization independently of decoder RMSNorm.
        attention_config.rms_norm_eps = 1e-6
        attention_config.layer_idx = layer_idx
        self.self_attn = MultiLatentAttention(
            config=attention_config, context=context,
            strategy=getattr(config, "mla_strategy", "expanded_ulysses"),
            overlap=getattr(config, "mla_overlap", False),
            ulysses_degree=getattr(config, "ulysses_cp_size", None),
            kv_exchange=getattr(config, "mla_kv_exchange", "all_gather"),
        )
        sparse = layer_idx >= config.first_k_dense_replace
        self.mlp = DeepseekV3MoE(config=config, context=context) if sparse else MLP(
            config=MLPConfig(config.hidden_size, config.intermediate_size, config.hidden_act), context=context,
        )
        self.input_layernorm = RMSNorm(hidden_size=config.hidden_size, eps=config.rms_norm_eps, context=context)
        self.post_attention_layernorm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, context=context,
        )

    def forward(
        self, hidden_states: torch.Tensor, *, position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None, position_ids: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Apply attention and the dense or routed feed-forward block.

        Args:
            hidden_states: Token activations entering the layer.
            position_embeddings: Cosine and sine tensors shared across layers.
            attention_mask: Optional mask passed to MLA.
            position_ids: Per-token positions for this sequence.
            **kwargs: Additional attention options, including packed sequence boundaries.

        Returns:
            Updated activations after both residual additions.
        """
        residual = hidden_states
        hidden_states, *_ = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings=position_embeddings,
            attention_mask=attention_mask, position_ids=position_ids, **kwargs,
        )
        hidden_states = residual + hidden_states
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class DeepseekV3PreTrainedModel(HFDeepseekV3PreTrainedModel):
    """Retain HF initialization while owning the public expert-family parameters."""

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        if isinstance(module, GroupedExpertsModule):
            nn.init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            nn.init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)


class DeepseekV3Model(DeepseekV3PreTrainedModel):
    """Construct and execute the native training decoder without an intermediate HF model."""

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        """Keep HF configuration compatible with the public routed expert family."""
        return True

    def __init__(self, config: DeepseekV3Config, *, context: Mapping[str, Any] | None = None) -> None:
        """Build embeddings, all configured decoder layers, final norm and shared RoPE."""
        super().__init__(config)
        if not isinstance(config.q_lora_rank, int) or config.q_lora_rank <= 0:
            raise ValueError("deepseek_v3 native training requires a positive q_lora_rank")
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            DeepseekV3DecoderLayer(config, index, context=context) for index in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(hidden_size=config.hidden_size, eps=config.rms_norm_eps, context=context)
        with torch.device(self.embed_tokens.weight.device):
            self.rotary_emb = RotaryEmbedding(config=_rotary_config(config), context=context)
        self.gradient_checkpointing = False
        self.post_init()

    def forward(
        self, input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None, past_key_values: Any = None,
        inputs_embeds: torch.Tensor | None = None, use_cache: bool | None = None, **kwargs: Any,
    ) -> MoeModelOutputWithPast:
        """Train causal or packed sequences using explicit per-token positions.

        Args:
            input_ids: Token IDs, mutually exclusive with inputs_embeds.
            attention_mask: Optional mask passed to MLA.
            position_ids: Positions of shape [1 or batch, sequence length].
            past_key_values: Must be None during native training.
            inputs_embeds: Precomputed embeddings when input_ids is omitted.
            use_cache: Must be false or unset.
            **kwargs: Packed sequence boundaries and optional hidden-state output settings.

        Returns:
            Final normalized activations and any requested intermediate states.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if past_key_values is not None or use_cache:
            raise ValueError("deepseek_v3 native training does not support KV cache; set use_cache=False")
        if kwargs.pop("output_attentions", False):
            raise ValueError("deepseek_v3 native training does not materialize attention weights")

        hidden_states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if position_ids is None:
            position_ids = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
        if position_ids.shape not in ((1, hidden_states.shape[1]), hidden_states.shape[:2]):
            raise ValueError("position_ids must have shape [1 or batch_size, sequence_length]")
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        output_hidden_states = kwargs.pop("output_hidden_states", False)
        states = () if output_hidden_states else None
        for layer in self.layers:
            if output_hidden_states:
                states += (hidden_states,)
            hidden_states = layer(
                hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask,
                position_ids=position_ids, **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            states += (hidden_states,)
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, hidden_states=states)


class _ExportConfig(DeepseekV3Config):
    """Preserve the official architecture when Transformers writes the runtime class name."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize the public DeepSeek architecture for HF consumers."""
        values = super().to_dict()
        values["architectures"] = [MODEL_SPEC.architecture]
        return values


class HPDeepseekV3ForCausalLM(DeepseekV3PreTrainedModel, GenerationMixin):
    """Native HP architecture with the HF CausalLM output and loss interface."""

    _hp_model_adapter_spec = MODEL_SPEC
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        """Keep HF configuration compatible with the public routed expert family."""
        return True

    def __init__(self, config: DeepseekV3Config, *, context: Mapping[str, Any] | None = None) -> None:
        """Construct the native decoder and language modeling head."""
        super().__init__(config)
        self.model = DeepseekV3Model(config, context=context)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @can_return_tuple
    def forward(
        self, input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None, past_key_values: Any = None,
        inputs_embeds: torch.Tensor | None = None, labels: torch.Tensor | None = None,
        use_cache: bool | None = None, logits_to_keep: int | torch.Tensor = 0, **kwargs: Any,
    ) -> MoeCausalLMOutputWithPast:
        """Project native decoder states and use the HF causal language-model loss contract.

        Args:
            input_ids: Token IDs, mutually exclusive with inputs_embeds.
            attention_mask: Optional mask passed to MLA.
            position_ids: Positions of shape [1 or batch, sequence length].
            past_key_values: Must be None during native training.
            inputs_embeds: Precomputed embeddings when input_ids is omitted.
            labels: Unshifted causal language-model targets.
            use_cache: Must be false or unset.
            logits_to_keep: Number of final positions or explicit indices. Zero keeps all positions.
            **kwargs: Decoder and loss options, including pre-shifted targets in shift_labels.

        Returns:
            Logits, optional loss and any requested hidden states.
        """
        # Online packed batches supply aligned targets for the loss only.
        shift_labels = kwargs.pop("shift_labels", None)
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs,
        )
        selection = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(outputs.last_hidden_state[:, selection, :])
        loss = None
        if shift_labels is not None:
            kwargs["shift_labels"] = shift_labels
        if labels is not None or shift_labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        return MoeCausalLMOutputWithPast(
            loss=loss, logits=logits, past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions, router_logits=outputs.router_logits,
        )

    @classmethod
    def from_config(cls, config: DeepseekV3Config, **kwargs: Any) -> HPDeepseekV3ForCausalLM:
        """Use HF initialization and dtype handling through the native construction API.

        Args:
            config: Architecture and initialization settings.
            **kwargs: Model construction options, including the parallel context.
        """
        return cls._from_config(config, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, *model_args: Any, **kwargs: Any) -> nn.Module:
        """Load official weights through HP's config-first, conversion-aware loader.

        Args:
            pretrained_model_name_or_path: Hub repository or local model directory.
            *model_args: Positional options are unsupported.
            **kwargs: Checkpoint, precision and parallelism options.
        """
        if model_args:
            raise ValueError("Native DeepSeek construction accepts the checkpoint path and keyword options")
        return HyperAutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=pretrained_model_name_or_path, model_factory=cls, **kwargs,
        )

    def save_pretrained(self, *args: Any, **kwargs: Any) -> None:
        """Export with HF metadata while preserving the live model's conversion history."""
        export = copy(self)
        export.config = _ExportConfig.from_dict(self.config.to_dict())
        # Drop the empty history attached by the native loader so HF looks up the registered export rules.
        if vars(export).get("_weight_conversions") == []:
            del export._weight_conversions
        return super(HPDeepseekV3ForCausalLM, export).save_pretrained(*args, **kwargs)


# The generated module can be imported alongside this one. Both own only the HP class key.
register_checkpoint_conversion_mapping(HPDeepseekV3ForCausalLM.__name__, build_weight_conversions(), overwrite=True)
DeepseekV3ForCausalLM = HPDeepseekV3ForCausalLM


def load_model(
    pretrained_model_name_or_path: str, *, force_hf: bool = False, **kwargs: Any,
) -> nn.Module:
    """Build the native model, or the HF baseline when force_hf is explicitly enabled.

    Args:
        pretrained_model_name_or_path: Hub repository or local model directory.
        force_hf: Select the Transformers implementation for comparison.
        **kwargs: Loader options, including load_base_model and config_overrides.

    Returns:
        The model selected by the training recipe.
    """
    return HyperAutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path, force_hf=force_hf,
        model_factory=None if force_hf else HPDeepseekV3ForCausalLM, **kwargs,
    )


__all__ = [
    "MLPConfig", "DeepseekV3MoE", "DeepseekV3DecoderLayer", "DeepseekV3Model",
    "HPDeepseekV3ForCausalLM", "DeepseekV3ForCausalLM", "load_model",
]
