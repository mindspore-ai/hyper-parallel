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

"""Native deepseek_v3 decoder assembled from HyperParallel components.

The HF configuration, grouped router and loss interface are retained. Public module
families construct attention, experts, normalization, MLP and RoPE directly from
configuration and the shared logical job context.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass
from math import log
from typing import Any

import torch
from torch import nn
from transformers.core_model_loading import Concatenate, MergeModulelist
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from transformers.utils import can_return_tuple
from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Config,
    DeepseekV3PreTrainedModel as HFDeepseekV3PreTrainedModel,
)

from hyper_parallel.components.checkpoint import ConcatenateWithSections
from hyper_parallel.components.checkpoint.weight_conversion import WeightConverter
from hyper_parallel.components.modules import MultiLatentAttention, MLP, RMSNorm, RotaryEmbedding
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsModule,
)
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models.deepseek_v3.components import DeepseekV3MoE, MLPConfig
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


def build_weight_conversions(config: DeepseekV3Config) -> list[WeightConverter]:
    """Map official individual experts and latent projections to the native tree.

    Args:
        config: Defines the Q/KV projection sizes and whether to fuse their biases.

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
    sections = (config.q_lora_rank, config.kv_lora_rank + config.qk_rope_head_dim)
    for suffix in ("weight", "bias") if config.attention_bias else ("weight",):
        rules.append(WeightConverter(
            source_patterns=[f"self_attn.q_a_proj.{suffix}", f"self_attn.kv_a_proj_with_mqa.{suffix}"],
            target_patterns=f"self_attn.linear_qkv.{suffix}",
            operations=[ConcatenateWithSections(dim=0, sections=sections)],
        ))
    return rules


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


class DeepseekV3ForCausalLM(DeepseekV3PreTrainedModel, GenerationMixin):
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
        """Construct the production network once and declare official weight conversions."""
        super().__init__(config)
        self.model = DeepseekV3Model(config, context=context)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._hp_weight_conversions = build_weight_conversions(config)
        # HF also needs reverse rules when exporting a model trained from scratch.
        self._weight_conversions = list(self._hp_weight_conversions)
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
    def from_config(cls, config: DeepseekV3Config, **kwargs: Any) -> "DeepseekV3ForCausalLM":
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
        model_factory=None if force_hf else DeepseekV3ForCausalLM, **kwargs,
    )


__all__ = [
    "DeepseekV3DecoderLayer", "DeepseekV3Model", "DeepseekV3ForCausalLM", "load_model",
]
