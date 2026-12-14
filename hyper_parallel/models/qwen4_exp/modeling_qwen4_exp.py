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
"""Qwen4 training components, derived from Transformers 5.24.1 (Apache-2.0).

Copyright 2026 The Qwen Team and The HuggingFace Inc. team.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import initialization as init
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache
from transformers.generation import GenerationMixin
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
)
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    MoeModelOutputWithPast,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import (
    ALL_ATTENTION_FUNCTIONS,
    PreTrainedModel,
    slice_logits_to_keep,
)
from transformers.models.qwen4_exp.configuration_qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)
from transformers.processing_utils import Unpack
from transformers.utils import (
    TransformersKwargs,
    can_return_tuple,
    logging,
    torch_compilable_check,
)
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import (
    accepts_precomputed_kwargs,
    get_max_seqlen,
    is_flash_attention_requested,
    merge_with_config_defaults,
)
from transformers.utils.output_capturing import OutputRecorder, capture_outputs
from transformers.vision_utils import (
    get_vision_attention_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from hyper_parallel.components.modules.attention.gated_delta_net import (
    GatedDeltaNet,
    GatedDeltaNetModule,
)
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsModule,
)
from hyper_parallel.core.dtensor.dtensor import DTensor

from .checkpoint import register_checkpoint_mapping
from .components.attention import (
    Qwen4ExpTextAttention,
    eager_attention_forward,
    rotate_half,
)
from .components.hyper_connection import Qwen4ExpTextGatedResidual, Qwen4ExpTextRMSNorm
from .components.moe import Qwen4ExpTextSparseMoeBlock, Qwen4ExpTextTopKRouter
from .components.ple import (
    Qwen4ExpTextNGramEmbedding,
    Qwen4ExpTextPLELayer,
    _build_layer_multipliers,
)
from .components.sequence import gather_optional_outputs, local_slice, sequence_context
from .components.vision import Qwen4ExpVisionPatchProjection

logger = logging.get_logger(__name__)


@dataclass
class Qwen4ExpBaseModelOutputWithPast(MultimodalMoeBaseModelOutputWithPast):
    """Internal multimodal output.

    Args:
        mtp_hidden_states: Local pre-mixer residual streams for the draft head.
    """

    mtp_hidden_states: torch.Tensor | None = None

    @property
    def image_hidden_states(self) -> Any:
        """Expose the legacy image-feature view of the structured output."""
        logger.warning_once(
            "`image_hidden_states` is deprecated and will return a list of all hidden "
            "states per layer from v5.30; Use `out.image_outputs.pooler_output` to obtain pooled features."
        )
        return self.image_outputs.pooler_output


class Qwen4ExpTextRotaryEmbedding(nn.Module):
    """Generate the released multi-axis text rotary positions."""

    def __init__(self, config: Qwen4ExpTextConfig) -> None:
        """Construct parameters and immutable execution metadata."""
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config)

        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)
        self.mrope_section = config.rope_parameters.get("mrope_section", [11, 11, 10])

    @staticmethod
    def compute_default_rope_parameters(
        config: Qwen4ExpTextConfig, device: Any = None, **_kwargs: Any
    ) -> tuple[torch.Tensor, float]:
        """Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
        Returns:
            Tuple of (`Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_parameters["rope_theta"]
        partial_rotary_factor = config.rope_parameters.get("partial_rotary_factor", 1.0)
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        dim = int(head_dim * partial_rotary_factor)

        attention_factor = 1.0  # Unused in this type of RoPE
        # Compute the inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        return inv_freq.to(device), attention_factor

    @dynamic_rope_update
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Any:
        # In contrast to other models, Qwen4ExpText has different position ids for the grids
        # So position_ids is broadcast to (3, bs, positions) and freqs has shape (3, bs, positions, dim // 2)
        """Generate the released multi-axis text rotary positions.

        Args:
            x: Input activation tensor.
            position_ids: Global text or multimodal rotary position indices.
        """
        position_ids = position_ids.expand(3, -1, -1)
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling

        sin = self.recomposition_frequencies(sin)
        cos = self.recomposition_frequencies(cos)
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def recomposition_frequencies(self, freq: Any) -> Any:
        """Recompose the frequencies into the final spatial layout used per each grid.

        Args:
            freq: Rotary frequency tensor.
        """
        freqs_thw = freq[0]  # just overwrite the first dimension T
        for dim, offset in enumerate((1, 2), start=1):  # H, W
            length = self.mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_thw[..., idx] = freq[dim, ..., idx]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)


class Qwen4ExpTextDecoderLayer(GradientCheckpointingLayer):
    """Combine PLE, parallel attention, MoE and hyper-connections."""

    def __init__(self, config: Qwen4ExpTextConfig, layer_idx: int, *, context: dict[str, Any] | None = None) -> None:
        """Construct parameters and immutable execution metadata."""
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.cp = sequence_context(context)
        if self.layer_type == "linear_attention":
            gdn_config = deepcopy(config)
            gdn_config.layer_idx = layer_idx
            options = dict(getattr(config, "hp_gdn", {}))
            options.setdefault("backend", "eager")
            options.setdefault("conv_backend", "eager")
            options.setdefault("chunk_size", 16)
            options.setdefault("ulysses_degree", None)
            options.setdefault("qk_norm_in_fp32", True)
            self.linear_attn = GatedDeltaNet(config=gdn_config, context=context, **options)
        else:
            self.self_attn = Qwen4ExpTextAttention(config, layer_idx, context=context)
        self.mlp = Qwen4ExpTextSparseMoeBlock(config, context=context)
        ple_layer_index = config.ple_layer_ids.index(layer_idx + 1) if layer_idx + 1 in config.ple_layer_ids else None
        self.ple = (
            Qwen4ExpTextPLELayer(config, layer_idx, ple_layer_index, context=context)
            if ple_layer_index is not None
            else None
        )
        self.attn_hyper_connection = Qwen4ExpTextGatedResidual(config)
        self.mlp_hyper_connection = Qwen4ExpTextGatedResidual(config)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        conv_mask: torch.Tensor | None = None,
        cache: Cache | None = None,
        ple_input_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        """Combine PLE, parallel attention, MoE and hyper-connections.

        Args:
            hidden_states: Input activations with features on the last dimension.
            position_embeddings: Precomputed rotary cosine and sine tensors.
            attention_mask: Padding or causal visibility mask.
            conv_mask: Padding mask for convolutional states.
            cache: Optional inference cache; the training model rejects cached execution.
            ple_input_ids: Original token IDs used for n-gram embedding lookup.
        """
        if self.cp is not None and self.layer_type == "linear_attention" and conv_mask is not None:
            conv_mask = local_slice(conv_mask, self.cp)
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(hidden_states, ple_input_ids, cache, conv_mask=conv_mask)

        hidden_states, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states, cache=cache, attention_mask=conv_mask, **kwargs)
        else:
            hidden_states, _ = self.self_attn(
                hidden_states,
                position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        hidden_states = hyper_input + injection.flatten(-2)

        hidden_states, hyper_input, injection_weights = self.mlp_hyper_connection(hidden_states)
        hidden_states = self.mlp(hidden_states)

        injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        hidden_states = hyper_input + injection.flatten(-2)
        return hidden_states


class Qwen4ExpPreTrainedModel(PreTrainedModel):
    """Initialize the final training components with released model semantics."""

    config_class = Qwen4ExpConfig
    config: Qwen4ExpConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = None  # will be set on text and vision separately
    _supports_flash_attn = False  # flash-mla kernels need a bit more work in the way we enable them!
    _supports_sdpa = True
    _keys_to_ignore_on_load_unexpected = [r"^mtp.*"]
    _can_record_outputs = None  # will be set on text and vision separately
    _is_stateful = True
    _can_compile_fullgraph = True
    _supports_flex_attn = False
    # This embedding is so big (~95 GiB) that on most hardware setups, we must completely skip it from the `device_map`
    # as otherwise
    # it will lead to full model offloading, and memory OOM as accelerate tries to put cpu-offloaded params back on
    # accelerator
    # during forward. Note that if it fits on accelerator (e.g. huge B200 gpus), then it will not be skipped, and will
    # be put on device
    _no_placement_params = ["ple.ple_embedding.ngram_embedding.weight"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, (GatedDeltaNetModule, GroupedExpertsModule)):
            # This model initializes final components; the family fallback must not overwrite them.
            module._hp_reset_after_materialization = False
        if isinstance(module, GatedDeltaNetModule):
            init.ones_(module.dt_bias)
            # Lower bound kept away from 0 so log(A) never becomes -inf
            init.uniform_(module.A_log, 0.01, 16)
            # FSDP owns the storage; apply the pointwise transform to its local shard.
            local_a = module.A_log.to_local() if isinstance(module.A_log, DTensor) else module.A_log
            local_a.log_()
        # We initialize with 0s to be 1 centered as the RMSNorm here does (1 + weight)
        elif isinstance(module, Qwen4ExpTextRMSNorm):
            init.zeros_(module.weight)
        elif isinstance(module, GroupedExpertsModule):
            init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, Qwen4ExpTextTopKRouter):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        if isinstance(module, Qwen4ExpTextNGramEmbedding):
            init.copy_(
                module.layer_multipliers,
                _build_layer_multipliers(
                    module.unigram_vocab_size, module.ngram_size, module.ple_layer_index, module.seed
                ),
            )
            init.copy_(module.ngram_heads_vocab_sizes, torch.tensor(module.head_vocab_sizes, dtype=torch.long))
            init.copy_(module.ngram_heads_offsets, torch.tensor(module.head_offsets, dtype=torch.long))
        elif isinstance(module, Qwen4ExpTextPLELayer):
            init.zeros_(module.conv1d.weight)


@dataclass
class Qwen4ExpTextOutput(MoeModelOutputWithPast):
    """Internal text output carrying the local pre-mixer streams for MTP."""

    mtp_hidden_states: torch.Tensor | None = None


class Qwen4ExpTextModel(Qwen4ExpPreTrainedModel):
    """Execute directly constructed decoder layers and expose MTP streams."""

    config_class = Qwen4ExpTextConfig
    config: Qwen4ExpTextConfig
    _no_split_modules = ["Qwen4ExpTextDecoderLayer"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(Qwen4ExpTextTopKRouter, index=0),
        "attentions": Qwen4ExpTextAttention,
        "hidden_states": Qwen4ExpTextDecoderLayer,
    }

    def __init__(self, config: Qwen4ExpTextConfig, *, context: dict[str, Any] | None = None) -> None:
        """Construct the final text layers.

        Args:
            config: Released text architecture configuration.
            context: Job topology shared by all parallel components.
        """
        super().__init__(config)
        self.cp = sequence_context(context)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [
                Qwen4ExpTextDecoderLayer(config, layer_idx, context=context)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.rotary_emb = Qwen4ExpTextRotaryEmbedding(config=config)
        self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        ple_input_ids: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        """ple_input_ids (`LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Original token ids used by Per-Layer Embedding (PLE). This is only needed when PLE is enabled and
            `inputs_embeds` are passed instead of `input_ids`.

        Args:
            input_ids: Token IDs in global sequence order.
            attention_mask: Padding or causal visibility mask.
            position_ids: Global text or multimodal rotary position indices.
            cache: Optional inference cache; the training model rejects cached execution.
            inputs_embeds: Precomputed token embeddings.
            use_cache: Whether cached execution is requested.
            ple_input_ids: Original token IDs used for n-gram embedding lookup.
        """
        if cache is not None or use_cache:
            raise ValueError("Qwen4 training components require use_cache=False; use Transformers for cached inference")
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if self.config.ple_layer_ids and ple_input_ids is None:
            # If we do not have input_ids but have ple, we need to revert the embeddings to find back the ids
            ple_input_ids = input_ids if input_ids is not None else self.reverse_embedding(inputs_embeds)

        position_ids, text_position_ids = self._prepare_position_ids(inputs_embeds, position_ids)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": text_position_ids,
                # Due to the indexer, we always want to create a mask to then simply overlay the indexer mask in each
                # layer - otherwise
                # we may have to recreate it in each layer if it gets skipped
                "allow_is_causal_skip": False,
            }
            causal_mask_mapping = {
                "indexed_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

        conv_mask = causal_mask_mapping.get("linear_attention")
        if self.config.ple_layer_ids and conv_mask is not None:
            eos_token_id = self.config.eos_token_id
            eos_token_id = eos_token_id[0] if isinstance(eos_token_id, list) else eos_token_id
            ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos_token_id)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        hidden_states = hidden_states.repeat(1, 1, self.config.hc_count)

        if self.cp is not None:
            hidden_states = local_slice(hidden_states, self.cp)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_mapping["indexed_attention"],
                conv_mask=conv_mask,
                cache=cache,
                ple_input_ids=ple_input_ids,
                **kwargs,
            )

        mtp_hidden_states = hidden_states
        hidden_states = self.hyper_connection_mixer(hidden_states)
        if self.cp is not None:
            hidden_states = self.cp.gather_sequence(hidden_states)[0]

        return Qwen4ExpTextOutput(
            mtp_hidden_states=mtp_hidden_states,
            last_hidden_state=hidden_states,
            cache=cache,
        )

    @staticmethod
    def _prepare_position_ids(inputs_embeds, position_ids):
        """Normalize full-sequence text and multi-axis rotary positions."""
        # position_ids are the full position_ids here, as the indexer needs full position_embeddings
        if position_ids is None:
            past_seen_tokens = 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        elif position_ids.shape[0] == 1:
            text_position_ids = position_ids[0]
            position_ids = position_ids.expand(3, -1, -1)
        else:
            text_position_ids = None

        return position_ids, text_position_ids

    def reverse_embedding(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Recover token IDs from exact embedding matches for PLE.

        Args:
            inputs_embeds: Precomputed token embeddings.
        """
        # If only inputs_embeds are provided, reverse main embedding to find the input_ids - this allows to `generate`
        # from `inputs_embeds` only as other models (otherwise it would need the value from both embeddings)
        with torch.no_grad():
            input_ids = (
                (inputs_embeds[:, :, None, :] == self.embed_tokens.weight[None, None, :, :]).all(dim=3).nonzero()[:, 2]
            )
            try:
                input_ids = input_ids.view(inputs_embeds.shape[:2])
            except RuntimeError as exc:
                raise RuntimeError(
                    "It seems like you tried to call `forward` from `inputs_embeds` without providing "
                    "`input_ids`, and that "
                    "the `inputs_embeds` you provided do not exactly match the embedding weights. "
                    "Since Qwen4 needs to reverse "
                    "the embedding to compute another embedding, make sure you provide exact `inputs_embeds`"
                ) from exc
        return input_ids


def load_balancing_loss_func(
    gate_logits: torch.Tensor | tuple[torch.Tensor] | None,
    num_experts: int | None = None,
    top_k: Any = 2,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    """Computes auxiliary load balancing loss as in Switch Transformer - implemented in tensor.

    See Switch Transformer (https://huggingface.co/papers/2101.03961) for more details. This function implements the
    loss
    function presented in equations (4) - (6) of the paper. It aims at penalizing cases where the routing between
    experts is too unbalanced.

    Args:
        gate_logits:
            Logits from the `gate`, should be a tuple of model.config.num_hidden_layers tensors of
            shape [batch_size X sequence_length, num_experts].
        num_experts:
            Number of experts
        top_k:
            The number of experts to route per-token, can be also interpreted as the `top-k` routing
            parameter.
        attention_mask (`Tensor`, *optional*):
            The attention_mask used in forward function
            shape [batch_size X sequence_length] if not None.

    Returns:
        The auxiliary loss.
    """
    if gate_logits is None or not isinstance(gate_logits, tuple):
        return 0

    # Accumulate assignment counts and probability sums layer by layer, normalizing at the end,
    # so peak memory stays O(seq_len * num_experts) regardless of the number of layers.
    compute_device = gate_logits[0].device
    # Use histc to avoid bincount's device-to-host sync.
    # GPU requires integers for determinism; CPU and MPS require floats for support and determinism.
    histc_dtype = torch.float32 if compute_device.type in ("cpu", "mps") else torch.int32
    tokens_per_expert_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    router_prob_sum = torch.zeros(num_experts, dtype=torch.float32, device=compute_device)
    total_rows = 0.0

    flat_mask = None
    if attention_mask is not None:
        # The same flat mask applies to every layer's [batch_size * sequence_length] rows.
        flat_mask = attention_mask.reshape(-1).to(device=compute_device, dtype=torch.float32)

    for layer_gate in gate_logits:
        routing_weights = torch.nn.functional.softmax(layer_gate.to(compute_device), dim=-1)
        _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
        if attention_mask is None:
            # Count top-k assignments with fixed bounds to avoid a device-to-host sync.
            tokens_per_expert_sum = tokens_per_expert_sum + torch.histc(
                selected_experts.reshape(-1).to(histc_dtype), bins=num_experts, min=0, max=num_experts
            )
            # Sum of routing probabilities per expert
            router_prob_sum = router_prob_sum + routing_weights.float().sum(dim=0)
            total_rows = total_rows + routing_weights.shape[0]
        else:
            # Same reductions, weighted by the attention mask to exclude padding tokens
            tokens_per_expert_sum = tokens_per_expert_sum + torch.zeros(
                num_experts, dtype=torch.float32, device=compute_device
            ).scatter_add_(0, selected_experts.reshape(-1), flat_mask.repeat_interleave(top_k))
            router_prob_sum = router_prob_sum + (routing_weights.float() * flat_mask.unsqueeze(-1)).sum(dim=0)
            total_rows = total_rows + flat_mask.sum()

    tokens_per_expert = tokens_per_expert_sum / total_rows
    router_prob_per_expert = router_prob_sum / total_rows

    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


class Qwen4ExpVisionRotaryEmbedding(nn.Module):
    """
    Simple axial 2D rope with same freqs used for H and W grids. The freqs are
    pre-computed using `head-dim//4` which is later used to concat H and W positions.
    The final angles rotate over the whole head dim, no partial rotation involved.
    """

    def __init__(self, config: Qwen4ExpVisionConfig) -> None:
        """Construct parameters and immutable execution metadata."""
        super().__init__()
        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn: Callable = self.compute_axial_rope_parameters
        if self.rope_type != "axial":
            raise ValueError(f"{self.__class__.__name__} supports only axial rope, but requested {self.rope_type}")
        inv_freq, self.attention_scaling = rope_init_fn(self.config)

        self.inv_freq = nn.Buffer(inv_freq, persistent=False)
        self.original_inv_freq = nn.Buffer(inv_freq.clone(), persistent=False)

    @staticmethod
    def compute_axial_rope_parameters(
        config: Qwen4ExpVisionConfig, device: Any = None, **_kwargs: Any
    ) -> tuple[torch.Tensor, float]:
        """Computes the inverse frequencies according to the original RoPE implementation
        Args:
            config ([`~transformers.PreTrainedConfig`]):
                The model configuration.
        Returns:
            Tuple of (`Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
            post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
        """
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        spatial_dim = dim // 2

        attention_factor = 1.0  # Unused in this type of RoPE
        inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))
        return inv_freq.to(device), attention_factor

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Any:
        # position_ids: (2, N) — row 0 = h coords, row 1 = w coords
        """Execute the component with its declared tensor contract.

        Args:
            x: Input activation tensor.
            position_ids: Global text or multimodal rotary position indices.
        """
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling

        cos = self.recomposition_frequencies(cos)
        sin = self.recomposition_frequencies(sin)
        return cos, sin

    def recomposition_frequencies(self, freq: Any) -> Any:
        """Recompose the frequencies into the final spatial layout used per each grid.

        Args:
            freq: Rotary frequency tensor.
        """
        freq_h, freq_w = freq[:, 0], freq[:, 1]
        freq_hw = torch.cat([freq_h, freq_w], dim=-1)
        return torch.cat([freq_hw, freq_hw], dim=-1)


class Qwen4ExpVisionMLP(nn.Module):
    """Apply the released vision feed-forward projections."""

    def __init__(self, config: Any) -> None:
        """Construct parameters and immutable execution metadata."""
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state: torch.Tensor) -> Any:
        """Apply the released vision feed-forward projections.

        Args:
            hidden_state: Input activations.
        """
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen4ExpVisionPatchEmbed(nn.Module):
    """Project spatiotemporal patches into vision features."""

    def __init__(self, config: Any) -> None:
        """Construct parameters and immutable execution metadata."""
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = Qwen4ExpVisionPatchProjection(self.in_channels, self.embed_dim, kernel_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project spatiotemporal patches into vision features.

        Args:
            hidden_states: Input activations with features on the last dimension.
        """
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states


class Qwen4ExpVisionPatchMerger(nn.Module):
    """Merge neighboring vision tokens into text-width features."""

    def __init__(self, config: Qwen4ExpVisionConfig, use_postshuffle_norm: Any = False) -> None:
        """Construct parameters and immutable execution metadata."""
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Merge neighboring vision tokens into text-width features.

        Args:
            x: Input activation tensor.
        """
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply vision rotary positions to queries and keys.

    Args:
        q: Query features.
        k: Key features.
        cos: Rotary cosine values.
        sin: Rotary sine values.
    """
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    q_embed = q_embed.to(orig_q_dtype)
    k_embed = k_embed.to(orig_k_dtype)
    return q_embed, k_embed


class Qwen4ExpVisionAttention(nn.Module):
    """Execute full vision attention within each replicated CP view."""

    def __init__(self, config: Qwen4ExpVisionConfig) -> None:
        """Construct parameters and immutable execution metadata."""
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1  # needed for eager attention
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Execute full vision attention within each replicated CP view.

        Args:
            hidden_states: Input activations with features on the last dimension.
            cu_seqlens: Cumulative boundaries of packed vision sequences.
            position_embeddings: Precomputed rotary cosine and sine tensors.
            max_seqlen: Maximum sequence length in the packed batch.
        """
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        if is_flash_attention_requested(self.config):
            # Flash Attention: Use cu_seqlens for variable length attention
            max_seqlen = get_max_seqlen(cu_seqlens, self.config, kwargs={"max_seqlen": max_seqlen})
            attn_output, _ = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                **kwargs,
            )
        else:
            # Other implementations: Process each chunk separately
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            splits = [
                torch.split(tensor, lengths.tolist(), dim=2) for tensor in (query_states, key_states, value_states)
            ]

            attn_outputs = [
                attention_interface(
                    self,
                    q,
                    k,
                    v,
                    attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    is_causal=False,
                    **kwargs,
                )[0]
                for q, k, v in zip(*splits)
            ]
            attn_output = torch.cat(attn_outputs, dim=1)

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output


class Qwen4ExpVisionBlock(GradientCheckpointingLayer):
    """Apply vision attention and MLP residual branches."""

    def __init__(self, config: Any, attn_implementation: str = "sdpa") -> None:
        """Construct parameters and immutable execution metadata."""
        del attn_implementation
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen4ExpVisionAttention(config=config)
        self.mlp = Qwen4ExpVisionMLP(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """cu_seqlens (`Tensor`):
            Cumulative sequence lengths used for packed variable-length attention in Flash Attention kernels.

        Args:
            hidden_states: Input activations with features on the last dimension.
            cu_seqlens: Cumulative boundaries of packed vision sequences.
            position_embeddings: Precomputed rotary cosine and sine tensors.
        """
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Qwen4ExpVisionModel(Qwen4ExpPreTrainedModel):
    """Encode images or videos with the released vision architecture."""

    config_class = Qwen4ExpVisionConfig
    config: Qwen4ExpVisionConfig
    input_modalities = ("image", "video")
    _can_record_outputs = {
        "hidden_states": Qwen4ExpVisionBlock,
        "attentions": Qwen4ExpVisionAttention,
    }
    _no_split_modules = ["Qwen4ExpVisionBlock"]

    def __init__(self, config: Qwen4ExpVisionConfig, *inputs: Any, **kwargs: Any) -> None:
        """Construct parameters and immutable execution metadata."""
        super().__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen4ExpVisionPatchEmbed(
            config=config,
        )

        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        # How the (square) learned position grid is resampled to each image's grid.
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)
        self.interpolation_align_corners = True
        self.interpolation_mode = "bilinear"

        self.rotary_pos_emb = Qwen4ExpVisionRotaryEmbedding(config)

        self.blocks = nn.ModuleList([Qwen4ExpVisionBlock(config) for _ in range(config.depth)])
        self.merger = Qwen4ExpVisionPatchMerger(
            config=config,
            use_postshuffle_norm=False,
        )

        self.gradient_checkpointing = False

        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Args:
            hidden_states (`Tensor` of shape `(seq_len, hidden_size)`):
                The final hidden states of the model.
            grid_thw (`Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image in LLM.

        Returns:
            `Tensor`: hidden_states.
        """
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=self.num_grid_per_side,
            mode=self.interpolation_mode,
            align_corners=self.interpolation_align_corners,
            spatial_merge_size=self.config.spatial_merge_size,
            kwargs=kwargs,
        )
        position_ids = get_vision_position_ids(grid_thw, self.spatial_merge_size, kwargs=kwargs)
        cu_seqlens, max_seqlen = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)

        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = (self.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
        position_embeddings = self.rotary_pos_emb(hidden_states, position_ids)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)

        for blk in self.blocks:
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        merged_hidden_states = self.merger(hidden_states)

        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
        )


class Qwen4ExpModel(Qwen4ExpPreTrainedModel):
    """Fuse visual features and execute the parallel text backbone."""

    base_model_prefix = "model"
    # Reference: fix gemma3 grad acc #37208
    accepts_loss_kwargs = False
    input_modalities = ("image", "video", "text")
    # Qwen4ExpDecoderLayer, inherited from Qwen3_5MoeModel and renamed by prefix, does not exist
    _no_split_modules = ["Qwen4ExpTextDecoderLayer", "Qwen4ExpVisionBlock"]

    def __init__(self, config: Qwen4ExpConfig, *, context: dict[str, Any] | None = None) -> None:
        """Construct the final multimodal backbone.

        Args:
            config: Released multimodal architecture configuration.
            context: Job topology shared by all parallel components.
        """
        super().__init__(config)
        self.cp = sequence_context(context)
        self.visual = Qwen4ExpVisionModel(config.vision_config)
        self.language_model = Qwen4ExpTextModel(config.text_config, context=context)
        self.rope_deltas = None  # cache rope_deltas here

        # Initialize weights and apply final processing
        self.post_init()

    def get_vision_position_ids(
        self,
        start_position: int,
        grid_thw: list[int, int, int] | torch.Tensor,
        temp_merge_size: int = 1,
        spatial_merge_size: int = 1,
        time_interval: float | torch.Tensor = 1.0,
        device: str | torch.device | None = None,
    ) -> Any:
        """Compute 3D positional indices for vision tokens derived from a single image or video input.

        The positions are generated from the input grid defined by temporal (T), height (H), and
        width (W) dimensions. Temporal and spatial dimensions can be downscaled according to the
        merge sizes used in the vision backbone. The resulting positions are offset by `start_position`.

        Args:
            start_position (`int`):
                Offset added to all computed positional indices.
            grid_thw (`Sequence[int]` or `Tensor` of shape `(3,)`):
                The (T, H, W) grid representing the feature layout of the current image or video after patch
                embedding.
            temp_merge_size (`int`, *optional*):
                Factor by which the temporal dimension is reduced in the backbone. The temporal grid size is divided
                by this value. Defaults to 1.
            spatial_merge_size (`int`, *optional*):
                Factor by which the spatial dimensions (H and W) are reduced in the backbone. Both H and W are divided
                by this value. Defaults to 1.
            time_interval (`float` or scalar `Tensor`, *optional*, defaults to 1.0):
                Spacing factor applied before quantizing temporal position indices.
            device (`str` or `device`, *optional*):
                Device on which the resulting tensor is allocated. If `None`, uses the current default device.

        Returns:
            LongTensor of shape (3, sequence_length):
                Positional indices for temporal, height, and width dimensions,
                flattened into sequence form and offset by `start_position`.
        """
        llm_grid_t, llm_grid_h, llm_grid_w = (
            grid_thw[0].item() // temp_merge_size,
            grid_thw[1].item() // spatial_merge_size,
            grid_thw[2].item() // spatial_merge_size,
        )

        position_temporal = (torch.arange(llm_grid_t, device=device) * time_interval).long()
        position_height = torch.arange(llm_grid_h, device=device) + start_position
        position_width = torch.arange(llm_grid_w, device=device) + start_position

        T_grid, H_grid, W_grid = torch.meshgrid(position_temporal, position_height, position_width, indexing="ij")
        vision_position_ids = torch.stack([T_grid, H_grid, W_grid], dim=0).reshape(3, -1)
        vision_position_ids[0] += start_position  # must be after time_interval multiply
        return vision_position_ids

    def get_rope_index(
        self,
        input_ids: torch.LongTensor,
        mm_token_type_ids: torch.IntTensor,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Difference from Qwen2VL/Qwen2.5VL's get_rope_index:
        - Since Qwen3.5 use timestamps to separate videos, like <t1> <vision_start> <frame1> <vision_end> <t2>
        <vision_start> <frame2> <vision_end>, the video_grid_thw should also be split too.

        Args:
            input_ids (`LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you
                provide
                it.
            mm_token_type_ids (`IntTensor` of shape `(batch_size, sequence_length)`):
                Token type ids matching each modality to a different value in the input sequence, i.e. text (0), image
                (1), video (2).
            image_grid_thw (`LongTensor` of shape `(num_images, 3)`, *optional*):
                The temporal, height and width of feature shape of each image in LLM.
            video_grid_thw (`LongTensor` of shape `(num_videos, 3)`, *optional*):
                The temporal, height and width of feature shape of each video in LLM.
            attention_mask (`Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

                - 1 for tokens that are **not masked**,
                - 0 for tokens that are **masked**.

        Returns:
            position_ids (`LongTensor` of shape `(3, batch_size, sequence_length)`)
            mrope_position_deltas (`Tensor` of shape `(batch_size)`)
        """

        # Separate video grid thw into multiple grids because timestamps are used to separate videos.
        if video_grid_thw is not None:
            video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
            video_grid_thw[:, 0] = 1
        spatial_merge_size = self.config.vision_config.spatial_merge_size

        mrope_position_deltas = []
        position_ids = torch.zeros(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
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
                current_input_ids = current_input_ids[attention_mask[batch_idx].bool()]
                input_token_type = input_token_type[attention_mask[batch_idx].bool()]

            input_type_group = []
            for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
                group = list(group)
                start_index = group[0][0]
                end_index = group[-1][0] + 1
                input_type_group.append((key, start_index, end_index))

            current_pos = 0
            llm_pos_ids_list = []
            for modality_type, start_idx, end_idx in input_type_group:
                # text == 0
                if modality_type == 0:
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos
                    )
                    current_pos += text_len
                # image == 1, video == 2
                else:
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
    def _merge_vision_features(self, input_ids, inputs_embeds, mm_encoder_outputs):
        """Place encoded image and video features at their token placeholders."""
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

        return inputs_embeds

    @can_return_tuple
    def get_video_features(
        self,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        # Same implementation as for images
        """Encode videos and return features for multimodal insertion.

        Args:
            pixel_values_videos: Flattened video patches.
            video_grid_thw: Temporal, height and width grid sizes for videos.
        """
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    @accepts_precomputed_kwargs(modality="image")
    @can_return_tuple
    def get_image_features(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | BaseModelOutputWithPooling:
        """Encode images and return features for multimodal insertion.

        Args:
            pixel_values: Flattened image patches.
            image_grid_thw: Temporal, height and width grid sizes for images.
        """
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
    ) -> Any:
        """Build multimodal placeholder masks and validate feature counts.

        Args:
            input_ids: Token IDs in global sequence order.
            inputs_embeds: Precomputed token embeddings.
            image_features: Encoded image features to place at image tokens.
            video_features: Encoded video features to place at video tokens.
        """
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

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def compute_3d_position_ids(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        cache: torch.Tensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
    ) -> torch.Tensor | None:
        """Resolve global text and vision positions before sequence partitioning.

        Args:
            input_ids: Token IDs in global sequence order.
            inputs_embeds: Precomputed token embeddings.
            image_grid_thw: Temporal, height and width grid sizes for images.
            video_grid_thw: Temporal, height and width grid sizes for videos.
            attention_mask: Padding or causal visibility mask.
            cache: Optional inference cache; the training model rejects cached execution.
            mm_token_type_ids: Token modality identifiers.
        """
        cache_length = 0 if cache is None else cache.get_seq_length()
        has_multimodal = image_grid_thw is not None or video_grid_thw is not None
        if has_multimodal and mm_token_type_ids is None and input_ids is not None:
            raise ValueError(
                "Multimodal data was passed (via `image_grid_thw` or `video_grid_thw`) but `mm_token_type_ids` is "
                "missing. Please pass `mm_token_type_ids` to the model so that multimodal RoPE (M-RoPE) can be "
                "computed correctly. `mm_token_type_ids` is returned by the processor alongside `input_ids`."
            )
        can_compute_mrope = input_ids is not None and mm_token_type_ids is not None and has_multimodal

        if can_compute_mrope and (self.rope_deltas is None or cache_length == 0):
            position_ids, rope_deltas = self.get_rope_index(
                input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
            )
            self.rope_deltas = rope_deltas
        # Use pre-calculated rope-deltas to infer correct 3D position ids during incremental
        # generation (cache_length > 0) or when only inputs_embeds is provided (no input_ids
        # to recompute from). Skip when input_ids is provided without cache to avoid shape
        # mismatches from stale rope_deltas (e.g., training forward pass after generation).
        elif self.rope_deltas is not None and (cache_length > 0 or input_ids is None):
            batch_size, seq_length, _ = inputs_embeds.shape
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids = position_ids.masked_fill(attention_mask == 0, 0)
                position_ids = position_ids.view(1, batch_size, -1).repeat(3, 1, 1).to(inputs_embeds.device)
            else:
                position_ids = torch.arange(cache_length, cache_length + seq_length)
                position_ids = position_ids.view(1, 1, -1).expand(3, batch_size, -1).to(inputs_embeds.device)
            delta = self.rope_deltas.repeat_interleave(batch_size // self.rope_deltas.shape[0], dim=0)
            position_ids = position_ids + delta.to(device=inputs_embeds.device)
        else:
            # Can't build correct 3D positions. Let the model infer it
            position_ids = None
        return position_ids

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple | Qwen4ExpBaseModelOutputWithPast:
        """Fuse visual features and execute the parallel text backbone.

        Args:
            input_ids: Token IDs in global sequence order.
            attention_mask: Padding or causal visibility mask.
            position_ids: Global text or multimodal rotary position indices.
            cache: Optional inference cache; the training model rejects cached execution.
            inputs_embeds: Precomputed token embeddings.
            pixel_values: Flattened image patches.
            pixel_values_videos: Flattened video patches.
            image_grid_thw: Temporal, height and width grid sizes for images.
            video_grid_thw: Temporal, height and width grid sizes for videos.
            mm_token_type_ids: Token modality identifiers.
            mm_encoder_outputs: Previously encoded image or video features.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if (pixel_values is not None or pixel_values_videos is not None) and mm_encoder_outputs is not None:
            raise ValueError(
                "You cannot specify both pixel_values/pixel_values_videos and mm_encoder_outputs at the same time"
            )

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        ple_input_ids = None
        if self.config.text_config.ple_layer_ids:
            # If we do not have input_ids but have ple, we need to revert the embeddings to find back the ids
            ple_input_ids = input_ids if input_ids is not None else self.language_model.reverse_embedding(inputs_embeds)

        mm_encoder_outputs = mm_encoder_outputs if mm_encoder_outputs is not None else {}
        if mm_encoder_outputs.get("image") is None and pixel_values is not None:
            mm_encoder_outputs["image"] = self.get_image_features(
                pixel_values, image_grid_thw, return_dict=True, **kwargs
            )

        if mm_encoder_outputs.get("video") is None and pixel_values_videos is not None:
            mm_encoder_outputs["video"] = self.get_video_features(
                pixel_values_videos, video_grid_thw, return_dict=True, **kwargs
            )

        inputs_embeds = self._merge_vision_features(input_ids, inputs_embeds, mm_encoder_outputs)

        if position_ids is None:
            position_ids = self.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
            )

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=inputs_embeds,
            ple_input_ids=ple_input_ids,
            **kwargs,
        )

        gather_optional_outputs(outputs, self.cp)
        return Qwen4ExpBaseModelOutputWithPast(
            **outputs, image_outputs=mm_encoder_outputs.get("image"), video_outputs=mm_encoder_outputs.get("video")
        )


@dataclass
class Qwen4ExpCausalLMOutputWithPast(MultimodalMoeCausalLMOutputWithPast):
    """HF-compatible public training outputs without internal MTP streams."""

    @property
    def image_hidden_states(self) -> Any:
        """Expose the legacy image-feature view of the structured output."""
        logger.warning_once(
            "`image_hidden_states` is deprecated and will return a list of all hidden "
            "states per layer from v5.30; Use `out.image_outputs.pooler_output` to obtain pooled features."
        )
        return self.image_outputs.pooler_output


class Qwen4ExpMultiTokenPrediction(Qwen4ExpPreTrainedModel):
    """Predict one extra token from the decoder's pre-mixer streams and next-token embedding."""

    def __init__(self, config: Qwen4ExpTextConfig, *, context: dict[str, Any] | None = None) -> None:
        """Construct the draft layer and its independently parameterized residual mixer."""
        self.cp = sequence_context(context)
        draft = deepcopy(config)
        draft.num_hidden_layers = 1
        draft.layer_types = ["indexed_attention"]
        draft.ple_layer_ids = []
        draft.rope_parameters["rope_theta"] = config.mtp["rope_theta"]
        draft._experts_implementation = "eager"  # pylint: disable=protected-access
        super().__init__(draft)
        width = config.hidden_size
        self.pre_fc_norm_hidden = Qwen4ExpTextRMSNorm(config.hc_count * width, eps=config.rms_norm_eps)
        self.pre_fc_norm_embedding = Qwen4ExpTextRMSNorm(width, eps=config.rms_norm_eps)
        self.fc_embedding = nn.Linear(width, width, bias=False)
        self.fc_hidden = nn.Linear(width, width, bias=False)
        self.layers = nn.ModuleList([Qwen4ExpTextDecoderLayer(draft, 0, context=context)])
        self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(draft, use_combine=False)
        self.rotary_emb = Qwen4ExpTextRotaryEmbedding(draft)
        self.post_init()

    def forward(
        self,
        hidden_states: torch.Tensor,
        next_embeddings: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply MTP fusion, QSA and MoE to teacher-forced input embeddings.

        Args:
            hidden_states: Input activations with features on the last dimension.
            next_embeddings: Teacher-forced embeddings of the next token.
            position_ids: Global text or multimodal rotary position indices.
            attention_mask: Padding or causal visibility mask.
        """
        if self.cp is not None:
            next_embeddings = local_slice(next_embeddings, self.cp)
        streams = self.pre_fc_norm_hidden(hidden_states).unflatten(-1, (-1, self.config.hidden_size))
        next_embeddings = self.fc_embedding(self.pre_fc_norm_embedding(next_embeddings))
        hidden_states = (self.fc_hidden(streams) + next_embeddings.unsqueeze(-2)).flatten(-2)
        rope = self.rotary_emb(hidden_states, position_ids)
        hidden_states = self.layers[0](hidden_states, position_embeddings=rope, attention_mask=attention_mask)
        output = self.hyper_connection_mixer(hidden_states)
        return output if self.cp is None else self.cp.gather_sequence(output)[0]


class Qwen4ExpForTraining(Qwen4ExpPreTrainedModel, GenerationMixin):
    """Train the directly composed parallel backbone and published MTP topology."""

    _keys_to_ignore_on_load_unexpected = None
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    accepts_loss_kwargs = False

    def __init__(self, config: Qwen4ExpConfig, *, context: dict[str, Any] | None = None) -> None:
        """Construct final components once using the job topology."""
        super().__init__(config)
        text = config.text_config
        self.model = Qwen4ExpModel(config, context=context)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        if text.mtp_num_hidden_layers != 1 or text.mtp_use_dedicated_embeddings:
            raise ValueError("Flash-Next training requires one MTP layer and shared embeddings")
        self.mtp = Qwen4ExpMultiTokenPrediction(text, context=context)
        self.post_init()

    @classmethod
    def from_config(cls, config: Qwen4ExpConfig, **kwargs: Any) -> "Qwen4ExpForTraining":
        """Construct the training topology through the HyperAutoModel custom-model interface.

        Args:
            config: Model architecture configuration.
        """
        return cls._from_config(config, **kwargs)

    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | dict[str, torch.Tensor] | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        output_router_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        mm_encoder_outputs: dict[str, BaseModelOutputWithPooling] | None = None,
        **kwargs: Any,
    ) -> Qwen4ExpCausalLMOutputWithPast | tuple:
        """Add the draft loss for full sequences with teacher-forced token IDs.

        Args:
            input_ids: Token IDs in global sequence order.
            attention_mask: Padding or causal visibility mask.
            position_ids: Global text or multimodal rotary position indices.
            cache: Optional inference cache; the training model rejects cached execution.
            inputs_embeds: Precomputed token embeddings.
            labels: Supervised token targets; -100 entries are ignored.
            pixel_values: Flattened image patches.
            pixel_values_videos: Flattened video patches.
            image_grid_thw: Temporal, height and width grid sizes for images.
            video_grid_thw: Temporal, height and width grid sizes for videos.
            mm_token_type_ids: Token modality identifiers.
            output_router_logits: Whether to return routing scores and compute auxiliary loss.
            logits_to_keep: Token positions for which logits are returned.
            mm_encoder_outputs: Previously encoded image or video features.
        """
        return_dict = kwargs.pop("return_dict", self.config.return_dict)
        output_router_logits = (
            self.config.text_config.output_router_logits if output_router_logits is None else output_router_logits
        )
        mtp_weight = getattr(self.config, "hp_mtp_loss_weight", 0.1)
        use_mtp = self._uses_mtp(labels, input_ids, cache, logits_to_keep, kwargs.get("use_cache"), mtp_weight)
        if use_mtp:
            kwargs["use_cache"] = False
            if position_ids is None:
                position_ids = self.model.compute_3d_position_ids(
                    input_ids,
                    None,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask,
                    mm_token_type_ids=mm_token_type_ids,
                )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            mm_encoder_outputs=mm_encoder_outputs,
            output_router_logits=output_router_logits,
            return_dict=True,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep))
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
            )
        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits,
                self.config.text_config.num_experts,
                self.config.text_config.num_experts_per_tok,
                attention_mask,
            )
            if labels is not None:
                loss = loss + self.config.text_config.router_aux_loss_coef * aux_loss.to(loss.device)
        if use_mtp:
            loss = loss + self._mtp_loss(
                input_ids, outputs.mtp_hidden_states, labels, attention_mask, position_ids, mtp_weight
            )
        result = Qwen4ExpCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            router_logits=outputs.router_logits,
        )
        return result if return_dict else result.to_tuple()

    def _mtp_loss(self, input_ids, hidden_states, labels, attention_mask, position_ids, mtp_weight):
        """Reduce the two-token-ahead draft cross entropy over valid targets."""
        draft_logits = self._draft_logits(input_ids, hidden_states, attention_mask, position_ids)
        targets = labels[:, 2:].reshape(-1)
        draft_sum = F.cross_entropy(
            draft_logits[:, :-2].reshape(-1, draft_logits.shape[-1]).float(),
            targets,
            ignore_index=-100,
            reduction="sum",
        )
        return mtp_weight * draft_sum / targets.ne(-100).sum().clamp_min(1)

    @staticmethod
    def _uses_mtp(labels, input_ids, cache, logits_to_keep, use_cache, mtp_weight):
        """Enable teacher-forced draft loss only for complete supervised sequences."""
        return (
            labels is not None
            and mtp_weight != 0
            and input_ids is not None
            and input_ids.shape[1] >= 3
            and cache is None
            and not use_cache
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
        )

    def _draft_logits(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | dict[str, torch.Tensor] | None,
        position_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        next_ids = F.pad(input_ids[:, 1:], (0, 1), value=0)
        next_embeddings = self.get_input_embeddings()(next_ids)
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(input_ids)
        text_positions = position_ids[0] if position_ids.ndim == 3 and position_ids.shape[0] == 4 else None
        if position_ids.ndim == 2:
            text_positions = position_ids
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        elif text_positions is not None:
            position_ids = position_ids[1:]
        elif position_ids.shape[0] == 1:
            text_positions = position_ids[0]
            position_ids = position_ids.expand(3, -1, -1)
        if isinstance(attention_mask, dict):
            mask = attention_mask["indexed_attention"]
        else:
            mask = create_causal_mask(
                self.mtp.config,
                next_embeddings,
                attention_mask,
                cache=None,
                position_ids=text_positions,
                allow_is_causal_skip=False,
            )
        return self.lm_head(self.mtp(hidden_states, next_embeddings, position_ids, mask))


register_checkpoint_mapping()
