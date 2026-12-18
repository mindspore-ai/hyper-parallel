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
"""Training-capable DeepSeek-V4.1 model implementation.

The decoder, vision tower and optional DSpark drafter share one model definition.
The online recipes select component families at construction. Graph and
validation plans can retain the source modules for explicit replacement.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import distributed as dist, nn
from torch.nn import functional
from transformers import PreTrainedModel
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4Experts,
    DeepseekV4ForCausalLM,
    DeepseekV4HyperConnection,
    DeepseekV4MLP,
    DeepseekV4PreTrainedModel,
    DeepseekV4RotaryEmbedding,
)

from hyper_parallel.components.checkpoint.load_groups import LoadReport
from hyper_parallel.components.losses.chunked_cross_entropy import ChunkedCausalLMOutput
from hyper_parallel.components.modules import (
    CausalLMHead,
    CompressedSparseAttention2,
    GroupedExperts,
    PipelinedMhc,
    RMSNorm,
    SharedExpert,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressed_sparse_attention2 import (
    CompressedSparseAttention2Module,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressed_sparse_attention2 import (
    SharedCompressedAttentionState as SharedAttentionState,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressed_sparse_attention2 import (
    _apply_v41_rope,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.compressor import CSA2Compressor
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence as SharedPackedSequence,
)
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.indexer import (
    CSA2Indexer,
)
from hyper_parallel.components.modules.common.rms_norm import RMSNormModule
from hyper_parallel.components.modules.common.spatial_merge_projector import SpatialMergeProjectorModule
from hyper_parallel.components.modules.engram import Engram, EngramModule
from hyper_parallel.components.modules.engram.host_engram_table import HostEngramTable
from hyper_parallel.components.modules.engram.host_state import HostEngramState
from hyper_parallel.components.modules.mhc import PipelinedMhcModule, pipelined_mhc_post
from hyper_parallel.components.modules.mhc.pipelined_mhc import (
    MegaShiftedPipelinedMhcModule,
)
from hyper_parallel.components.modules.mlp import SwiGLUMLPModule
from hyper_parallel.components.modules.module_family import (
    ModuleFamily, SelectorSpec, VariantRule, build_family, register_module_family,
)
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.modules.moe.moe_utils import router_sharding
from hyper_parallel.components.modules.moe.router import GateModule, MegaGateModule
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.models._transformers import HyperAutoModelForCausalLM
from hyper_parallel.models.deepseek_v41.checkpoint_mapping import load_hf_weights
from hyper_parallel.models.deepseek_v41.components.dspark_attention import DSparkDraftAttention
from hyper_parallel.models.deepseek_v41.components.vision_attention import (
    DeepseekV41VisionAttention,
    DeepseekV41VisionRMSNorm,
    _vision_cos_sin,
    deepseek_v41_vision_attention,
)
from hyper_parallel.models.deepseek_v41.configuration_deepseek_v41 import (
    DeepseekV41BuildOptions,
    build_config,
)
from hyper_parallel.models.deepseek_v41.data.image_processor import (
    ImageGrid, ImageLayout, image_geometry,
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
)
from hyper_parallel.models.external_state import get_model_external_state
from hyper_parallel.models.pipeline import PipelineAdapterSpec, PipelinePartition
from hyper_parallel.models.replacement import module_replacement

_FULL_MODEL_MODE = "full"
_VALIDATION_CROP_MODE = "validation_crop"


def _validate_full_image_inputs(
        input_ids: torch.Tensor, token_types: torch.Tensor | None, image_sequence_start: int,
) -> None:
    """Check that image destinations refer to the complete decoder sequence."""
    if token_types is None or token_types.shape != input_ids.shape or image_sequence_start:
        raise ValueError("A complete image layout requires matching full-sequence token types")


def _insert_image_rows(
        model: nn.Module, embeddings: torch.Tensor, features: list[torch.Tensor], layout: ImageLayout,
) -> torch.Tensor:
    """Assemble each complete image in token order before writing the batch."""
    if not features:
        return embeddings
    blocks = []
    for feature, (_, _, height, width) in zip(features, layout.grids, strict=True):
        # Reduce the broadcast gradient within each image before accumulating
        # into the shared marker, as in the original per-image assignment.
        newline = model.image_newline.to(embeddings.dtype).expand(height, 1, -1)
        rows = feature.to(embeddings.dtype).reshape(height, width, -1)
        body = torch.cat((rows, newline), dim=1).flatten(0, 1)
        blocks.extend((model.image_start.to(embeddings.dtype).unsqueeze(0), body,
                       model.image_end.to(embeddings.dtype).unsqueeze(0)))
    merged = embeddings.flatten(0, 1).index_copy(0, layout.positions, torch.cat(blocks))
    return merged.view_as(embeddings)


def _unpack_encoder_features(
        routed_records: list[tuple[Any, torch.Tensor]],
) -> tuple[list[tuple[int, int, int, int, torch.Tensor]], list[int]]:
    """Translate encoder routing records to model image spans and row offsets."""
    image_records = [
        (item.batch_index, item.decoder_token_start, *item.metadata["llm_hw"], feature)
        for item, feature in routed_records
    ]
    row_starts = [getattr(item, "feature_row_start", 0) for item, _ in routed_records]
    return image_records, row_starts


def _resolve_v41_model_mode(config: Any) -> str:
    """Resolve and validate the explicit full-versus-crop construction mode."""
    model_mode = getattr(config, "v41_model_mode", _FULL_MODEL_MODE)
    if model_mode not in {_FULL_MODEL_MODE, _VALIDATION_CROP_MODE}:
        raise ValueError(
            "v41_model_mode must be 'full' or 'validation_crop', "
            f"got {model_mode!r}"
        )
    return model_mode


def _initialize_embedding_shard_safe(module: nn.Embedding, std: float) -> None:
    """Initialize an embedding and clear its global padding row through DTensor."""
    nn.init.normal_(module.weight, mean=0.0, std=std)
    if module.padding_idx is None:
        return
    module.weight[module.padding_idx].zero_()


def _engram_config(config: Any, layer_id: int, assets: dict[str, Any]) -> SimpleNamespace:
    """Resolve the physical table size and Host update limits for this layer."""
    backend = getattr(config, "engram_storage_backend", "device")
    if backend not in ("device", "host"):
        raise ValueError("engram_storage_backend must be 'device' or 'host'")
    if getattr(config, "engram_host_lookup_impl", None) is not None:
        raise ValueError("Engram Host lookup implementation selection is unsupported")
    layer_index = assets["layer_ids"].index(layer_id)
    rows = int(assets["num_embeddings"][layer_index])
    padded_sizes = assets.get("padded_num_embeddings")
    if padded_sizes is None:
        multiple = int(getattr(config, "v41_engram_table_pad_multiple", 1))
        if multiple < 1:
            raise ValueError("Engram table padding multiple must be positive")
        padded = (rows + multiple - 1) // multiple * multiple
    else:
        padded = int(padded_sizes[layer_index])
    if padded < rows:
        raise ValueError("Engram padded table cannot be smaller than its hash address space")
    return SimpleNamespace(
        assets=assets, layer_id=layer_id, hidden_size=config.hidden_size, hc_mult=config.hc_mult,
        eps=config.rms_norm_eps, clamp_value=1.0e-6, padded_num_embeddings=padded,
        embedding_dim=int(assets["head_dim"]),
        engram_max_pending_entries=int(getattr(config, "engram_max_pending_entries", 1000000)),
        engram_max_sparse_rows_per_step=int(getattr(config, "engram_max_sparse_rows_per_step", 1000000)),
    )


class DeepseekV41Engram(EngramModule):
    """Source table for auxiliary plans that explicitly replace Engram."""

    def __init__(self, config: Any, layer_id: int, assets: dict[str, Any]) -> None:
        """Expose Host limits to legacy recipes that adopt an existing table."""
        settings = _engram_config(config, layer_id, assets)
        super().__init__(config=settings)
        self.engram_max_pending_entries = settings.engram_max_pending_entries
        self.engram_max_sparse_rows_per_step = settings.engram_max_sparse_rows_per_step


class DeepseekV41GateModule(GateModule):
    """Use the common routing and parallel logic with native V4.1 correction state."""

    def _init_router_training(self, source: Any, context: Mapping[str, Any] | None,
                              weight: nn.Parameter, module: nn.Module | None = None) -> None:
        """Supply the two modality bins before the common gate registers its rebuildable buffer."""
        if module is None:
            device = "cpu" if weight.is_meta else weight.device
            counts = torch.zeros(2, self.num_experts, dtype=torch.long, device=device)
            module = SimpleNamespace(tokens_per_expert=counts)
        super()._init_router_training(source, context, weight, module)
        self._initialize_correction_state(None, source.vision_enabled)
        self.bias.requires_grad_(False)
        if self.bias_vl is not None:
            self.bias_vl.requires_grad_(False)
        # Both biases have native checkpoint keys. Never synthesize them from the projection.
        self.source_has_correction_bias = True


class DeepseekV41MegaGateModule(MegaGateModule, DeepseekV41GateModule):
    """Combine the shared fused forward with V4.1 modality state."""


def deepseek_v41_gate(*, config: Any, context: Mapping[str, Any] | None = None,
                      megakernel: bool = False) -> GateModule:
    """Build the V4.1 router with separate text and image expert counts.

    Args:
        config: Decoder or drafter routing dimensions and training settings.
        context: Logical parallel topology and training options.
        megakernel: Select the fused implementation for the decoder.
    """
    settings = SimpleNamespace(
        hidden_size=config.hidden_size, num_experts=config.num_local_experts, top_k=config.num_experts_per_tok,
        scoring_func=config.scoring_func, routed_scaling_factor=config.routed_scaling_factor,
        initializer_range=getattr(config, "initializer_range", 0.02),
        vision_enabled=getattr(config, "v41_vision_enabled", False),
        moe_aux_loss_coeff=getattr(config, "router_aux_loss_coef", 0.0),
        moe_router_bias_update_rate=getattr(config, "router_bias_update_rate", 0.001),
        moe_router_force_load_balancing=getattr(config, "moe_router_force_load_balancing", False),
    )
    gate = build_family(deepseek_v41_gate, config=settings, context=context, megakernel=megakernel)
    # The model initializes local projections. Only the fused variant resets after materialization.
    gate._hp_reset_after_materialization = megakernel  # pylint: disable=protected-access
    return gate


register_module_family(ModuleFamily(
    name="deepseek_v41_gate", baseline=deepseek_v41_gate,
    variants={"local": f"{__name__}.DeepseekV41GateModule", "mega": f"{__name__}.DeepseekV41MegaGateModule"},
    default_variant="local", sharding=router_sharding,
    selector_specs={"megakernel": SelectorSpec(bool, False)},
    variant_rules=(VariantRule({"megakernel": True, "parallel": False}, "mega"),),
))


class DeepseekV41MoE(nn.Module):
    """Route text and image tokens to packed experts and add the shared expert."""

    def __init__(
            self, config: Any, *, context: Mapping[str, Any] | None, options: DeepseekV41BuildOptions | None,
    ) -> None:
        """Keep the two modality counters and the checkpoint's three shared projections."""
        super().__init__()
        self.is_hash = False
        self.gate = deepseek_v41_gate(
            config=config, context=context, megakernel=options is not None and options.use_mega_gate,
        )
        if options is None:
            self.experts = DeepseekV4Experts(config)
            self.shared_experts = SharedExpert(
                module=DeepseekV4MLP(config), context=context, preserve_source_layout=True,
                activation_dtype="float32", swiglu_limit=config.swiglu_limit,
            )
            return

        self.experts = GroupedExperts(
            config=GroupedExpertsConfig(
                num_experts=config.num_local_experts, hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size, num_layers=config.num_hidden_layers,
                top_k=config.num_experts_per_tok, swiglu_limit=config.swiglu_limit,
                routing_weight_mode="output", init_method_std=config.initializer_range,
            ),
            context=context, megakernel=options.use_mega_moe, dispatch_mode=options.expert_dispatch_mode,
        )
        self.shared_experts = SharedExpert(
            config=SimpleNamespace(
                hidden_size=config.hidden_size, intermediate_size=config.moe_intermediate_size,
                bias=False, return_bias_tuple=False, num_layers=config.num_hidden_layers,
                init_method_std=config.initializer_range,
            ),
            context=context, preserve_source_layout=True, activation_dtype="float32", swiglu_limit=config.swiglu_limit,
        )
        # V4.1 initializes all three projections in the model, without Megatron down-projection scaling.
        self.shared_experts._hp_reset_after_materialization = False  # pylint: disable=protected-access

    def forward(
            self,
            hidden_states: torch.Tensor,
            input_ids: torch.Tensor | None = None,
            image_mask: torch.Tensor | None = None,
            router_token_mask: torch.Tensor | None = None,
            router_sequence_ids: torch.Tensor | None = None,
            router_num_sequences: int | None = None,
    ) -> torch.Tensor:
        """Run V4.1 text/image routing with optional auxiliary token masking.

        Args:
            hidden_states: Token representations entering the experts.
            input_ids: Reserved for expert-parallel replacements.
            image_mask: Select the visual correction bias for image tokens.
            router_token_mask: Tokens included in load statistics.
            router_sequence_ids: Packed sequence membership for each token.
            router_num_sequences: Number of sequences in the packed batch.
        """
        del input_ids
        batch_size, sequence_length, hidden_size = hidden_states.shape
        _, weights, indices = self.gate(
            hidden_states, image_mask=image_mask, token_mask=router_token_mask,
            sequence_ids=router_sequence_ids, num_sequences=router_num_sequences,
        )
        routed = self.experts(hidden_states.view(-1, hidden_size), indices, weights)
        return routed.view(batch_size, sequence_length, hidden_size) + self.shared_experts(hidden_states)


class DeepseekV41Compressor(CSA2Compressor):
    """Construct the model compressor with the CSA2 rotary convention."""

    def __init__(self, config: Any, compress_ratio: int) -> None:
        """Retain the original model construction API."""
        super().__init__(config, compress_ratio, apply_rope=_apply_v41_rope)


class DeepseekV41Indexer(CSA2Indexer):
    """Construct the model's canonical reference Indexer."""

    def __init__(self, config: Any, compress_ratio: int, layer_idx: int) -> None:
        """Create the released Full/Reindex projection tree."""
        super().__init__(config=config, compress_ratio=compress_ratio, layer_idx=layer_idx, apply_rope=_apply_v41_rope)


class DeepseekV41Attention(CompressedSparseAttention2Module):
    """Construct canonical reference attention before family selection."""

    def __init__(self, config: Any, layer_idx: int) -> None:
        """Create CSA2 parameters with the original initialization order."""
        super().__init__(config=config, layer_idx=layer_idx)


class DeepseekV41PipelinedHyperConnection(PipelinedMhcModule):
    """Adopt the HF coefficient state without changing its initialization order."""

    def __init__(self, module: nn.Module) -> None:
        """Retain source parameters and training mode."""
        super().__init__(module=module)
        self.train(module.training)


@module_replacement
class DeepseekV41HyperMegaMhc(MegaShiftedPipelinedMhcModule):
    """Select the shared CPU reference for hardware-free shifted-boundary validation."""

    def _advance_local(self, previous_output: torch.Tensor, residual: torch.Tensor,
                       *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if residual.device.type == "cpu":
            # Skip the NPU-only Mega override and run the inherited reference implementation.
            return super(MegaShiftedPipelinedMhcModule, self)._advance_local(previous_output, residual, *inputs)
        return super()._advance_local(previous_output, residual, *inputs)


def _initialize_v41_owned_module(module: nn.Module, std: float) -> None:
    """Preserve special initialization after V4.1 changes the HF source type."""
    if isinstance(module, EngramModule):
        module.q_weight.fill_(1.0)
        module.k_weight.fill_(1.0)
    elif isinstance(module, DeepseekV41MegaGateModule):
        module.tokens_per_expert.zero_()
    elif isinstance(module, DeepseekV41GateModule):
        nn.init.normal_(module.weight, mean=0.0, std=std)
        module.tokens_per_expert.zero_()
        module.bias.zero_()
        if module.bias_vl is not None:
            module.bias_vl.zero_()
    elif isinstance(module, RMSNormModule):
        module.reset_parameters()
    elif isinstance(module, CompressedSparseAttention2Module):
        module.sinks.zero_()
    elif isinstance(module, DSparkMhc):
        # The draft head initializes each stage with a dedicated seed after sharding.
        return
    elif isinstance(module, PipelinedMhcModule):
        nn.init.normal_(module.fn, mean=0.0, std=std)
        module.base.zero_()
        module.scale.fill_(1.0)
    elif isinstance(module, DeepseekV41DSpark):
        module.init_weights(std)


def _hc_pre(hidden_states: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Collapse the parallel residual streams."""
    return (pre_mix.unsqueeze(-1) * hidden_states.float()).sum(dim=2).to(hidden_states.dtype)


def _hc_post(
        sublayer_output: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
) -> torch.Tensor:
    """Expand a sublayer result through the reusable high-performance path."""
    return pipelined_mhc_post(sublayer_output, residual, post, comb)


def _identity_residual_mix(reference: torch.Tensor) -> torch.Tensor:
    """Build a batch-broadcast identity mapping for shifted mHC state."""
    num_stream = reference.shape[-1]
    identity = torch.eye(num_stream, dtype=reference.dtype, device=reference.device)
    view_shape = (1,) * (reference.ndim - 1) + (num_stream, num_stream)
    return identity.view(view_shape).expand(*reference.shape[:-1], num_stream, num_stream)


def _uses_shifted_mhc(layer: nn.Module) -> bool:
    """Validate and report whether both layer boundaries use the shifted protocol."""
    attention_shifted = callable(getattr(layer.attn_hc, "advance", None))
    ffn_shifted = callable(getattr(layer.ffn_hc, "advance", None))
    if attention_shifted != ffn_shifted:
        raise RuntimeError("attention and FFN mHC replacements must use the same protocol")
    return attention_shifted


def _v41_shifted_decoder_layer_forward(
        layer: nn.Module,
        hidden_states: torch.Tensor,
        *,
        pre_mix: torch.Tensor,
        input_ids: torch.LongTensor,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        position_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None,
        shared_attention_state: SharedAttentionState,
        segment_starts: torch.Tensor | None,
        engram_token_mask: torch.Tensor | None,
        image_mask: torch.Tensor | None,
        previous_output: torch.Tensor | None,
        previous_post_mix: torch.Tensor | None,
        previous_residual_mix: torch.Tensor | None,
        router_token_mask: torch.Tensor | None,
        router_sequence_ids: torch.Tensor | None,
        router_num_sequences: int | None,
        **kwargs: Any,
) -> tuple[torch.Tensor, ...]:
    """Run the shifted-mHC decoder path after protocol selection."""
    if previous_output is None or previous_post_mix is None or previous_residual_mix is None:
        raise ValueError("shifted mHC decoder state is incomplete")
    if hasattr(layer, "engram"):
        hidden_states = _hc_post(
            previous_output,
            hidden_states,
            previous_post_mix,
            previous_residual_mix,
        )
        hidden_states = layer.engram(
            hidden_states,
            input_ids,
            segment_starts,
            token_mask=engram_token_mask,
        )
        previous_output = torch.zeros_like(previous_output)
        previous_post_mix = torch.zeros_like(previous_post_mix)
        previous_residual_mix = _identity_residual_mix(pre_mix)

    residual, attention_pre, attention_post, attention_comb, attention_input = layer.attn_hc.advance(
        previous_output,
        hidden_states,
        pre_mix,
        previous_post_mix,
        previous_residual_mix,
        layer.input_layernorm.weight,
    )
    attention_output, _ = layer.self_attn(
        attention_input,
        position_embeddings=position_embeddings,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=None,
        shared_attention_state=shared_attention_state,
        **kwargs,
    )
    residual, ffn_pre, ffn_post, ffn_comb, ffn_input = layer.ffn_hc.advance(
        attention_output,
        residual,
        attention_pre,
        attention_post,
        attention_comb,
        layer.post_attention_layernorm.weight,
    )
    ffn_output = layer.mlp(
        ffn_input,
        input_ids=input_ids,
        image_mask=image_mask,
        router_token_mask=router_token_mask,
        router_sequence_ids=router_sequence_ids,
        router_num_sequences=router_num_sequences,
    )
    return ffn_output, residual, ffn_pre, ffn_post, ffn_comb


def _build_mhc(
        config: Any, context: Mapping[str, Any] | None, options: DeepseekV41BuildOptions | None,
) -> nn.Module:
    """Build a shifted mixer or retain the reference coefficients for source-based plans."""
    if options is None:
        return DeepseekV41PipelinedHyperConnection(DeepseekV4HyperConnection(config))
    return PipelinedMhc(
        config=SimpleNamespace(
            num_stream=config.hc_mult, hidden_size=config.hidden_size, sinkhorn_iters=config.hc_sinkhorn_iters,
            hc_eps=config.hc_eps, norm_eps=config.rms_norm_eps, use_gamma=False,
            init_scale=1.0, init_method_std=config.initializer_range,
        ),
        context=context, shifted=True, megakernel=options.use_mega_mhc,
    )


class DeepseekV41DecoderLayer(GradientCheckpointingLayer):
    """One V4.1 layer with optional Engram, shared KV attention and a routed FFN."""

    def __init__(
            self, config: Any, layer_idx: int, *, context: Mapping[str, Any] | None,
            options: DeepseekV41BuildOptions | None, engram_assets: dict[str, Any] | None = None,
    ) -> None:
        """Create only the submodules used by this layer."""
        super().__init__()
        self.layer_idx = layer_idx
        if options is None:
            self.self_attn = DeepseekV41Attention(config, layer_idx)
        else:
            self.self_attn = CompressedSparseAttention2(
                config=config, layer_idx=layer_idx, context=context,
            )
        self.mlp = DeepseekV41MoE(config, context=context, options=options)
        self.input_layernorm = RMSNorm(hidden_size=config.hidden_size, eps=config.rms_norm_eps, context=context)
        self.post_attention_layernorm = RMSNorm(
            hidden_size=config.hidden_size, eps=config.rms_norm_eps, context=context,
        )
        self.attn_hc = _build_mhc(config, context, options)
        self.ffn_hc = _build_mhc(config, context, options)
        if engram_assets is not None:
            if options is None:
                self.engram = DeepseekV41Engram(config, layer_idx, engram_assets)
            else:
                self.engram = Engram(
                    config=_engram_config(config, layer_idx, engram_assets), context=context,
                    engram_storage_backend=getattr(config, "engram_storage_backend", "device"),
                )

    def forward(
            self,
            hidden_states: torch.Tensor,
            *,
            pre_mix: torch.Tensor,
            input_ids: torch.LongTensor,
            position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
            position_ids: torch.LongTensor,
            attention_mask: torch.Tensor | None,
            shared_attention_state: SharedAttentionState,
            segment_starts: torch.Tensor | None,
            engram_token_mask: torch.Tensor | None = None,
            image_mask: torch.Tensor | None = None,
            previous_output: torch.Tensor | None = None,
            previous_post_mix: torch.Tensor | None = None,
            previous_residual_mix: torch.Tensor | None = None,
            router_token_mask: torch.Tensor | None = None,
            router_sequence_ids: torch.Tensor | None = None,
            router_num_sequences: int | None = None,
            **kwargs: Any,
    ) -> tuple[torch.Tensor, ...]:
        """Run one V4.1 block while preserving the decoder module call boundary.

        Args:
            hidden_states: Residual streams from the preceding layer.
            pre_mix: Coefficients for collapsing the current streams.
            input_ids: Token IDs for Engram and the FFN.
            position_embeddings: Rotary tables keyed by attention type.
            position_ids: Token positions in each sequence.
            attention_mask: Mask for the attention window.
            shared_attention_state: Cache of compressed keys, values and indices shared across layers.
            segment_starts: First token of each packed segment.
            engram_token_mask: Tokens eligible for Engram updates.
            image_mask: Positions belonging to the image modality.
            previous_output: Deferred FFN output for shifted mHC.
            previous_post_mix: Deferred output mixing coefficients.
            previous_residual_mix: Deferred residual mixing matrix.
            router_token_mask: Positions counted towards router balance.
            router_sequence_ids: Sequence membership of routed tokens.
            router_num_sequences: Sequence count for routing statistics.
            **kwargs: Additional attention inputs.
        """
        if _uses_shifted_mhc(self):
            return _v41_shifted_decoder_layer_forward(
                self,
                hidden_states,
                pre_mix=pre_mix,
                input_ids=input_ids,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                attention_mask=attention_mask,
                shared_attention_state=shared_attention_state,
                segment_starts=segment_starts,
                engram_token_mask=engram_token_mask,
                image_mask=image_mask,
                previous_output=previous_output,
                previous_post_mix=previous_post_mix,
                previous_residual_mix=previous_residual_mix,
                router_token_mask=router_token_mask,
                router_sequence_ids=router_sequence_ids,
                router_num_sequences=router_num_sequences,
                **kwargs,
            )

        if hasattr(self, "engram"):
            hidden_states = self.engram(
                hidden_states,
                input_ids,
                segment_starts,
                token_mask=engram_token_mask,
            )
        residual = hidden_states
        attention_pre, attention_post, attention_comb = self.attn_hc(hidden_states)
        attention_input = self.input_layernorm(_hc_pre(hidden_states, pre_mix))
        attention_output, _ = self.self_attn(
            attention_input,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=None,
            shared_attention_state=shared_attention_state,
            **kwargs,
        )
        hidden_states = _hc_post(attention_output, residual, attention_post, attention_comb)

        residual = hidden_states
        ffn_pre, ffn_post, ffn_comb = self.ffn_hc(hidden_states)
        ffn_input = self.post_attention_layernorm(_hc_pre(hidden_states, attention_pre))
        ffn_output = self.mlp(
            ffn_input, input_ids=input_ids, image_mask=image_mask, router_token_mask=router_token_mask,
            router_sequence_ids=router_sequence_ids, router_num_sequences=router_num_sequences,
        )
        hidden_states = _hc_post(ffn_output, residual, ffn_post, ffn_comb)
        return hidden_states, ffn_pre


class DeepseekV41VisionPatchEmbed(nn.Module):
    """Project flattened RGB patches into the vision hidden space."""

    def __init__(self, patch_size: int, hidden_size: int) -> None:
        """Create the released linear patch projection."""
        super().__init__()
        self.proj = nn.Linear(3 * patch_size ** 2, hidden_size)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Embed ``[patches, 3, patch, patch]`` RGB patches.

        Args:
            patches: Channel-first RGB crops from one image.
        """
        if patches.ndim != 4 or patches.shape[1] != 3:
            raise ValueError(f"pixel patches must have shape [N, 3, P, P], got {tuple(patches.shape)}")
        return self.proj(patches.flatten(1).to(self.proj.weight.dtype))


class DeepseekV41VisionBlock(nn.Module):
    """One pre-normalized full-attention vision Transformer block."""

    def __init__(self, hidden_size: int, num_attention_heads: int, intermediate_size: int,
                 *, layer_idx: int | None = None) -> None:
        """Create a released V4.1 vision block."""
        super().__init__()
        self.norm1 = DeepseekV41VisionRMSNorm(hidden_size=hidden_size, eps=1e-6)
        if layer_idx is None:
            self.attn = DeepseekV41VisionAttention(hidden_size, num_attention_heads)
        else:
            self.attn = deepseek_v41_vision_attention(
                hidden_size=hidden_size, num_attention_heads=num_attention_heads,
                module_fqn=f"model.vision.blocks.{layer_idx}.attn",
            )
        self.norm2 = DeepseekV41VisionRMSNorm(hidden_size=hidden_size, eps=1e-6)
        self.mlp = SwiGLUMLPModule(config=SimpleNamespace(
            hidden_size=hidden_size, intermediate_size=intermediate_size, bias=False))

    def forward(
            self,
            hidden_states: torch.Tensor,
            cosine: torch.Tensor,
            sine: torch.Tensor,
    ) -> torch.Tensor:
        """Apply attention then MLP residual updates.

        Args:
            hidden_states: Image patches in raster order.
            cosine: Two-dimensional rotary cosine values.
            sine: Two-dimensional rotary sine values.
        """
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cosine, sine)
        return hidden_states + self.mlp(self.norm2(hidden_states))


class DeepseekV41VisionTower(nn.Module):
    """DeepSeek V4.1 ViT over one independently processed image grid."""

    def __init__(self, config: Any, *, direct: bool = False) -> None:
        """Create the configured vision tower from V4.1 extension fields."""
        super().__init__()
        # Let the model-owned checkpoint policy discover every vision block.
        self.gradient_checkpointing = False
        self.hidden_size = int(config.v41_vision_hidden_size)
        self.patch_size = int(config.v41_vision_patch_size)
        self.num_attention_heads = int(config.v41_vision_num_attention_heads)
        self.rope_theta = float(config.v41_vision_rope_theta)
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("V4.1 vision hidden_size must be divisible by its attention head count")
        self.rope_dim = self.hidden_size // self.num_attention_heads // 2
        if self.rope_dim <= 0 or self.rope_dim % 2:
            raise ValueError("V4.1 vision RoPE dimension must be a positive even number")
        self.patch_embed = DeepseekV41VisionPatchEmbed(self.patch_size, self.hidden_size)
        self.blocks = nn.ModuleList([
            DeepseekV41VisionBlock(
                self.hidden_size,
                self.num_attention_heads,
                int(config.v41_vision_intermediate_size),
                layer_idx=index if direct else None,
            )
            for index in range(int(config.v41_vision_num_hidden_layers))
        ])
        self.norm = DeepseekV41VisionRMSNorm(hidden_size=self.hidden_size, eps=1e-6)

    def forward(self, patches: torch.Tensor, grid_height: int, grid_width: int) -> torch.Tensor:
        """Encode one image's raster-order ViT patches.

        Args:
            patches: Normalized RGB patches in raster order.
            grid_height: Number of ViT patch rows.
            grid_width: Number of ViT patch columns.

        Returns:
            Vision features with one row per input patch.
        """
        expected_patches = grid_height * grid_width
        if expected_patches <= 0 or patches.shape[0] != expected_patches:
            raise ValueError(
                "vision patch count must equal grid_height * grid_width; "
                f"got patches={patches.shape[0]}, grid=({grid_height}, {grid_width})"
            )
        hidden_states = self.patch_embed(patches)
        cosine, sine = _vision_cos_sin(grid_height, grid_width, self.rope_dim, self.rope_theta, hidden_states.device)
        for block in self.blocks:
            hidden_states = block(hidden_states, cosine, sine)
        return self.norm(hidden_states)


class DeepseekV41VisionAligner(SpatialMergeProjectorModule):
    """Pixel-unshuffle 3x3 (or configured) ViT features into LLM hidden rows."""

    def __init__(self, config: Any) -> None:
        """Create the released two-layer aligner."""
        super().__init__(config=SimpleNamespace(
            input_size=int(config.v41_vision_hidden_size), hidden_size=int(config.hidden_size),
            output_size=int(config.hidden_size), downsample_ratio=int(config.v41_vision_downsample_ratio), bias=True,
        ))


class _MPipeVision(nn.Module):
    """Run the ordinary per-image ViT and aligner on an MPipe owner."""

    def __init__(self, vision: nn.Module, aligner: nn.Module, hidden_size: int) -> None:
        super().__init__()
        self.vision = vision
        self.aligner = aligner
        self.hidden_size = hidden_size

    @staticmethod
    def take_inputs(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack variable image geometry as one tensor alongside the owner pixels.

        Args:
            batch: Owner's model inputs. Pixels are consumed by the preprocess.
        """
        pixels = batch.pop("pixel_values", None)
        if pixels is None:
            if batch.get("image_vit_grid_hw") is not None:
                raise ValueError("MPipe image geometry requires owner pixel_values")
            # Nonempty wire tensors allow text-only and image micros on the same HCCL group.
            ids = batch["input_ids"]
            return ids.new_zeros(1, dtype=torch.float32), ids.new_zeros((1, 7))
        if batch.get("token_types") is None:
            raise ValueError("MPipe images require token_types")
        offsets = batch["image_patch_offsets"].reshape(-1)
        geometry = torch.cat((offsets[1:, None], batch["image_vit_grid_hw"], batch["image_llm_grid_hw"],
                              batch["image_batch_indices"].reshape(-1, 1), batch["image_token_starts"].reshape(-1, 1)),
                             dim=1)
        if pixels.ndim != 4 or geometry.shape[0] == 0 or int(offsets[0]) != 0 or int(offsets[-1]) != pixels.shape[0]:
            raise ValueError("MPipe pixel_values and image_patch_offsets disagree")
        return pixels, geometry

    def forward(self, pixels: torch.Tensor, geometry: torch.Tensor) -> torch.Tensor:
        """Encode each image independently and concatenate its LLM-width feature rows.

        Args:
            pixels: Owner-local patches or the text-only placeholder.
            geometry: Offsets, image grids and token spans packed by take_inputs.
        """
        if pixels.ndim == 1:
            return pixels.new_zeros(1, self.hidden_size)
        offsets = torch.cat((geometry.new_zeros(1), geometry[:, 0]))
        grids, _ = image_geometry(pixels, offsets, geometry[:, 1:3], geometry[:, 3:5], geometry[:, 5], geometry[:, 6])
        features = DeepseekV41Model._encode_image_features(self, pixels, grids)  # pylint: disable=protected-access
        return torch.cat(features)


def _merge_mpipe_features(backbone, embeddings, features, token_types, image_grid, indices, starts, sequence_start):
    if image_grid is None:
        return embeddings
    sizes = image_grid.tolist()
    rows = features.split([height * width for height, width in sizes])
    records = [(index, start, height, width, feature) for index, start, (height, width), feature in
               zip(indices.tolist(), starts.tolist(), sizes, rows, strict=True)]
    # pylint: disable-next=protected-access
    return backbone._merge_image_embeddings(embeddings, token_types, records, sequence_start)


class DeepseekV41Model(DeepseekV4PreTrainedModel):
    """Depth-configurable V4.1 backbone with optional native vision support."""

    _no_split_modules = ["DeepseekV41DecoderLayer"]
    _can_record_outputs = {**DeepseekV4PreTrainedModel._can_record_outputs, "hidden_states": DeepseekV41DecoderLayer}

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        """Inspect the native module that owns the reused HF expert layers."""
        return DeepseekV4PreTrainedModel._can_set_experts_implementation()

    def __init__(
        self, config: Any, *, context: Mapping[str, Any] | None = None,
        options: DeepseekV41BuildOptions | None = None,
    ) -> None:
        """Create the configured backbone and attach active V4.1 modules."""
        super().__init__(config)
        self.model_mode = _resolve_v41_model_mode(config)
        if config.num_hidden_layers < 1:
            raise ValueError("DeepseekV41Model requires at least one decoder layer")
        if len(config.v41_compress_ratios) != config.num_hidden_layers:
            raise ValueError(
                "v41_compress_ratios must contain one entry per decoder layer, "
                f"got {len(config.v41_compress_ratios)} for {config.num_hidden_layers} layers"
            )
        shared_layer_count = sum(
            ratio > 0 and layer_idx not in config.v41_kv_source_layer_ids
            for layer_idx, ratio in enumerate(config.v41_compress_ratios)
        )
        config.num_kv_shared_layers = max(
            int(getattr(config, "num_kv_shared_layers", 0)),
            shared_layer_count,
        )
        assets_path = Path(config.v41_engram_assets_path)
        with assets_path.open("r", encoding="utf-8") as assets_file:
            assets = json.load(assets_file)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        engram_layers = set(getattr(config, "v41_engram_layer_ids", assets["layer_ids"]))
        self.layers = nn.ModuleList(
            DeepseekV41DecoderLayer(
                config, layer_idx, context=context, options=options,
                engram_assets=assets if layer_idx in engram_layers else None,
            )
            for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(hidden_size=config.hidden_size, eps=config.rms_norm_eps, context=context)
        self.rotary_emb = DeepseekV4RotaryEmbedding(config)
        self.vision = None
        self.aligner = None
        if bool(getattr(config, "v41_vision_enabled", False)):
            self.vision = DeepseekV41VisionTower(config, direct=options is not None)
            self.aligner = DeepseekV41VisionAligner(config)
            self.image_start = nn.Parameter(torch.empty(config.hidden_size))
            self.image_end = nn.Parameter(torch.empty(config.hidden_size))
            self.image_newline = nn.Parameter(torch.empty(config.hidden_size))
        self.gradient_checkpointing = False
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize backbone state after FSDP has established local shards."""
        if isinstance(module, HostEngramTable):
            return
        if isinstance(module, nn.Embedding):
            _initialize_embedding_shard_safe(module, self.config.initializer_range)
            return
        super()._init_weights(module)
        _initialize_v41_owned_module(module, self.config.initializer_range)
        if isinstance(module, DeepseekV41Model) and module.vision is not None:
            nn.init.normal_(module.image_start, mean=0.0, std=self.config.initializer_range)
            nn.init.normal_(module.image_end, mean=0.0, std=self.config.initializer_range)
            nn.init.normal_(module.image_newline, mean=0.0, std=self.config.initializer_range)

    def _encode_image_features(
            self, pixel_values: torch.Tensor, grids: tuple[ImageGrid, ...],
    ) -> list[torch.Tensor]:
        """Keep attention independent for each grid and preserve image order."""
        if self.vision is None or self.aligner is None:
            raise ValueError("received image inputs but V4.1 vision is disabled")
        ratio = self.aligner.downsample_ratio
        features = []
        offset = 0
        for height, width, rows, cols in grids:
            if (rows, cols) != ((height + ratio - 1) // ratio, (width + ratio - 1) // ratio):
                raise ValueError("Image token grid does not match the aligner downsample ratio")
            end = offset + height * width
            encoded = self.vision(pixel_values[offset:end], height, width)
            features.append(self.aligner(encoded, height, width))
            offset = end
        return features

    def _merge_image_embeddings(
            self,
            input_embeddings: torch.Tensor,
            token_types: torch.Tensor,
            image_records: list[tuple[int, int, int, int, torch.Tensor]],
            image_sequence_start: int,
            feature_row_starts: list[int] | None = None,
    ) -> torch.Tensor:
        """Insert full or contiguous partial image records into local CP token spans."""
        merged = input_embeddings.clone()
        local_end = image_sequence_start + merged.shape[1]
        image_anchors = []
        for image_index, (batch_index, token_start, llm_height, llm_width, image_features) in enumerate(image_records):
            if not 0 <= batch_index < merged.shape[0]:
                raise ValueError(f"image_batch_indices[{image_index}] is outside the batch")

            span_length = llm_height * (llm_width + 1) + 2
            token_end = token_start + span_length
            if token_start < 0:
                raise ValueError(f"image token span {image_index} has a negative start")

            intersection_start = max(token_start, image_sequence_start)
            intersection_end = min(token_end, local_end)
            if intersection_start < intersection_end:
                local_start = intersection_start - image_sequence_start
                local_stop = intersection_end - image_sequence_start
                feature_start = intersection_start - token_start
                feature_stop = intersection_end - token_start
                expected_types = torch.tensor(
                    [IMAGE_START] + ([IMAGE] * llm_width + [IMAGE_NEW_LINE]) * llm_height + [IMAGE_END],
                    device=token_types.device,
                    dtype=token_types.dtype,
                )
                local_types = token_types[batch_index, local_start:local_stop]
                if not torch.equal(local_types, expected_types[feature_start:feature_stop]):
                    raise ValueError(f"image token_types do not match V4.1 grid layout for image {image_index}")

                local_span = merged[batch_index, local_start:local_stop]
                local_span[local_types == IMAGE_START] = self.image_start.to(merged.dtype)
                local_span[local_types == IMAGE_END] = self.image_end.to(merged.dtype)
                local_span[local_types == IMAGE_NEW_LINE] = self.image_newline.to(merged.dtype)
                image_offsets = torch.arange(feature_start, feature_stop, device=token_types.device)
                image_offsets = image_offsets[local_types == IMAGE]
                feature_indices = image_offsets - 1 - (image_offsets - 1) // (llm_width + 1)
                row_start = 0 if feature_row_starts is None else feature_row_starts[image_index]
                if row_start == 0 and image_features.shape[0] == llm_height * llm_width:
                    local_span[local_types == IMAGE] = image_features[feature_indices].to(merged.dtype)
                else:
                    selected = (feature_indices >= row_start) & (feature_indices < row_start + image_features.shape[0])
                    positions = torch.nonzero(local_types == IMAGE, as_tuple=False).flatten()[selected]
                    local_span[positions] = image_features[feature_indices[selected] - row_start].to(merged.dtype)
            # Keep every vision parameter in the graph even when this CP rank
            # owns none of an image's token types.
            image_grad_anchor = (
                image_features.sum() + self.image_start.sum() + self.image_end.sum() + self.image_newline.sum()
            )
            image_anchors.append(image_grad_anchor.to(merged.dtype) * 0.0)
        if image_anchors:
            merged = merged + torch.stack(image_anchors).sum()
        return merged

    def _collect_image_records(
            self,
            token_types: torch.LongTensor | None,
            pixel_values: torch.Tensor | None,
            image_patch_offsets: torch.LongTensor | None,
            image_vit_grid_hw: torch.LongTensor | None,
            image_llm_grid_hw: torch.LongTensor | None,
            image_batch_indices: torch.LongTensor | None,
            image_token_starts: torch.LongTensor | None,
    ) -> list[tuple[int, int, int, int, torch.Tensor]]:
        """Validate the V4.1 image metadata bundle and encode image features."""
        image_inputs = (
            pixel_values,
            image_patch_offsets,
            image_vit_grid_hw,
            image_llm_grid_hw,
            image_batch_indices,
            image_token_starts,
        )
        if not any(value is not None for value in image_inputs):
            return []
        if token_types is None:
            raise ValueError("token_types are required with V4.1 image inputs")
        grids, coordinates = image_geometry(*image_inputs)
        features = self._encode_image_features(pixel_values, grids)
        return [(row, start, height, width, feature)
                for (row, start), (_, _, height, width), feature in zip(coordinates, grids, features, strict=True)]

    @staticmethod
    def _build_segment_start_mask(
            packed_sequence: Any | None,
            input_ids: torch.LongTensor,
    ) -> torch.Tensor | None:
        """Derive the packed-sequence segment-start mask for the local shard."""
        if packed_sequence is None:
            return None
        if not isinstance(packed_sequence, SharedPackedSequence):
            raise TypeError(
                "packed_seq_params must be SharedCompressedPackedSequence, "
                f"got {type(packed_sequence).__name__}"
            )
        return packed_sequence.segment_start_mask(input_ids.device).expand_as(input_ids)

    def _prepare_image_embeddings(
            self, *, input_ids: torch.LongTensor, inputs_embeds: torch.FloatTensor | None,
            token_types: torch.LongTensor | None, image_inputs: dict[str, Any],
            image_sequence_start: int, encoder_parallel_plan: Any | None,
            encoder_parallel_inputs: Any | None = None,
            image_layout: ImageLayout | None = None,
    ) -> torch.Tensor:
        """Encode images and merge only records owned by this decoder rank."""
        if image_layout is not None and encoder_parallel_plan is None:
            _validate_full_image_inputs(input_ids, token_types, image_sequence_start)
            features = self._encode_image_features(image_inputs["pixel_values"], image_layout.grids)
            embeddings = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
            if embeddings.shape[:2] != input_ids.shape:
                raise ValueError("A complete image layout requires unsharded decoder embeddings")
            return _insert_image_rows(self, embeddings, features, image_layout)
        feature_row_starts = None
        if encoder_parallel_plan is None:
            image_records = self._collect_image_records(
                token_types, image_inputs["pixel_values"], image_inputs["image_patch_offsets"],
                image_inputs["image_vit_grid_hw"], image_inputs["image_llm_grid_hw"],
                image_inputs["image_batch_indices"], image_inputs["image_token_starts"],
            )
            vision_grad_anchor = None
        else:
            routed_records, vision_grad_anchor = encoder_parallel_plan.encode_and_route(
                image_inputs if encoder_parallel_inputs is None else encoder_parallel_inputs,
            )
            image_records, feature_row_starts = _unpack_encoder_features(routed_records)
        if token_types is not None and token_types.shape != input_ids.shape:
            raise ValueError("token_types must have the same shape as input_ids")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        merge_token_types = token_types
        merge_start = image_sequence_start
        if encoder_parallel_plan is not None:
            encoder_parallel_plan.decoder_layout.validate_hidden(inputs_embeds)
            if image_records:
                merge_token_types = encoder_parallel_plan.decoder_layout.localize(token_types)
                merge_start = encoder_parallel_plan.decoder_layout.global_start
        elif token_types is not None and inputs_embeds.shape[1] != token_types.shape[1]:
            # TP sequence parallelism has already reduced the embedding rows,
            # while token_types still describes the complete CP-local input.
            cp_length = token_types.shape[1]
            local_length = inputs_embeds.shape[1]
            local_offset = image_sequence_start % cp_length
            if local_offset + local_length > cp_length:
                raise ValueError("image sequence interval exceeds CP-local token types")
            merge_token_types = token_types[:, local_offset:local_offset + local_length]
        if image_records:
            inputs_embeds = self._merge_image_embeddings(
                inputs_embeds, merge_token_types, image_records, merge_start,
                feature_row_starts=feature_row_starts,
            )
        if encoder_parallel_plan is not None and encoder_parallel_plan.active:
            anchor = (vision_grad_anchor + self.image_start.sum() + self.image_end.sum()
                      + self.image_newline.sum())
            inputs_embeds = inputs_embeds + anchor.to(inputs_embeds.dtype) * 0.0
        return inputs_embeds

    def _prepare_decoder_inputs(self, input_ids, inputs_embeds, position_ids, kwargs):
        """Prepare rotary and packed-sequence metadata for the local decoder layers."""
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        position_embeddings = {
            "main": self.rotary_emb(inputs_embeds, position_ids=position_ids, layer_type="main"),
            "compress": self.rotary_emb(inputs_embeds, position_ids=position_ids, layer_type="compress"),
        }
        packed_sequence = kwargs.get("packed_seq_params")
        if packed_sequence is not None:
            if not isinstance(packed_sequence, SharedPackedSequence):
                raise TypeError("packed_seq_params must be SharedCompressedPackedSequence")
            packed_sequence = packed_sequence.prepare(input_ids.device, tuple(self.config.v41_compress_ratios))
            kwargs["packed_seq_params"] = packed_sequence

            sequence_ids, sequence_capacity = packed_sequence.router_metadata(input_ids.device)
            kwargs["router_sequence_ids"] = sequence_ids
            kwargs["router_num_sequences"] = sequence_capacity
        segment_start_mask = self._build_segment_start_mask(packed_sequence, input_ids)
        return position_ids, position_embeddings, segment_start_mask

    def _run_decoder_layers(
            self,
            hidden_states: torch.Tensor,
            pre_mix: torch.Tensor,
            *,
            input_ids: torch.LongTensor,
            position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
            position_ids: torch.LongTensor,
            attention_mask: torch.Tensor | None,
            shared_state: SharedAttentionState,
            segment_start_mask: torch.Tensor | None,
            engram_token_mask: torch.Tensor | None,
            image_mask: torch.Tensor | None,
            dspark_layer_ids: tuple[int, ...],
            pending_mhc: tuple[torch.Tensor, ...] = (),
            finish_mhc: bool = True,
            **kwargs: Any,
    ) -> tuple[torch.Tensor, ...]:
        """Run decoder boundaries and collect detached DSpark targets.

        Args:
            hidden_states: Expanded residual streams.
            pre_mix: Input-mixing coefficients from the preceding boundary.
            input_ids: Token IDs used by Engram and expert routing.
            position_embeddings: Main and compressed rotary embeddings.
            position_ids: Token positions.
            attention_mask: Optional attention mask.
            shared_state: Shared compressed-attention state for this forward.
            segment_start_mask: Packed-sample boundary mask.
            engram_token_mask: Mask selecting tokens with Engram contributions.
            image_mask: Mask selecting visual tokens.
            dspark_layer_ids: Layers whose outputs supervise the drafter.
            pending_mhc: Shifted FFN output and mixing tensors from the previous stage.
            finish_mhc: Apply the last deferred FFN residual on the output stage.
            **kwargs: Additional decoder-layer keyword arguments.

        Returns:
            Completed residual streams and final input-mixing coefficients.
        """
        shifted_mhc_layers = [_uses_shifted_mhc(layer) for layer in self.layers.children()]
        if any(shifted_mhc_layers) and not all(shifted_mhc_layers):
            raise RuntimeError("shifted mHC must replace every retained V4.1 boundary")
        shifted_mhc = all(shifted_mhc_layers)
        previous_output = post_mix = residual_mix = None
        if pending_mhc:
            previous_output, post_mix, residual_mix = pending_mhc
        elif shifted_mhc:
            previous_output = torch.zeros_like(hidden_states[:, :, 0])
            post_mix = torch.zeros_like(pre_mix)
            residual_mix = _identity_residual_mix(pre_mix)
        for local_index, layer in enumerate(self.layers.children()):
            partition = getattr(self, "pipeline_partition", None)
            layer_index = local_index + (partition.start if partition is not None else 0)
            if shifted_mhc:
                previous_output, hidden_states, pre_mix, post_mix, residual_mix = layer(
                    hidden_states,
                    pre_mix=pre_mix,
                    previous_output=previous_output,
                    previous_post_mix=post_mix,
                    previous_residual_mix=residual_mix,
                    input_ids=input_ids,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    shared_attention_state=shared_state,
                    segment_starts=segment_start_mask,
                    engram_token_mask=engram_token_mask,
                    image_mask=image_mask,
                    **kwargs,
                )
            else:
                hidden_states, pre_mix = layer(
                    hidden_states,
                    pre_mix=pre_mix,
                    input_ids=input_ids,
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    shared_attention_state=shared_state,
                    segment_starts=segment_start_mask,
                    engram_token_mask=engram_token_mask,
                    image_mask=image_mask,
                    **kwargs,
                )
            if self.dspark_target_hiddens is not None and layer_index in dspark_layer_ids:
                # DSpark targets include the pending FFN post, but must not
                # propagate drafter gradients into the backbone.
                with torch.no_grad():
                    target_hidden = hidden_states
                    if shifted_mhc:
                        target_hidden = _hc_post(previous_output, hidden_states, post_mix, residual_mix)
                    self.dspark_target_hiddens.append(_hc_pre(target_hidden, pre_mix).detach())
        if shifted_mhc:
            if not finish_mhc:
                return hidden_states, pre_mix, previous_output, post_mix, residual_mix
            hidden_states = _hc_post(previous_output, hidden_states, post_mix, residual_mix)
        return hidden_states, pre_mix

    def _validate_decoder_inputs(self, input_ids: torch.Tensor | None, inputs_embeds: torch.Tensor | None,
                                 use_cache: bool | None, past_key_values: Any) -> None:
        """Check the training-only input contract shared by full models and stages."""
        partition = getattr(self, "pipeline_partition", None)
        if use_cache or past_key_values is not None:
            if partition is not None:
                raise ValueError("V4.1 pipeline training does not support KV cache")
            raise NotImplementedError("the V4.1 validation crop supports training without KV cache")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids or inputs_embeds")
        if input_ids is None:
            raise ValueError("input_ids are required while Engram is enabled")

    def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            past_key_values: Any | None = None,
            inputs_embeds: torch.FloatTensor | None = None,
            use_cache: bool | None = None,
            token_types: torch.LongTensor | None = None,
            pixel_values: torch.Tensor | None = None,
            image_patch_offsets: torch.LongTensor | None = None,
            image_vit_grid_hw: torch.LongTensor | None = None,
            image_llm_grid_hw: torch.LongTensor | None = None,
            image_batch_indices: torch.LongTensor | None = None,
            image_token_starts: torch.LongTensor | None = None,
            image_sequence_start: int = 0,
            encoder_parallel_plan: Any | None = None,
            encoder_parallel_inputs: Any | None = None,
            image_layout: ImageLayout | None = None,
            pipeline_inputs: tuple = (),
            **kwargs: Any,
    ) -> MoeModelOutputWithPast | tuple:
        """Execute image injection, Engram, shared attention, and pipelined mHC.

        Args:
            input_ids: Input token IDs.
            attention_mask: Compact sample-boundary metadata.
            position_ids: Token position IDs.
            past_key_values: Unsupported KV-cache state.
            inputs_embeds: Precomputed token embeddings.
            use_cache: Whether to request KV-cache output.
            token_types: Text and image token-type IDs.
            pixel_values: Flattened ViT patch tensor.
            image_patch_offsets: Image offsets in ``pixel_values``.
            image_vit_grid_hw: Per-image ViT grid dimensions.
            image_llm_grid_hw: Per-image LLM grid dimensions.
            image_batch_indices: Batch index for each image.
            image_token_starts: Global token start for each image span.
            image_sequence_start: Global start of this decoder hidden shard.
            encoder_parallel_plan: Derived visual work and feature route for this batch.
            encoder_parallel_inputs: Device patches already packed for this encoder rank.
            pipeline_inputs: Activations and shared CSA2 tensors from the previous stage.
            image_layout: Prepared grid geometry and row indices for a complete decoder sequence.
            **kwargs: Additional decoder-layer keyword arguments.

        Returns:
            Normalized decoder output on the last stage or boundary tensors for the next stage.
        """
        self._validate_decoder_inputs(input_ids, inputs_embeds, use_cache, past_key_values)
        partition = getattr(self, "pipeline_partition", None)
        dspark_layer_ids = tuple(getattr(self.config, "v41_dspark_target_layer_ids", ()) or ())
        dspark_enabled = bool(dspark_layer_ids) if partition is None else self.pipeline_dspark_enabled
        is_last = partition is None or partition.is_last
        pending_mhc = ()
        if partition is not None and not partition.is_first:
            hidden_states, pre_mix = pipeline_inputs[:2]
            boundary = self.pipeline_boundary_width
            pending_mhc = pipeline_inputs[2:boundary]
            end = boundary + len(self.pipeline_state_in)
            shared_state = unpack_pipeline_state(pipeline_inputs[boundary:end], self.pipeline_state_in)
            inputs_embeds = pipeline_inputs[end] if dspark_enabled else None
        else:
            if partition is not None and partition.mpipe:
                inputs_embeds = _merge_mpipe_features(
                    self, self.embed_tokens(input_ids), pipeline_inputs[0], token_types, image_llm_grid_hw,
                    image_batch_indices, image_token_starts, image_sequence_start,
                )
            else:
                inputs_embeds = self._prepare_image_embeddings(
                    input_ids=input_ids, inputs_embeds=inputs_embeds, token_types=token_types,
                    image_inputs={
                        "pixel_values": pixel_values,
                        "image_patch_offsets": image_patch_offsets,
                        "image_vit_grid_hw": image_vit_grid_hw,
                        "image_llm_grid_hw": image_llm_grid_hw,
                        "image_batch_indices": image_batch_indices,
                        "image_token_starts": image_token_starts,
                    },
                    image_sequence_start=image_sequence_start, encoder_parallel_plan=encoder_parallel_plan,
                    encoder_parallel_inputs=encoder_parallel_inputs, image_layout=image_layout,
                )
            hidden_states = inputs_embeds.unsqueeze(2).expand(-1, -1, self.config.hc_mult, -1).contiguous()
            pre_mix = hidden_states.new_zeros(*hidden_states.shape[:2], self.config.hc_mult, dtype=torch.float32)
            pre_mix[:, :, 0] = 1.0
            shared_state = SharedAttentionState()
        image_mask = None if token_types is None else token_types >= 0
        engram_token_mask = None if image_mask is None else ~image_mask
        position_ids, position_embeddings, segment_start_mask = self._prepare_decoder_inputs(
            input_ids, hidden_states[:, :, 0] if partition is not None else inputs_embeds, position_ids, kwargs,
        )
        self.dspark_target_hiddens = [] if dspark_enabled and is_last else None
        self.dspark_inputs_embeds = inputs_embeds.detach() if dspark_enabled else None
        decoder_outputs = self._run_decoder_layers(
            hidden_states,
            pre_mix,
            input_ids=input_ids,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            attention_mask=attention_mask,
            shared_state=shared_state,
            segment_start_mask=segment_start_mask,
            engram_token_mask=engram_token_mask,
            image_mask=image_mask,
            dspark_layer_ids=dspark_layer_ids,
            pending_mhc=pending_mhc,
            finish_mhc=is_last,
            **kwargs,
        )
        if not is_last:
            indexer_loss = bool(getattr(self.config, "v41_indexer_loss_coeff", 0))
            shared = pack_pipeline_state(shared_state, self.pipeline_state_out, hidden_states, indexer_loss)
            drafter = (self.dspark_inputs_embeds,) if dspark_enabled else ()
            return tuple(tensor.contiguous() for tensor in (*decoder_outputs, *shared, *drafter))
        hidden_states, pre_mix = decoder_outputs[:2]
        hidden_states = self.norm(_hc_pre(hidden_states, pre_mix))
        return MoeModelOutputWithPast(last_hidden_state=hidden_states)


def pipeline_state_layout(layers: Any, cut: int) -> tuple[tuple[str, int], ...]:
    """Select published tensors with consumers beyond this pipeline cut.

    Args:
        layers: All decoder layers in execution order.
        cut: First layer on the receiving side of the boundary.
    """
    entries = set()
    for layer in list(layers)[cut:]:
        attention = layer.self_attn
        if not attention.compress_ratio:
            continue
        source = attention.kv_source_layer_idx
        if source is not None and source < cut:
            entries.add(("compressed_kv_by_source", source))
            entries.add(("compressed_kv_offsets", source))
            if attention.is_index_source:
                entries.add(("index_key_by_source", source))
        source = attention.index_source_layer_idx
        if source is not None and source < cut:
            entries.add(("topk_indices_by_source", source))
        source = attention.candidate_source_layer_idx
        if source is not None and source < cut and attention.is_index_source and attention.indexer.uses_candidates:
            entries.add(("candidate_blocks_by_source", source))
    return tuple(sorted(entries))


def pack_pipeline_state(state: SharedAttentionState, layout: tuple, reference: torch.Tensor,
                        indexer_loss_enabled: bool) -> tuple:
    """Only the Indexer KL objective differentiates through a shared index key.

    Args:
        state: Shared banks populated by the current microbatch.
        layout: Ordered bank names and producer layer IDs.
        reference: Tensor supplying the device for scalar offsets.
        indexer_loss_enabled: Keep index-key gradients for the auxiliary KL loss.
    """
    values = []
    for name, source in layout:
        value = getattr(state, name)[source]
        if name == "compressed_kv_offsets":
            value = torch.tensor(value, device=reference.device, dtype=torch.int64)
        if name == "index_key_by_source" and not indexer_loss_enabled:
            value = value.detach()
        values.append(value)
    return tuple(values)


def unpack_pipeline_state(values: tuple, layout: tuple) -> SharedAttentionState:
    """Restore the published tensors required by this stage.

    Args:
        values: Boundary tensors ordered by producer and bank.
        layout: Layout computed before the receiver prunes its layers.
    """
    state = SharedAttentionState()
    if len(values) != len(layout):
        raise ValueError("CSA2 pipeline shared-state tensor count does not match the partition")
    for (name, source), value in zip(layout, values):
        getattr(state, name)[source] = int(value.item()) if name == "compressed_kv_offsets" else value
    return state


def _prune_stage_inputs(backbone: nn.Module, partition: PipelinePartition) -> None:
    """Retain stage-zero embeddings and any MPipe visual preprocessing replica."""
    if partition.mpipe and backbone.vision is None:
        raise ValueError("V4.1 MPipe requires a vision tower")
    if (partition.mpipe or not partition.is_first) and not partition.preprocess_replica:
        backbone.vision = backbone.aligner = None
    if not partition.is_first:
        backbone.embed_tokens = None
        for name in ("image_start", "image_end", "image_newline"):
            if hasattr(backbone, name):
                setattr(backbone, name, None)


def install_stage(model: nn.Module, partition: PipelinePartition) -> None:
    """Prune endpoint ownership and install the V4.1 tensor boundary protocol.

    Args:
        model: Full V4.1 model before sharding and parameter materialization.
        partition: Decoder range and endpoint ownership for this rank.
    """
    backbone = model.model
    backbone.pipeline_dspark_enabled = getattr(model, "dspark", None) is not None
    targets = tuple(getattr(model.config, "v41_dspark_target_layer_ids", ()) or ())
    if backbone.pipeline_dspark_enabled and not partition.is_last:
        if any(partition.start <= target < partition.stop for target in targets):
            raise ValueError("DSpark target layers must all belong to the final pipeline stage")
        model.dspark = None
    _prune_stage_inputs(backbone, partition)
    protocols = {_uses_shifted_mhc(layer) for layer in backbone.layers}
    if len(protocols) != 1:
        raise ValueError("shifted mHC must replace every V4.1 layer in a pipeline")
    backbone.pipeline_boundary_width = 5 if protocols.pop() else 2
    backbone.dspark_target_hiddens = None
    backbone.pipeline_state_in = pipeline_state_layout(backbone.layers, partition.start)
    backbone.pipeline_state_out = pipeline_state_layout(backbone.layers, partition.stop)
    backbone.pipeline_partition = partition
    if not partition.is_last:
        backbone.norm = None
        model.lm_head = None


def _register_local_endpoints(model: nn.Module, parts: tuple[nn.Module, ...]) -> None:
    """Merge stage-owned endpoints without changing their checkpoint names."""
    first = parts[0].model
    model.model.embed_tokens = first.embed_tokens
    if not first.pipeline_partition.mpipe:
        model.model.vision = first.vision
        model.model.aligner = first.aligner
        for name in ("image_start", "image_end", "image_newline"):
            if getattr(first, name, None) is not None:
                setattr(model.model, name, getattr(first, name))
    model.model.layers = nn.ModuleDict({key: layer for part in parts for key, layer in part.model.layers.items()})
    model.model.norm = parts[-1].model.norm
    model.lm_head = parts[-1].lm_head
    model.dspark = parts[-1].dspark


class _LocalChunks(nn.Module):
    """Register stage-owned layers/endpoints under their original checkpoint FQNs.

    The schedule runs the independent FSDP roots in `parts`. Keeping them in a
    tuple avoids registering a second, chunk-prefixed name for every parameter.
    """

    def __init__(self, parts: tuple[nn.Module, ...], pp_group: dist.ProcessGroup) -> None:
        super().__init__()
        self.parts = parts
        self.config = parts[0].config
        self._hp_pipeline_partition = parts[-1]._hp_pipeline_partition  # pylint: disable=protected-access
        self.model = nn.Module()
        _register_local_endpoints(self, parts)
        first = parts[0].model
        self._replica_keys = set()
        chunk_parameters = [(name, param) for part in parts for name, param in part.named_parameters()]
        if first.pipeline_partition.mpipe:
            self._detach_visual_preprocess(first)
            chunk_parameters = [(n, p) for n, p in chunk_parameters if n not in self._replica_keys]
        owned = dict(self.named_parameters())
        if len(owned) != len(chunk_parameters) or any(owned.get(name) is not param for name, param in chunk_parameters):
            raise ValueError("V4.1 virtual chunks must partition the rank's model parameters under unique global names")
        self._collect_load_metadata(pp_group)
        states = [get_model_external_state(part) for part in parts]
        if states[0] is not None:
            self._hp_external_state = HostEngramState(
                self, {name: table for state in states for name, table in state.tables.items()}, states[0].mesh_context,
            )
            self._hp_external_state.check_identities()

    def _detach_visual_preprocess(self, first: nn.Module) -> None:
        """Give the visual FSDP units their own execution root and stage-zero checkpoint ownership."""
        self._visual_modules = (first.vision, first.aligner)
        if first.pipeline_partition.is_first:
            self.model.vision, self.model.aligner = first.vision, first.aligner
            self.model.image_start, self.model.image_end = first.image_start, first.image_end
            self.model.image_newline = first.image_newline
        else:
            # Only stage zero checkpoints and optimizes the visual weights.
            self._replica_keys = {f"model.{name}.{key}" for name in ("vision", "aligner")
                                  for key in getattr(first, name).state_dict()}
        # The transpose prefix runs first. Avoid making a visual FSDP unit a child
        # of a decoder execution root that will initialize its own HSDP scheduler.
        first.vision = first.aligner = None

    def build_mpipe_preprocess(self) -> nn.Module:
        """Bind the visual execution replica after FSDP and weight loading."""
        return _MPipeVision(*self._visual_modules, self.config.hidden_size)

    def _collect_load_metadata(self, pp_group: dist.ProcessGroup) -> None:
        """Merge weight-loading reports only for keys unused across all stages."""
        reports = [getattr(part, "_hp_checkpoint_load_report", None) for part in self.parts]
        if all(report is None for report in reports):
            return
        if any(report is None for report in reports):
            raise ValueError("Virtual stages must use the same pretrained-weight loading policy")
        # A source key is unexpected only when no virtual stage on any PP rank consumed it.
        unused = set.intersection(*(set(report.unexpected_keys) for report in reports))
        unused_by_rank = [None] * dist.get_world_size(pp_group)
        dist.all_gather_object(unused_by_rank, unused, group=pp_group)
        self._hp_checkpoint_load_report = LoadReport(
            loaded_keys=tuple(sorted({key for report in reports for key in report.loaded_keys} - self._replica_keys)),
            missing_keys=tuple(sorted({key for report in reports for key in report.missing_keys} - self._replica_keys)),
            unexpected_keys=tuple(sorted(set.intersection(*unused_by_rank))),
        )
        self._weight_conversions = [
            transform for part in self.parts for transform in (getattr(part, "_weight_conversions", None) or ())
        ]

    def train(self, mode: bool = True) -> nn.Module:
        """Set training mode on the execution roots as well as their shared children.

        Args:
            mode: Whether to enable training.
        """
        for part in self.parts:
            part.train(mode)
        if self._replica_keys:
            for module in self._visual_modules:
                module.train(mode)
        return super().train(mode)


def get_pipeline_spec() -> PipelineAdapterSpec:
    """Return the V4.1 decoder partition provider."""
    return PipelineAdapterSpec("model.layers", install_stage, _LocalChunks)


class DSparkMoE(nn.Module):
    """Keep draft expert dispatch outside the recomputed shared projection."""

    def __init__(self, config: Any) -> None:
        """Use the drafter's expert count, top-k and HF shared MLP precision."""
        super().__init__()
        draft = copy.deepcopy(config)
        draft.num_local_experts = int(getattr(config, "v41_dspark_n_routed_experts", config.num_local_experts))
        draft.n_routed_experts = draft.num_local_experts
        draft.num_experts_per_tok = int(getattr(config, "v41_dspark_top_k", config.num_experts_per_tok))
        self.is_hash = False
        self.gate = deepseek_v41_gate(config=draft)
        self.experts = DeepseekV4Experts(draft)
        self.shared_experts = DeepseekV4MLP(draft)

    def forward(
            self,
            hidden_states: torch.Tensor,
            input_ids: torch.Tensor | None = None,
            image_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Drafter MoE forward that recomputes the shared expert in backward.

        The routed-expert container performs the expert-parallel dispatch and
        must not sit inside a recomputed region (its collectives would
        interleave with FSDP backward collectives), but the shared expert is
        purely local, so checkpointing it trims the drafter's resident
        activations on the long flattened draft stream.

        Args:
            hidden_states: ``[batch, seq, hidden]`` FFN input.
            input_ids: Unused router-correction hook argument.
            image_mask: Visual-token mask forwarded to the router.

        Returns:
            Combined routed plus shared expert output.
        """
        del input_ids
        batch_size, sequence_length, hidden_size = hidden_states.shape
        _, weights, indices = self.gate(hidden_states, image_mask=image_mask)
        routed = self.experts(hidden_states.view(-1, hidden_size), indices, weights)
        if torch.is_grad_enabled() and self.training and hidden_states.device.type != "cpu":
            shared = torch.utils.checkpoint.checkpoint(
                self.shared_experts, hidden_states, use_reentrant=False)
        else:
            shared = self.shared_experts(hidden_states)
        return routed.view(batch_size, sequence_length, hidden_size) + shared


def _checkpoint(function: Callable, *args: Any) -> Any:
    """Activation-checkpoint on device; run directly on CPU.

    Non-reentrant checkpoint replays the device autocast state when it
    recomputes, which initializes the accelerator. On a CPU-only host that
    has ``torch_npu`` installed (the CI unit-test image) that lazy
    initialization raises. Checkpointing is a device-memory optimization
    with no benefit on CPU, so the function runs directly there; the
    autograd result is identical either way.
    """
    on_device = any(isinstance(arg, torch.Tensor) and arg.device.type != "cpu"
                    for arg in args)
    if on_device:
        return torch.utils.checkpoint.checkpoint(function, *args, use_reentrant=False)
    return function(*args)


class DSparkMarkovHead(nn.Module):
    """Low-rank 2-gram head biasing draft logits with the previous token."""

    def __init__(self, vocab_size: int, markov_rank: int) -> None:
        """Create the tied-rank embedding and output projections."""
        super().__init__()
        self.embed = nn.Embedding(vocab_size, markov_rank)
        self.head = nn.Linear(markov_rank, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the vocabulary bias and the rank-space embedding.

        Args:
            token_ids: Teacher-forced tokens preceding each draft position.
        """
        embedded = self.embed(token_ids)
        return self.head(embedded), embedded


class DSparkConfidenceHead(nn.Module):
    """FP32 acceptance-probability head over hidden and Markov features."""

    def __init__(self, input_dim: int) -> None:
        """Create the FP32 scalar projection."""
        super().__init__()
        self.proj = nn.Linear(input_dim, 1, bias=False, dtype=torch.float32)

    def forward(self, hidden: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        """Return per-position confidence logits in FP32.

        Args:
            hidden: Draft hidden states.
            markov_embed: Embeddings of the preceding tokens.
        """
        joined = torch.cat([hidden, markov_embed], dim=-1)
        return self.proj(joined.float()).squeeze(-1)


class DSparkMhc(PipelinedMhcModule):
    """Apply public mHC math to the drafter's learned RMSNorm and stage-specific initialization."""

    def __init__(self, config: Any) -> None:
        """Preserve the draft parameter creation order even under HF empty-weight construction."""
        source = nn.Module()
        source.hc_mult = int(config.hc_mult)
        source.hc_sinkhorn_iters = int(config.hc_sinkhorn_iters)
        source.hc_eps = float(config.hc_eps)
        width = source.hc_mult * config.hidden_size
        count = (source.hc_mult + 2) * source.hc_mult
        source.input_norm = nn.RMSNorm(width, eps=config.rms_norm_eps)
        source.fn = nn.Parameter(torch.randn(count, width) * float(config.initializer_range))
        source.base = nn.Parameter(torch.zeros(count))
        source.scale = nn.Parameter(torch.ones(3))
        super().__init__(module=source)


class DSparkStage(nn.Module):
    """One trainable DSpark Transformer stage with pipelined-mHC semantics."""

    def __init__(self, config: Any, mlp_factory: Any) -> None:
        """Create the stage from the shared crop configuration.

        Args:
            config: Crop configuration carrying ``v41_dspark_*`` fields.
            mlp_factory: Zero-argument callable building the stage MoE FFN.
        """
        super().__init__()
        self.hc_mult = int(config.hc_mult)
        self.attn_hc = DSparkMhc(config)
        self.ffn_hc = DSparkMhc(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = DSparkDraftAttention(config)
        self.mlp = mlp_factory()

    def _pre_ffn(
            self,
            hidden_streams: torch.Tensor,
            pre_mix: torch.Tensor,
            main_states: torch.Tensor,
            rope_cos: torch.Tensor,
            rope_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the communication-free stage prefix up to the FFN input.

        Kept separate so activation checkpointing can recompute it without
        replaying the draft-MoE dispatch: collectives inside a recomputed
        region interleave with FSDP's backward collectives and deadlock
        across ranks.

        Args:
            hidden_streams: ``[batch, seq, block, streams, hidden]`` input.
            pre_mix: Previous-stage mHC pre-mix coefficients.
            main_states: Stage KV source stream.
            rope_cos: Rotary cosine table.
            rope_sin: Rotary sine table.

        Returns:
            Post-attention flat stream, FFN input, and the mHC pre/post/
            combine coefficients of the FFN half.
        """
        batch, seq, block, streams, hidden = hidden_streams.shape
        flat = hidden_streams.reshape(batch, seq * block, streams, hidden)
        residual = flat
        attn_pre, attn_post, attn_comb = self.attn_hc(flat)
        collapsed = (pre_mix.unsqueeze(-1) * flat.float()).sum(dim=2).to(flat.dtype)
        attn_input = self.input_layernorm(collapsed).view(batch, seq, block, hidden)
        attn_output = self.self_attn(attn_input, main_states, rope_cos, rope_sin)
        flat = pipelined_mhc_post(attn_output.reshape(batch, seq * block, hidden), residual, attn_post, attn_comb)
        ffn_pre, ffn_post, ffn_comb = self.ffn_hc(flat)
        collapsed = (attn_pre.unsqueeze(-1) * flat.float()).sum(dim=2).to(flat.dtype)
        ffn_input = self.post_attention_layernorm(collapsed)
        return flat, ffn_input, ffn_pre, ffn_post, ffn_comb

    def forward(
            self,
            hidden_streams: torch.Tensor,
            pre_mix: torch.Tensor,
            main_states: torch.Tensor,
            rope_cos: torch.Tensor,
            rope_sin: torch.Tensor,
            input_ids: torch.Tensor,
            use_checkpoint: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one DSpark stage over the flattened draft stream.

        Args:
            hidden_streams: ``[batch, seq, block, streams, hidden]`` input.
            pre_mix: Previous-stage mHC pre-mix coefficients.
            main_states: Stage KV source stream.
            rope_cos: Rotary cosine table.
            rope_sin: Rotary sine table.
            input_ids: Flattened draft token ids for the MoE router.
            use_checkpoint: Recompute the communication-free prefix in
                backward instead of storing its activations.

        Returns:
            Updated hidden streams and the FFN-half pre-mix coefficients.
        """
        batch, seq, block, streams, hidden = hidden_streams.shape
        if use_checkpoint:
            flat, ffn_input, ffn_pre, ffn_post, ffn_comb = _checkpoint(
                self._pre_ffn, hidden_streams, pre_mix, main_states,
                rope_cos, rope_sin)
        else:
            flat, ffn_input, ffn_pre, ffn_post, ffn_comb = self._pre_ffn(
                hidden_streams, pre_mix, main_states, rope_cos, rope_sin)
        ffn_output = self.mlp(ffn_input, input_ids=input_ids)
        flat = pipelined_mhc_post(ffn_output, flat, ffn_post, ffn_comb)
        return flat.view(batch, seq, block, streams, hidden), ffn_pre


class DeepseekV41DSpark(nn.Module):
    """Draft future tokens from detached backbone states with Markov and confidence heads.

    Each draft attends to a sliding window of backbone keys. The Markov head
    models dependencies within a draft block under teacher forcing. Training
    uses token-weighted cross-entropy and confidence BCE with configurable
    coefficients, without materializing FP4/FP8 scale companions.
    """

    def __init__(self, config: Any, mlp_factory: Any) -> None:
        """Create ``num_stages`` DSpark stages plus entry/exit components."""
        super().__init__()
        self.block_size = int(config.v41_dspark_block_size)
        self.noise_token_id = int(config.v41_dspark_noise_token_id)
        self.num_targets = len(tuple(config.v41_dspark_target_layer_ids))
        self.hc_mult = int(config.hc_mult)
        self.rope_theta = float(config.rope_theta)
        self.head_dim = int(config.head_dim)
        self.rope_dim = int(round(self.head_dim * float(config.partial_rotary_factor)))
        self.confidence_coeff = float(config.v41_dspark_confidence_coeff)
        # Sequence-chunk granularity of the draft objective: smaller chunks
        # lower the vocabulary-logits peak at the cost of more recompute
        # rounds; the loss value itself is chunking-invariant.
        self.loss_chunk_size = int(getattr(config, "v41_dspark_loss_chunk_size", 64) or 64)
        if self.block_size <= 0 or self.num_targets == 0:
            raise ValueError("DSpark requires a positive block size and target layers")
        hidden = int(config.hidden_size)
        self.main_proj = nn.Linear(hidden * self.num_targets, hidden, bias=False)
        self.main_norm = nn.RMSNorm(hidden, eps=config.rms_norm_eps)
        depth = int(config.v41_dspark_depth)
        self.stages = nn.ModuleList(DSparkStage(config, mlp_factory) for _ in range(depth))
        # v1 deviation (recorded): the released checkpoint feeds the noise
        # placeholder through the tied backbone embedding row; a drafter-owned
        # vector is training-equivalent and avoids sharded-embedding lookups
        # from the frozen tied table.
        # An all-zero noise vector puts zero vectors through the stage
        # RMSNorms, whose backward scales like 1/sqrt(eps) and compounds
        # across stages into overflow-level gradients.
        self.noise_embedding = nn.Parameter(
            torch.randn(hidden) * float(config.initializer_range))
        self.norm = nn.RMSNorm(hidden, eps=config.rms_norm_eps)
        self.markov_head = DSparkMarkovHead(int(config.vocab_size), int(config.v41_dspark_markov_rank))
        self.confidence_head = DSparkConfidenceHead(hidden + int(config.v41_dspark_markov_rank))

    def _rope_tables(self, seq: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Build cosine/sine tables over backbone positions."""
        half = self.rope_dim // 2
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
        )
        angles = torch.arange(seq, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
        emb = torch.cat([angles, angles], dim=-1)
        return emb.cos()[None].to(dtype), emb.sin()[None].to(dtype)

    def init_weights(self, std: float) -> None:
        """Deterministically initialize drafter-owned bare parameters.

        Meta-device construction discards __init__-time values, and these
        parameters are replicated across data-parallel ranks, so every
        rank must draw identical values; fixed-seed CPU generators
        provide that.

        Args:
            std: Backbone initializer range for the random draws.
        """
        def _local(parameter: torch.Tensor) -> torch.Tensor:
            return parameter.to_local() if hasattr(parameter, "to_local") else parameter

        def _fill(parameter: torch.Tensor, seed: int) -> None:
            target = _local(parameter)
            # A replicated local equals the full shape and must draw the
            # same values on every rank; a dp-sharded local holds a
            # distinct slice, so an independent per-rank stream is valid.
            if tuple(target.shape) != tuple(parameter.shape):
                rank = (torch.distributed.get_rank()
                        if torch.distributed.is_initialized() else 0)
                seed = seed + 7919 * (rank + 1)
            generator = torch.Generator().manual_seed(seed)
            values = torch.randn(target.shape, generator=generator) * std
            with torch.no_grad():
                target.copy_(values.to(target.device, target.dtype))

        _fill(self.noise_embedding, 0x44530001)
        for index, stage in enumerate(self.stages):
            _fill(stage.attn_hc.fn, 0x44530100 + index)
            _fill(stage.ffn_hc.fn, 0x44530200 + index)
            with torch.no_grad():
                _local(stage.attn_hc.base).zero_()
                _local(stage.ffn_hc.base).zero_()
                _local(stage.attn_hc.scale).fill_(1.0)
                _local(stage.ffn_hc.scale).fill_(1.0)
                _local(stage.self_attn.attn_sink).zero_()

    def forward(
            self,
            target_hiddens: list[torch.Tensor],
            input_ids: torch.Tensor,
            labels: torch.Tensor | None,
            inputs_embeds: torch.Tensor,
            lm_head: nn.Linear,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the DSpark draft objective for one batch.

        Args:
            target_hiddens: Detached collapsed backbone hiddens, one per
                configured target layer, each ``[batch, seq, hidden]``.
            input_ids: ``[batch, seq]`` backbone input tokens.
            labels: Optional ``[batch, seq]`` supervised labels with
                ``IGNORE_INDEX`` holes; ``None`` supervises every position
                from ``input_ids`` (full LM-draft objective).
            embed_tokens: Backbone embedding tied into the drafter.
            lm_head: Backbone output head tied into the drafter.

        Returns:
            The scalar DSpark loss and a metrics dictionary.
        """
        if any(hidden.requires_grad for hidden in target_hiddens):
            raise ValueError("DSpark target hiddens must be detached from the backbone")
        batch, seq = input_ids.shape
        block = self.block_size
        device = input_ids.device
        main_states = self.main_norm(self.main_proj(torch.cat(target_hiddens, dim=-1)))

        # Tied-but-frozen backbone surfaces: the drafter reuses the backbone
        # token embeddings (already computed by the backbone forward, handed
        # over detached) and the frozen output head; the report forbids DSpark
        # gradients from reaching the backbone.
        if inputs_embeds.requires_grad:
            raise ValueError("DSpark inputs_embeds must be detached from the backbone")
        token_embeddings = inputs_embeds
        noise = self.noise_embedding.to(token_embeddings.dtype)
        draft = torch.empty(batch, seq, block, token_embeddings.shape[-1],
                            dtype=token_embeddings.dtype, device=device)
        draft[:, :, 0] = token_embeddings
        draft[:, :, 1:] = noise
        streams = draft.unsqueeze(3).expand(-1, -1, -1, self.hc_mult, -1).contiguous()
        pre_mix = streams.new_zeros(batch, seq * block, self.hc_mult, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0
        rope_cos, rope_sin = self._rope_tables(seq, device, token_embeddings.dtype)
        draft_ids = input_ids.unsqueeze(-1).expand(-1, -1, block).reshape(batch, seq * block)
        # The flattened draft stream (seq x block positions, hc streams) makes
        # stage activations the dominant memory term; each stage recomputes
        # its communication-free prefix in backward while the draft-MoE
        # dispatch stays outside the recomputed region (DSparkStage._pre_ffn).
        gradient_active = torch.is_grad_enabled() and self.training
        for stage in self.stages:
            streams, pre_mix = stage(streams, pre_mix, main_states, rope_cos,
                                     rope_sin, draft_ids, use_checkpoint=gradient_active)

        def _collapse(streams_in: torch.Tensor, pre_mix_in: torch.Tensor) -> torch.Tensor:
            merged = (pre_mix_in.unsqueeze(-1)
                      * streams_in.reshape(batch, seq * block, self.hc_mult, -1).float())
            merged = merged.sum(dim=2).to(streams_in.dtype).view(batch, seq, block, -1)
            return self.norm(merged)

        # The fp32 merge buffer otherwise stays resident for the norm
        # backward; recomputing it is cheap and communication-free.
        if gradient_active:
            hidden_out = _checkpoint(_collapse, streams, pre_mix)
        else:
            hidden_out = _collapse(streams, pre_mix)

        # Teacher-forced targets: draft offset j at position t predicts the
        # token at t + 1 + j; the Markov head is conditioned on t + j.  When
        # the trainer keeps labels on the loss-only path (the model never sees
        # them), the drafter supervises every next token from input_ids — the
        # standard LM-draft objective; labels only add the SFT ignore mask.
        pad_ids = functional.pad(input_ids, (0, block), value=self.noise_token_id)
        offsets = torch.arange(block, device=device)
        gather = torch.arange(seq, device=device)[:, None] + offsets[None, :]
        gather_flat = gather.reshape(1, -1).expand(batch, -1)
        markov_inputs = pad_ids.gather(1, gather_flat).view(batch, seq, block)
        # Draft targets always come from input_ids: offset j at position t
        # predicts input_ids[t + 1 + j].  Trainer labels are already shifted
        # (labels[t] supervises input_ids[t + 1]), so they must not be
        # gathered as values; they only contribute the SFT ignore mask,
        # aligned via labels[t + j] <-> input_ids[t + 1 + j].
        pad_target_ids = functional.pad(input_ids, (0, block), value=IGNORE_INDEX)
        targets = pad_target_ids.gather(1, (gather + 1).reshape(1, -1).expand(batch, -1)).view(batch, seq, block)
        if labels is not None:
            pad_label_mask = functional.pad(labels, (0, block), value=IGNORE_INDEX)
            label_mask = pad_label_mask.gather(1, gather_flat).view(batch, seq, block) == IGNORE_INDEX
            targets = targets.masked_fill(label_mask, IGNORE_INDEX)

        # Sequence-chunked objective: the [batch, seq, block, vocab] draft
        # logits are never materialized whole.  Each chunk recomputes its
        # logits inside activation checkpointing, bounding the vocabulary
        # spike to one chunk (same technique as the repository chunk loss).
        # The tied head may live as a sharded distributed tensor once it owns
        # an FSDP unit; gather one frozen full copy for the draft projection.
        raw_head_weight = lm_head.weight
        if hasattr(raw_head_weight, "full_tensor"):
            raw_head_weight = raw_head_weight.full_tensor()
        head_weight = raw_head_weight.detach()
        chunk = self.loss_chunk_size

        def _chunk_objective(hidden_chunk, markov_chunk, target_chunk):
            markov_bias, markov_embed = self.markov_head(markov_chunk)
            logits = functional.linear(hidden_chunk, head_weight) + markov_bias  # pylint: disable=not-callable
            chunk_mask = target_chunk != IGNORE_INDEX
            ce_sum = functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                target_chunk.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )
            with torch.no_grad():
                hit_sum = ((logits.argmax(dim=-1) == target_chunk) & chunk_mask).sum()
            confidence = self.confidence_head(hidden_chunk, markov_embed)
            if bool(chunk_mask.any()):
                with torch.no_grad():
                    chunk_hits = (logits.argmax(dim=-1) == target_chunk) & chunk_mask
                bce_sum = functional.binary_cross_entropy_with_logits(
                    confidence[chunk_mask], chunk_hits[chunk_mask].float(), reduction="sum"
                )
            else:
                bce_sum = confidence.sum() * 0.0
            return ce_sum, bce_sum, hit_sum.float()

        ce_total = hidden_out.new_zeros((), dtype=torch.float32)
        bce_total = hidden_out.new_zeros((), dtype=torch.float32)
        hit_total = hidden_out.new_zeros((), dtype=torch.float32)
        for start in range(0, seq, chunk):
            stop = min(start + chunk, seq)
            ce_sum, bce_sum, hit_sum = _checkpoint(
                _chunk_objective,
                hidden_out[:, start:stop],
                markov_inputs[:, start:stop],
                targets[:, start:stop],
            )
            ce_total = ce_total + ce_sum
            bce_total = bce_total + bce_sum
            hit_total = hit_total + hit_sum
        supervised = (targets != IGNORE_INDEX).sum()
        denominator = supervised.clamp(min=1).float()
        draft_ce = ce_total / denominator
        confidence_bce = bce_total / denominator
        loss = draft_ce + self.confidence_coeff * confidence_bce
        accuracy = (hit_total / denominator).detach()
        metrics = {
            "dspark_ce": draft_ce.detach(),
            "dspark_confidence_bce": confidence_bce.detach(),
            "dspark_draft_accuracy": accuracy,
            "dspark_supervised_tokens": supervised.detach(),
        }
        return loss, metrics


class DeepseekV41CroppedForCausalLM(DeepseekV4ForCausalLM):
    """Causal-LM facade for the four-layer V4.1 validation backbone."""


class DeepseekV41ForCausalLM(DeepseekV4ForCausalLM):
    """Causal-LM facade shared by full and validation-crop configurations."""

    supports_chunked_loss = True
    _no_split_modules = ["DeepseekV41DecoderLayer"]
    _can_record_outputs = {**DeepseekV4ForCausalLM._can_record_outputs, "hidden_states": DeepseekV41DecoderLayer}

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        """Keep the facade's backend capabilities consistent with its backbone."""
        return DeepseekV4ForCausalLM._can_set_experts_implementation()

    def __init__(
        self, config: Any, *, context: Mapping[str, Any] | None = None,
        options: DeepseekV41BuildOptions | None = None,
    ) -> None:
        """Create the configured backbone and unchanged causal-LM facade."""
        DeepseekV4PreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        self.model = DeepseekV41Model(config, context=context, options=options)
        self.model_mode = self.model.model_mode
        self.vocab_size = config.vocab_size
        self.lm_head = CausalLMHead(config=config, context=context)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_local_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.dspark = None
        self.dspark_loss_coeff = 0.0
        if int(getattr(config, "v41_dspark_depth", 0) or 0) > 0:
            self.dspark = DeepseekV41DSpark(config, mlp_factory=partial(DSparkMoE, config))
            self.dspark_loss_coeff = float(getattr(config, "v41_dspark_loss_coeff", 1.0))
        self.post_init()

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize V4.1-only state in addition to the inherited V4 modules."""
        if isinstance(module, HostEngramTable):
            return
        if isinstance(module, nn.Embedding):
            _initialize_embedding_shard_safe(module, self.config.initializer_range)
            return
        super()._init_weights(module)
        _initialize_v41_owned_module(module, self.config.initializer_range)

    def _forward_chunked(
            self, *, chunk_loss_targets: torch.Tensor, chunk_loss_mask: torch.Tensor | None,
            chunk_loss_chunk_size: int, chunk_loss_ignore_index: int, **inputs: Any,
    ) -> ChunkedCausalLMOutput:
        """Pass aligned targets to the shared head without materializing full logits."""
        if inputs.get("past_key_values") is not None or inputs.get("use_cache"):
            raise ValueError("Chunk Loss does not support KV cache")
        if inputs.pop("return_dict", True) is False:
            raise ValueError("Chunk Loss requires return_dict=True")
        logits_to_keep = inputs.pop("logits_to_keep", 0)
        if isinstance(logits_to_keep, torch.Tensor) or logits_to_keep != 0:
            raise ValueError("Chunk Loss requires logits_to_keep=0")
        inputs["use_cache"] = False
        outputs = self.model(**inputs)
        result = self.lm_head(
            outputs.last_hidden_state, targets=chunk_loss_targets, loss_mask=chunk_loss_mask,
            chunk_size=chunk_loss_chunk_size, ignore_index=chunk_loss_ignore_index,
        )
        result.hidden_states = outputs.hidden_states
        result.attentions = outputs.attentions
        return result

    def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            labels: torch.LongTensor | None = None,
            **kwargs: Any,
    ) -> Any:  # pylint: disable=arguments-differ
        """Run the causal LM and, when enabled, add the DSpark objective.

        Args:
            input_ids: Input token ids forwarded to the V4 causal LM.
            labels: Supervised labels; DSpark runs only when present.
            **kwargs: Remaining Transformers forward arguments.

        Returns:
            The causal-LM output with the DSpark objective folded into
            ``loss`` and drafter metrics attached when enabled.
        """
        partition = getattr(self.model, "pipeline_partition", None)
        if partition is not None and not partition.is_last:
            for name in ("shift_labels", "loss_mask", "chunk_loss_targets", "chunk_loss_mask",
                         "chunk_loss_chunk_size", "chunk_loss_ignore_index"):
                kwargs.pop(name, None)
            return self.model(input_ids=input_ids, **kwargs)
        if "chunk_loss_targets" in kwargs:
            return self._forward_chunked(input_ids=input_ids, **kwargs)
        outputs = super().forward(input_ids=input_ids, labels=labels, **kwargs)
        # The trainer may keep labels on its loss-only path, so the drafter
        # must not depend on them: it supervises from input_ids when absent.
        if self.dspark is not None and input_ids is not None:
            targets = getattr(self.model, "dspark_target_hiddens", None)
            if not targets:
                raise RuntimeError("DSpark is enabled but no backbone target hiddens were collected")
            dspark_loss, dspark_metrics = self.dspark(
                targets, input_ids, labels, self.model.dspark_inputs_embeds, self.lm_head
            )
            dspark_term = self.dspark_loss_coeff * dspark_loss
            # The trainer's default ModelOutputLoss backpropagates
            # model_output.loss, so the drafter objective must join that
            # field with its graph attached; a logits-side auxiliary hook
            # would be dead because the HF loss is already built from the
            # original logits. The drafter share stays observable through
            # the dspark_* metrics.
            if outputs.loss is not None:
                outputs.loss = outputs.loss + dspark_term
            outputs.extra_metrics = dspark_metrics
            # Some output-object hand-offs rebuild the ModelOutput and drop
            # non-field attributes; the module attribute is the stable path.
            self.pending_extra_metrics = dspark_metrics
        return outputs

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> "DeepseekV41ForCausalLM":
        """Construct the model from its translated V4.1 configuration.

        Args:
            config: Translated DeepSeek-V4.1 model configuration.
            **kwargs: Unused model construction options.
        """
        del kwargs
        return cls(config)


def load_model(
        config: dict[str, Any],
        engram_assets_path: str,
        config_path: str | None = None,
        *,
        build_options: dict[str, Any] | None = None,
        load_base_model: bool = False,
        verify_hf_weights: str | None = None,
        **kwargs: Any,
) -> PreTrainedModel:
    """Build the V4.1 training model from a recipe and optional HF weights.

    Args:
        config: Model dimensions, layer roles, router and Engram settings.
        engram_assets_path: Engram assets matching the recipe.
        config_path: Local HF directory for weights or code generation.
        build_options: Component selectors. Omit for legacy replacement plans.
        load_base_model: Initialize from the weights at config_path.
        verify_hf_weights: Optional report directory for HF weight checks.
        **kwargs: Trainer topology, precision and other shared builder options.
    """
    if load_base_model and not config_path:
        raise ValueError("load_base_model requires config_path")
    if verify_hf_weights is not None and not load_base_model:
        raise ValueError("verify_hf_weights requires load_base_model=true")

    model_config = build_config(config, engram_assets_path, config_path)
    kwargs.setdefault("torch_dtype", "bfloat16")
    kwargs.setdefault("model_init_dtype", "float32")
    kwargs.setdefault("attn_implementation", "eager")
    if build_options is not None:
        options = DeepseekV41BuildOptions(**build_options)
        kwargs["model_factory"] = partial(DeepseekV41ForCausalLM, options=options)
    if not load_base_model:
        return HyperAutoModelForCausalLM.from_config(model_config, **kwargs)
    return load_hf_weights(model_config, config_path, verify_hf_weights=verify_hf_weights, **kwargs)


__all__ = [
    "build_config",
    "load_model",
    "DeepseekV41DSpark",
    "DSparkStage",
    "DeepseekV41VisionTower",
    "DeepseekV41VisionBlock",
    "DeepseekV41VisionAligner",
    "DeepseekV41Attention",
    "DeepseekV41Engram",
    "DeepseekV41ForCausalLM",
    "DeepseekV41Indexer",
    "DeepseekV41Model",
    "DeepseekV41DecoderLayer",
    "DeepseekV41MoE",
    "DeepseekV41PipelinedHyperConnection",
    "deepseek_v41_gate",
    "SharedAttentionState",
]
