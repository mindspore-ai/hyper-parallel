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
"""Parallel Qwen4 Exp training with Transformers-compatible public interfaces.

Upstream: https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/
qwen4_exp/modeling_qwen4_exp.py
Reference Transformers: 5.24.1 (checkpoint/precision); repository compatibility: 5.19.0.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import torch
import transformers
from packaging.version import Version
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import AutoConfig
from transformers import initialization as init
from transformers.cache_utils import Cache
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
)
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPooling,
    MoeModelOutputWithPast,
)
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpPreTrainedModel,
    Qwen4ExpTextConfig,
    Qwen4ExpTextRotaryEmbedding,
)
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.output_capturing import capture_outputs

from hyper_parallel.components.modules.attention.gated_delta_net import (
    GatedDeltaNetModule,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.cp_convolution import (
    exchange_convolution_halo,
)
from hyper_parallel.components.modules.attention.qwen_sparse_attention.cp_qwen_sparse_attention import (
    CPQwenSparseAttentionModule,
)
from hyper_parallel.components.modules.attention.qwen_sparse_attention.qsa_indexer import QSAIndexer
from hyper_parallel.components.modules.attention.qwen_sparse_attention.qwen_sparse_attention import (
    QwenSparseAttentionModule,
)
from hyper_parallel.components.modules.common.gated_residual import GatedResidualModule
from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNorm, OffsetRMSNormModule
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsModule,
)
from hyper_parallel.components.ops import causal_conv1d, rms_norm_fp32_affine
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.tensor_parallel import loss_parallel
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.models import HyperAutoModelForCausalLM, HyperAutoModelForImageTextToText
from hyper_parallel.models._transformers.loss_parallel import causal_lm_loss_parallel

from .checkpoint_mapping import Qwen4ExpCheckpointMixin
from .components.gated_delta_net import build_gated_delta_net
from .components.moe import Qwen4ExpTextSparseMoeBlock
from .components.vision_attention import build_vision_attention, fuse_vision_features
from .sequence import gather_optional_outputs, head_input, local_slice, sequence_context

def build_residual(config: hf.Qwen4ExpTextConfig, *, use_combine: bool = True) -> GatedResidualModule:
    """Keep HF's zero-offset gamma initialization during meta materialization."""
    source = hf.Qwen4ExpTextGatedResidual(config, use_combine=use_combine)
    return GatedResidualModule(module=source)


class DecoderInitialization:
    """Initialize the same parallel parameters in the main and draft decoders."""

    config: Any

    @torch.no_grad()
    def _init_weights(self, module: nn.Module) -> None:
        """Initialize custom parameters and delegate the remaining modules to HF."""
        # HF custom-code initialization skips parent blocks without direct parameters.
        if isinstance(module, hf.Qwen4ExpTextTopKRouter):
            init.normal_(module.weight, std=self.config.initializer_range)
            return
        if isinstance(module, hf.Qwen4ExpTextRMSNormGated):
            init.ones_(module.weight)
            return
        if isinstance(module, OffsetRMSNormModule):
            init.zeros_(module.weight)
            return
        if isinstance(module, GatedDeltaNetModule):
            init.ones_(module.dt_bias)
            init.uniform_(module.A_log, 0.01, 16)
            decay = module.A_log.to_local() if isinstance(module.A_log, DTensor) else module.A_log
            decay.log_()
        elif isinstance(module, GroupedExpertsModule):
            init.normal_(module.gate_up_proj, std=self.config.initializer_range)
            init.normal_(module.down_proj, std=self.config.initializer_range)
        else:
            super()._init_weights(module)  # pylint: disable=no-member
            return
        module._hp_reset_after_materialization = False  # pylint: disable=protected-access


class _SequenceHistory:
    """Share CP transport while retaining HF parameter names and forward equations."""

    cp: CPContext | None = None
    sp: CPContext | None = None

    def bind_parallel(self, binding: Any) -> None:
        """Borrow the planner's sequence-ordered process group."""
        self.cp = binding.cp_context

    def gather_history(self, hidden_states: Tensor) -> tuple:
        """Restore sequence order before computing cross-token dependencies."""
        return self.cp.gather_sequence(hidden_states)


class _HistoryAttention(_SequenceHistory):
    """Keep global rotary positions and the full QSA selection mask."""

    _attend: Callable[..., tuple]

    def forward(self, hidden_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor | None]:
        """Return only this rank's query interval, including optional attention weights."""
        if self.sp is not None:
            hidden_states = self.sp.gather_sequence(hidden_states)[0]
        states, weights = self._attend(hidden_states, *args, **kwargs)
        if self.sp is not None:
            states = local_slice(states, self.sp)
            if weights is not None:
                weights = local_slice(weights.transpose(1, -2), self.sp).transpose(1, -2)
        return states, weights


class Qwen4ExpTextAttention(_HistoryAttention, hf.Qwen4ExpTextAttention):
    """HF selection for explicit reference runs and configurations with dropout."""

    def _attend(self, hidden: Tensor, *args: Any, **kwargs: Any) -> tuple:
        full = self.gather_history(hidden)[0] if self.cp is not None else hidden
        states, weights = hf.Qwen4ExpTextAttention.forward(self, full, *args, **kwargs)
        if self.cp is not None:
            states = local_slice(states, self.cp)
            if weights is not None:
                weights = local_slice(weights.transpose(1, -2), self.cp).transpose(1, -2)
        return states, weights


# Before 5.23 HF adds the indexer output to floating masks instead of applying masked_fill.
_ADDITIVE_INDEXER = Version(transformers.__version__) < Version("5.23.0")


class _MaskedIndexer(QSAIndexer):
    """Select complete blocks in visible-key order, including for padded query rows."""

    def _pool_keys(self, keys: Tensor, positions: tuple, valid: Tensor) -> Tensor:
        """Compact keys before pooling and use each block's original first position."""
        length = keys.size(1)
        slots = torch.arange(length, device=keys.device).expand_as(valid)
        order = slots.masked_fill(~valid, length).sort(dim=-1).values
        order = order[:, :length // self.pool_size * self.pool_size].clamp_max(length - 1)

        def gather(x: Tensor, indices: Tensor) -> Tensor:
            return x.gather(1, indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))

        groups = gather(keys, order).unflatten(1, (-1, self.pool_size))
        pooled = self.k_layernorm(groups.float().mean(2).to(keys.dtype))
        starts = order[:, ::self.pool_size]
        cos, sin = (gather(x, starts) for x in positions)
        return hf.apply_rotary_pos_emb(pooled.unsqueeze(2), cos=cos, sin=sin, unsqueeze_dim=2).squeeze(2)

    def _select(self, query: Tensor, pooled: Tensor, visible: Tensor, counts: Tensor) -> Tensor:
        """Score pooled keys in batches and always retain the visible incomplete tail."""
        scores = torch.bmm(query.flatten(1, 2).float(), pooled.float().transpose(1, 2))
        scores = scores.unflatten(1, (-1, self.n_heads)).relu().sum(2) / math.sqrt(self.head_dim)
        budget = self.topk // self.pool_size
        blocks = torch.arange(scores.size(-1), device=scores.device)
        scores.masked_fill_(blocks >= counts.unsqueeze(-1), -torch.inf)
        values, indices = scores.topk(budget, dim=-1)
        # TopK can break ties differently when the input is padded to a wider
        # row. Re-evaluate only tied cutoffs with HF's original row width.
        cutoff = values[..., -1:]
        split = (scores == cutoff).sum(-1) > (values == cutoff).sum(-1)
        split &= counts > budget
        for width in counts[split].unique().tolist():
            rows = split & (counts == width)
            indices[rows] = scores[rows][:, :width].topk(budget, dim=-1).indices
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, indices, True)
        ranks = (visible.long().cumsum(-1) - 1).clamp_min_(0) // self.pool_size
        tail = ranks >= counts.unsqueeze(-1)
        return visible & (tail | selected.gather(-1, ranks.clamp_max_(scores.size(-1) - 1)))

    @torch.no_grad()
    def forward(self, hidden_states: Tensor, position_embeddings: tuple, attention_mask: Tensor | None = None,
                cache: Any = None, *, actual_seq_len: tuple[int, ...] | None = None,
                cp: CPContext | None = None) -> Tensor:
        """Use the parent for packed routes and batch HF selection for explicit masks."""
        if cache is not None:
            raise ValueError("Qwen4 Exp training requires use_cache=False")
        if attention_mask is None:
            return super().forward(hidden_states, position_embeddings, actual_seq_len=actual_seq_len)
        if actual_seq_len is not None:
            raise ValueError("Explicit QSA masks cannot be combined with packed sequence lengths")
        selected = self._selection(hidden_states, position_embeddings, attention_mask, cp)
        if _ADDITIVE_INDEXER and attention_mask.is_floating_point():
            return torch.where(selected, attention_mask.new_zeros(()), torch.finfo(attention_mask.dtype).min)
        return selected

    def _selection(self, hidden_states: Tensor, position_embeddings: tuple, attention_mask: Tensor,
                   cp: CPContext | None) -> Tensor:
        """Compute boolean membership independently of the HF mask representation."""
        batch, local_length, _ = hidden_states.shape
        length = attention_mask.size(-1)
        offset = cp.rank * local_length if cp is not None else 0
        mask = attention_mask[:, 0].expand(batch, -1, -1)
        visible = mask if mask.dtype == torch.bool else mask == 0
        counts = visible.sum(-1) // self.pool_size
        active = counts > self.topk // self.pool_size
        # Local rows may be entirely padding. All ranks must still supply index keys.
        if length // self.pool_size <= self.topk // self.pool_size or (cp is None and not active.any()):
            return visible.unsqueeze(1)
        positions = tuple(x.expand(batch, -1, -1) for x in position_embeddings)
        query, keys = self.project_raw(hidden_states)
        if cp is not None:
            keys = cp.gather_sequence(keys.contiguous())[0]
            if not active.any():
                return visible.unsqueeze(1)
        local_positions = tuple(x[:, offset:offset + local_length] for x in positions)
        query = self.q_layernorm(query.unflatten(-1, (self.n_heads, self.head_dim)))
        query = hf.apply_rotary_pos_emb(query, cos=local_positions[0], sin=local_positions[1],
                                          unsqueeze_dim=2)
        valid = visible.any(1)
        if torch.equal(visible, valid[:, None, :].expand_as(visible).tril(diagonal=offset)):
            pooled = self._pool_keys(keys, positions, valid)
            return self._select(query, pooled, visible, counts).unsqueeze(1)

        # Arbitrary visibility may change block membership for every query.
        # Limit temporary key storage while batching the rows that need top-k.
        result = visible.clone()
        tile = max(1, (1 << 22) // (length * self.head_dim))
        for rows in active.nonzero().split(tile):
            b, t = rows.unbind(1)
            allowed = visible[b, t]
            pooled = self._pool_keys(keys[b], tuple(x[b] for x in positions), allowed)
            selected = self._select(query[b, t].unsqueeze(1), pooled, allowed[:, None], counts[b, t, None])
            result[b, t] = selected.squeeze(1)
        return result.unsqueeze(1)


class _SparseAttention(_HistoryAttention, CPQwenSparseAttentionModule):
    """Run shared QSA only where its causal mask exactly matches the caller."""

    def __init__(self, config: hf.Qwen4ExpTextConfig, layer_idx: int) -> None:
        # The native sequence binding owns this whole subtree. Adopt the HF
        # weights without registering nested sharding families for the norms.
        source = hf.Qwen4ExpTextAttention(config, layer_idx)
        source.q_norm = OffsetRMSNormModule(module=source.q_norm)
        source.k_norm = OffsetRMSNormModule(module=source.k_norm)
        source.indexer.q_layernorm = OffsetRMSNormModule(module=source.indexer.q_layernorm)
        source.indexer.k_layernorm = OffsetRMSNormModule(module=source.indexer.k_layernorm)
        super().__init__(module=source, indexer_loss_coeff=getattr(config, "indexer_loss_coeff", 0.0))
        self.indexer = _MaskedIndexer(module=self.indexer)
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

    def bind_parallel(self, binding: Any) -> None:
        """Use the model's replicated head layout and the public CP attention protocol."""
        super().bind_parallel(binding)
        self.cp_context = self.cp

    @staticmethod
    def _is_causal(mask: Tensor | None, length: int) -> bool:
        if mask is None:
            return True
        if mask.shape[-2:] != (length, length):
            return False
        causal = torch.ones((length, length), dtype=torch.bool, device=mask.device).tril()
        if mask.is_floating_point():
            causal = torch.zeros_like(causal, dtype=mask.dtype).masked_fill(~causal, torch.finfo(mask.dtype).min)
        return torch.equal(mask, causal.expand_as(mask))

    def _attend(self, hidden: Tensor, position_embeddings: tuple, attention_mask: Tensor | None,
                cache: Any = None, **kwargs: Any) -> tuple:
        """Use block-sparse kernels for causal inputs and preserve custom visibility otherwise."""
        length = hidden.shape[1] * (self.cp.size if self.cp is not None else 1)
        if cache is not None or kwargs.pop("past_key_values", None) is not None:
            raise ValueError("Qwen4 Exp training requires use_cache=False")
        if attention_mask is None or (not kwargs.get("output_attentions") and self._is_causal(attention_mask, length)):
            boundaries = {key: kwargs[key] for key in
                          ("actual_seq_len", "cu_seq_lens", "cu_seq_lens_q", "cu_seq_lens_k")
                          if kwargs.get(key) is not None}
            if self.cp is None:
                return QwenSparseAttentionModule.forward(self, hidden, position_embeddings, **boundaries)
            positions = tuple(local_slice(x, self.cp) for x in position_embeddings)
            return CPQwenSparseAttentionModule.forward(self, hidden, positions, **boundaries)
        if self.training and self.indexer_loss_coeff:
            raise ValueError("Indexer KL requires causal visibility without padding or custom masks")
        if self.cp is None:
            return hf.Qwen4ExpTextAttention.forward(self, hidden, position_embeddings, attention_mask, **kwargs)
        return self._masked_cp(hidden, position_embeddings, attention_mask, **kwargs)

    def _masked_cp(self, hidden: Tensor, positions: tuple, mask: Tensor, **kwargs: Any) -> tuple:
        """Keep global key coordinates but select and attend only the local query rows."""
        length = hidden.shape[1]
        if mask.size(-2) == 1:
            mask = mask.expand(*mask.shape[:-2], length, mask.shape[-1])
        else:
            mask = mask.narrow(-2, self.cp.rank * length, length)
        selected = self.indexer(hidden, positions, mask, cp=self.cp)
        if mask.dtype == torch.bool:
            mask = mask & selected
        elif selected.is_floating_point():
            mask = mask + selected
        else:
            mask = mask.masked_fill(~selected, torch.finfo(mask.dtype).min)
        local_positions = tuple(local_slice(x, self.cp) for x in positions)
        query, gate = self.project_query(hidden, local_positions)
        key, value = self.project_key_value(hidden, local_positions)
        bank = self.cp.gather_sequence(torch.cat((key, value), dim=-1))[0]
        key, value = bank.chunk(2, dim=-1)
        attention = hf.ALL_ATTENTION_FUNCTIONS.get_interface(
            getattr(self.config, "_attn_implementation", None), hf.eager_attention_forward,
        )
        output, weights = attention(
            self, query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), mask,
            dropout=0.0, scaling=self.scaling, **kwargs,
        )
        return self.project_output(output, gate), weights


class _StreamNorm(hf.Qwen4ExpTextRMSNorm):
    """Normalize residual streams separately before applying their own offsets."""

    def forward(self, x: Tensor) -> Tensor:
        """Preserve the FP32 affine operation across all channels."""
        groups = x.float().unflatten(-1, (-1, self.group_size))
        normalized = rms_norm_fp32_affine(groups, groups.new_ones(self.group_size), self.eps)
        return (normalized.flatten(-2) * (1.0 + self.weight.float())).to(x.dtype)


class Qwen4ExpTextPLELayer(_SequenceHistory, hf.Qwen4ExpTextPLELayer):
    """Preserve n-gram and dilated convolution history even for short, padded shards."""

    def __init__(self, config: hf.Qwen4ExpTextConfig, layer_idx: int, ple_layer_index: int) -> None:
        """Replace the PLE norms with stream-aware normalization."""
        super().__init__(config, layer_idx, ple_layer_index)
        for name in ("norm_key", "norm_query", "norm_conv"):
            setattr(self, name, _StreamNorm(self.hc_count * self.hidden_size, self.hidden_size, config.rms_norm_eps))

    def _short_conv(self, hidden_states: Tensor, cache: Any) -> Tensor:
        # Each residue modulo dilation is an independent causal stream.
        if cache is not None or hidden_states.dtype not in (torch.float16, torch.bfloat16):
            return super()._short_conv(hidden_states, cache)
        batch, length, width = hidden_states.shape
        dilation = self.conv1d.dilation[0]
        padded = torch.nn.functional.pad(hidden_states, (0, 0, 0, -length % dilation))
        streams = padded.view(batch, -1, dilation, width).transpose(1, 2).flatten(0, 1).contiguous()
        output = causal_conv1d(streams, self.conv1d.weight, self.conv1d.bias)
        return output.view(batch, dilation, -1, width).transpose(1, 2).flatten(1, 2)[:, :length]

    def forward(self, hidden_states: Tensor, input_ids: Tensor, cache: Any = None,
                conv_mask: Tensor | None = None) -> Tensor:
        """Restore the local padding mask to the same length as the global token IDs."""
        if self.sp is not None:
            hidden_states = self.sp.gather_sequence(hidden_states)[0]
        if self.cp is None:
            output = super().forward(hidden_states, input_ids, cache, conv_mask=conv_mask)
        else:
            output = self._forward_cp(hidden_states, input_ids, cache, conv_mask)
        return local_slice(output, self.sp) if self.sp is not None else output

    def _forward_cp(self, hidden: Tensor, ids: Tensor, cache: Any, mask: Tensor | None) -> Tensor:
        """Recompute only preceding convolution rows and their n-gram context."""
        cp = self.cp
        length = hidden.shape[1]
        width = self.short_conv_state_len + self.ple_embedding.context_len
        if cache is not None or length < width:
            # A single predecessor cannot supply the complete causal neighborhood.
            full = self.gather_history(hidden)[0]
            full_mask = cp.gather_sequence(mask)[0] if mask is not None else None
            return local_slice(super().forward(full, ids, cache, conv_mask=full_mask), cp)
        start = cp.rank * length
        prefix = width if cp.rank else 0
        if width:
            tails = (hidden,)
            if mask is not None:
                tails += (mask[:, -width:, None].to(hidden.dtype),)
            halo = exchange_convolution_halo(tails, width, cp.mesh, cp.rank, cp.size)
            # Keep rank zero on the same backward collective via an empty prefix.
            hidden = torch.cat((halo[:, :prefix, :hidden.size(-1)], hidden), dim=1)
            if mask is not None:
                mask = torch.cat((halo[:, :prefix, -1].to(mask.dtype), mask), dim=1)
        window_ids = ids[:, start - prefix:start + length]
        return super().forward(hidden, window_ids, None, conv_mask=mask)[:, prefix:].contiguous()


class Qwen4ExpTextDecoderLayer(hf.Qwen4ExpTextDecoderLayer):
    """Reuse the HF residual and injection sequence around parallel components."""

    def __init__(self, config: hf.Qwen4ExpTextConfig, layer_idx: int, context: dict | None = None) -> None:
        """Construct the final training attention and expert modules."""
        GradientCheckpointingLayer.__init__(self)  # pylint: disable=non-parent-init-called
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = build_gated_delta_net(config, layer_idx, context=context)
        else:
            attention = _SparseAttention if getattr(config, "sparse_attention", False) else Qwen4ExpTextAttention
            self.self_attn = attention(config, layer_idx)
        self.mlp = Qwen4ExpTextSparseMoeBlock(config, context)
        self.ple = None
        if layer_idx + 1 in config.ple_layer_ids:
            self.ple = Qwen4ExpTextPLELayer(config, layer_idx, config.ple_layer_ids.index(layer_idx + 1))
        self.attn_hyper_connection = build_residual(config)
        self.mlp_hyper_connection = build_residual(config)


@dataclass
class DraftInputs:
    """Carry differentiable activations for one call without hooks or module-global caches."""

    streams: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    mask: torch.Tensor | None = None


class Qwen4ExpMultiTokenPrediction(DecoderInitialization, Qwen4ExpPreTrainedModel):
    """Predict one extra token from the decoder's pre-mixer streams and next-token embedding."""

    def __init__(self, config: Qwen4ExpTextConfig, *, context: dict | None = None) -> None:
        """Construct the draft layer and its independently parameterized residual mixer."""
        self.cp = sequence_context(context)
        self.sp = None
        draft = deepcopy(config)
        draft.num_hidden_layers = 1
        draft.layer_types = ["indexed_attention"]
        draft.ple_layer_ids = []
        draft.rope_parameters["rope_theta"] = config.mtp["rope_theta"]
        draft._experts_implementation = "eager"  # pylint: disable=protected-access
        super().__init__(draft)
        width = config.hidden_size
        self.pre_fc_norm_hidden = OffsetRMSNorm(hidden_size=config.hc_count * width, eps=config.rms_norm_eps)
        self.pre_fc_norm_embedding = OffsetRMSNorm(hidden_size=width, eps=config.rms_norm_eps)
        self.fc_embedding = nn.Linear(width, width, bias=False)
        self.fc_hidden = nn.Linear(width, width, bias=False)
        self.layers = nn.ModuleList([Qwen4ExpTextDecoderLayer(draft, 0, context=context)])
        self.hyper_connection_mixer = build_residual(draft, use_combine=False)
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
        if self.sp is not None:
            next_embeddings = local_slice(next_embeddings, self.sp)
        streams = self.pre_fc_norm_hidden(hidden_states).unflatten(-1, (-1, self.config.hidden_size))
        next_embeddings = self.fc_embedding(self.pre_fc_norm_embedding(next_embeddings))
        hidden_states = (self.fc_hidden(streams) + next_embeddings.unsqueeze(-2)).flatten(-2)
        rope = self.rotary_emb(hidden_states, position_ids)
        hidden_states = self.layers[0](hidden_states, position_embeddings=rope, attention_mask=attention_mask)
        output = self.hyper_connection_mixer(hidden_states)
        return head_input(output, self.cp, self.sp)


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
        self.blocks = nn.ModuleList(Qwen4ExpVisionBlock(config, layer_idx=i) for i in range(config.depth))
        self.merger = hf.Qwen4ExpVisionPatchMerger(config)
        self.gradient_checkpointing = False
        self.post_init()


class Qwen4ExpTextModel(Qwen4ExpCheckpointMixin, DecoderInitialization, hf.Qwen4ExpTextModel):
    """Partition the decoder after global position, mask and media preparation."""

    def __init__(self, config: hf.Qwen4ExpTextConfig, *, context: dict | None = None) -> None:
        """Construct each decoder and its expert table once."""
        Qwen4ExpPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        if config.attention_dropout:
            config.sparse_attention = False
        if getattr(config, "indexer_loss_coeff", 0.0) and not getattr(config, "sparse_attention", False):
            raise ValueError("Indexer KL requires sparse_attention and zero attention dropout")
        self.cp = sequence_context(context)
        self.sp = None
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            Qwen4ExpTextDecoderLayer(config, i, context) for i in range(config.num_hidden_layers)
        )
        self.rotary_emb = hf.Qwen4ExpTextRotaryEmbedding(config)
        self.hyper_connection_mixer = build_residual(config, use_combine=False)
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

        # Shifted labels and loss normalization belong to the enclosing HF head.
        kwargs.pop("shift_labels", None)
        kwargs.pop("num_items_in_batch", None)
        packed = any(kwargs.get(key) is not None for key in
                     ("actual_seq_len", "cu_seq_lens", "cu_seq_lens_q", "cu_seq_lens_k"))
        if packed and (self.config.ple_layer_ids or "linear_attention" in self.config.layer_types
                       or not getattr(self.config, "sparse_attention", False) or attention_mask is not None):
            raise ValueError("Packed input requires QSA-only layers without PLE or a custom mask")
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
        gather_optional_outputs(outputs, self.cp, self.sp)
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
        if attention_mask is None and getattr(self.config, "sparse_attention", False):
            return {"indexed_attention": None, "linear_attention": None}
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
        """Build global positions before splitting decoder inputs across ranks."""
        rope = self.rotary_emb(embeddings, positions)
        if self.sp is not None:
            embeddings = local_slice(embeddings, self.sp)
        hidden = embeddings.repeat(1, 1, self.config.hc_count)
        for layer in self.layers:
            hidden = layer(hidden, position_embeddings=rope, attention_mask=mask, conv_mask=conv_mask,
                           ple_input_ids=ple_input_ids, **kwargs)
        if draft is not None:
            draft.streams, draft.positions, draft.mask = hidden, positions, mask
        hidden = self.hyper_connection_mixer(hidden)
        hidden = head_input(hidden, self.cp, self.sp)
        return MoeModelOutputWithPast(last_hidden_state=hidden)


class _Qwen4ExpLMHead(Qwen4ExpCheckpointMixin):
    """Shared loss for the two Transformers language modeling heads."""

    _from_config: Callable[..., _Qwen4ExpLMHead]
    loss_mesh: Any = None

    @classmethod
    def from_config(cls, config: hf.Qwen4ExpConfig | hf.Qwen4ExpTextConfig, **kwargs: Any) -> _Qwen4ExpLMHead:
        """Apply training options that HF config loading ignores when absent from a checkpoint.

        Args:
            config: Text or multimodal checkpoint configuration.
            **kwargs: Decoder overrides, optional draft weight and Transformers construction arguments.
        """
        text = config.get_text_config()
        for name in ("sparse_attention", "indexer_loss_coeff"):
            if name in kwargs:
                setattr(text, name, kwargs.pop(name))
        if "mtp_loss_weight" in kwargs:
            config.hp_mtp_loss_weight = kwargs.pop("mtp_loss_weight")
        return cls._from_config(config, **kwargs)

    def sharded_loss(self, *args: Any, **kwargs: Any) -> Tensor:
        """Use the Trainer's vocabulary-parallel CE for direct model calls as well."""
        with loss_parallel(mesh=self.loss_mesh):
            return causal_lm_loss_parallel(*args, **kwargs).reshape(())


class Qwen4ExpForCausalLM(_Qwen4ExpLMHead, hf.Qwen4ExpForCausalLM):
    """Use the parallel text decoder with the HF causal LM head and loss."""

    def __init__(self, config: hf.Qwen4ExpTextConfig, *, context: dict | None = None) -> None:
        """Retain the HF tying and router contracts."""
        Qwen4ExpPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        if not hasattr(config, "sparse_attention"):
            config.sparse_attention = True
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


class Qwen4ExpForConditionalGeneration(_Qwen4ExpLMHead, hf.Qwen4ExpForConditionalGeneration):
    """HF conditional generation with an optional training-only draft loss."""

    def __init__(self, config: hf.Qwen4ExpConfig, *, context: dict | None = None) -> None:
        """Enable one shared-embedding draft layer only when explicitly requested."""
        Qwen4ExpPreTrainedModel.__init__(self, config)  # pylint: disable=non-parent-init-called
        text = config.text_config
        self.model = Qwen4ExpModel(config, context=context)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        self.loss_mesh = None
        self.mtp_weight = getattr(config, "hp_mtp_loss_weight", 0.0)
        if self.mtp_weight:
            if getattr(text, "mtp_num_hidden_layers", 0) != 1 or text.mtp_use_dedicated_embeddings:
                raise ValueError("Qwen4 Exp MTP requires one draft layer with shared embeddings")
            self.mtp = Qwen4ExpMultiTokenPrediction(text, context=context)
        self.post_init()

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
        #lizard forgive(cyclomatic_complexity)
        if cache is not None or kwargs.get("use_cache"):
            raise ValueError("Qwen4 Exp training requires use_cache=False")
        media = (pixel_values, pixel_values_videos, mm_encoder_outputs)
        if kwargs.get("encoder_parallel_plan") is not None and any(value is not None for value in media):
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
            # Shift after the head reconstructs the sequence, never drop tokens from each SP shard.
            if self.loss_mesh is not None:
                targets = F.pad(labels[:, 2:], (0, 2), value=-100)
                loss = self.loss_function(
                    self.lm_head(hidden), labels, self.config.text_config.vocab_size,
                    shift_labels=targets, num_items_in_batch=targets.ne(-100).sum().clamp_min(1),
                )
            else:
                logits = self.lm_head(hidden)[:, :-2] if self.model.language_model.sp else self.lm_head(hidden[:, :-2])
                targets = labels[:, 2:].reshape(-1)
                loss = F.cross_entropy(logits.flatten(0, 1).float(), targets, reduction="sum")
                loss = loss / targets.ne(-100).sum().clamp_min(1)
            result.loss = result.loss + self.mtp_weight * loss
        return result


class Qwen4ExpVisionBlock(hf.Qwen4ExpVisionBlock):
    """Use the direct-build encoder-parallel-capable attention backend."""

    def __init__(self, config: hf.Qwen4ExpVisionConfig, layer_idx: int = 0) -> None:
        """Build the vision block with a direct encoder-parallel attention child."""
        super().__init__(config)
        self.attn = build_vision_attention(
            config=config,
            module_fqn=f"model.visual.blocks.{layer_idx}.attn",
        )


class Qwen4ExpVisionPatchProjection(nn.Conv3d):
    """Evaluate one full-patch convolution per sample as a matrix multiplication.

    The input contains already extracted, non-overlapping patches. Keeping the
    Conv3d parameter shape preserves checkpoints and initialization, while the
    linear operation avoids the accelerator's general convolution backward.
    """

    def __init__(self, in_channels: int, embed_dim: int, kernel_size: tuple[int, int, int]) -> None:
        """Construct the released five-dimensional kernel and projection bias."""
        super().__init__(in_channels, embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Project [N,C,T,H,W] full patches to [N,D,1,1,1].

        Args:
            patches: Independent full spatiotemporal patches.
        """
        if patches.ndim != 5 or tuple(patches.shape[1:]) != (self.in_channels, *self.kernel_size):
            raise ValueError("patch projection expects one complete [C,T,H,W] kernel per sample")
        projected = F.linear(patches.flatten(1), self.weight.flatten(1), self.bias)  # pylint: disable=not-callable
        return projected[:, :, None, None, None]


class Qwen4ExpVisionPatchEmbed(hf.Qwen4ExpVisionPatchEmbed):
    """Keep the HF patch contract and construct the full-patch projection directly."""

    def __init__(self, config: hf.Qwen4ExpVisionConfig) -> None:
        """Use one projection with the original five-dimensional checkpoint shape."""
        nn.Module.__init__(self)  # pylint: disable=non-parent-init-called
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = Qwen4ExpVisionPatchProjection(self.in_channels, self.embed_dim, kernel)


def _apply_config_overrides(target: Any, overrides: Mapping[str, Any]) -> None:
    """Recursively apply recipe config overrides to a HuggingFace config object."""
    for key, value in overrides.items():
        if isinstance(value, Mapping) and hasattr(target, key):
            child = getattr(target, key)
            if hasattr(child, "__dict__"):
                _apply_config_overrides(child, value)
                continue
        setattr(target, key, value)


def _link_checkpoint_files(source: Path, target: Path) -> None:
    """Populate a temporary config directory with hard/symbolic links to weights and assets."""
    for current, _, files in os.walk(source):
        current_path = Path(current)
        relative = current_path.relative_to(source)
        destination = target / relative
        destination.mkdir(parents=True, exist_ok=True)
        for name in files:
            if relative == Path(".") and name == "config.json":
                continue
            src = current_path / name
            dst = destination / name
            try:
                os.link(src, dst)
            except OSError:
                try:
                    os.symlink(src, dst)
                except OSError:
                    shutil.copy2(src, dst)


@dataclass(frozen=True)
class _ModelOptions:
    """Training switches applied to a Qwen4 Exp HF config."""

    mtp_loss_weight: float
    sparse_attention: bool
    indexer_loss_coeff: float


@dataclass(frozen=True)
class _ModelFamily:
    """Loader, HyperParallel factory and config adjustment for one model family."""

    loader: type[Any]
    factory: type[nn.Module]
    configure: Callable[[Any, _ModelOptions], None]


def _configure_text_family(hf_config: Any, options: _ModelOptions) -> None:
    """Apply text-only training switches to a Qwen4 Exp text config."""
    hf_config.architectures = ["Qwen4ExpForCausalLM"]
    hf_config.use_cache = False
    hf_config.indexer_loss_coeff = options.indexer_loss_coeff


def _configure_multimodal_family(hf_config: Any, options: _ModelOptions) -> None:
    """Apply multimodal training switches to the text sub-config."""
    hf_config.hp_mtp_loss_weight = options.mtp_loss_weight
    text_config = hf_config.text_config
    text_config.use_cache = False
    text_config.sparse_attention = options.sparse_attention and not text_config.attention_dropout
    if options.indexer_loss_coeff and not text_config.sparse_attention:
        raise ValueError("Indexer KL requires sparse_attention and zero attention dropout")
    text_config.indexer_loss_coeff = options.indexer_loss_coeff


_MODEL_FAMILIES: dict[str, _ModelFamily] = {
    "text": _ModelFamily(
        loader=HyperAutoModelForCausalLM,
        factory=Qwen4ExpForCausalLM,
        configure=_configure_text_family,
    ),
    "multimodal": _ModelFamily(
        loader=HyperAutoModelForImageTextToText,
        factory=Qwen4ExpForConditionalGeneration,
        configure=_configure_multimodal_family,
    ),
}


def _select_model_family(
    pretrained_model_name_or_path: str,
    task: str,
    config_overrides: Mapping[str, Any] | None,
    kwargs: Mapping[str, Any],
) -> tuple[Any, _ModelFamily]:
    """Load the HF config, apply recipe overrides and resolve the model family."""
    config_options = {
        key: kwargs[key]
        for key in ("cache_dir", "local_files_only", "revision", "subfolder", "token", "trust_remote_code")
        if key in kwargs
    }
    hf_config = AutoConfig.from_pretrained(pretrained_model_name_or_path, **config_options)
    if config_overrides:
        _apply_config_overrides(hf_config, config_overrides)
    if task != "auto":
        return hf_config, _MODEL_FAMILIES[task]
    text_config_cls = getattr(hf, "Qwen4ExpTextConfig", None)
    architectures = list(getattr(hf_config, "architectures", None) or [])
    is_text = (
        getattr(hf_config, "model_type", None) == "qwen4_exp_text"
        or "Qwen4ExpForCausalLM" in architectures
        or (text_config_cls is not None and isinstance(hf_config, text_config_cls))
    )
    return hf_config, _MODEL_FAMILIES["text" if is_text else "multimodal"]


@contextmanager
def _prepared_pretrained_source(pretrained_model_name_or_path: str, hf_config: Any) -> Iterator[str]:
    """Yield a checkpoint path whose config.json reflects in-memory overrides."""
    source = Path(pretrained_model_name_or_path).expanduser()
    if not source.is_dir():
        yield pretrained_model_name_or_path
        return
    with tempfile.TemporaryDirectory(prefix="qwen4_exp_load_") as temporary:
        target = Path(temporary)
        hf_config.save_pretrained(target)
        _link_checkpoint_files(source, target)
        yield str(target)


def load_model(
    pretrained_model_name_or_path: str,
    *,
    force_hf: bool = False,
    task: str = "auto",
    load_base_model: bool = True,
    mtp_loss_weight: float = 0.0,
    sparse_attention: bool = True,
    indexer_loss_coeff: float = 0.0,
    config: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> nn.Module:
    """Load a Qwen4 Exp multimodal or text model through the shared adapter path.

    Args:
        pretrained_model_name_or_path: Local HF directory or Hub id with config and optional weights.
        force_hf: Load the native Transformers implementation instead of the HyperParallel wrapper.
        task: ``auto``, ``multimodal``, or ``text`` model family selection.
        load_base_model: Load weights with ``from_pretrained``; set false for config-only initialization.
        mtp_loss_weight: Optional draft objective weight for the multimodal model.
        sparse_attention: Use the shared QSA implementation on causal multimodal batches.
        indexer_loss_coeff: Optional QSA auxiliary objective.
        config: Optional nested config overrides, e.g. ``{"text_config": {"hidden_size": 256}}``.
        **kwargs: HyperAutoModel initialization and distributed settings.
    """
    if task not in ("auto", "multimodal", "text"):
        raise ValueError("task must be auto, multimodal or text")
    if force_hf and not load_base_model:
        raise ValueError("force_hf requires load_base_model=True")

    # 1. Select the model family from the loaded HF config.
    hf_config, family = _select_model_family(pretrained_model_name_or_path, task, config, kwargs)
    # 2. Adjust the config for the selected family and training switches.
    family.configure(
        hf_config,
        _ModelOptions(
            mtp_loss_weight=mtp_loss_weight,
            sparse_attention=sparse_attention,
            indexer_loss_coeff=indexer_loss_coeff,
        ),
    )
    # 3. Resolve the load source: config-only build or a pretrained checkpoint.
    if not load_base_model:
        kwargs.setdefault("model_factory", family.factory)
        return family.loader.from_config(hf_config, **kwargs)
    if not force_hf:
        kwargs.setdefault("model_factory", family.factory)
    # 4. Load from the resolved checkpoint source.
    with _prepared_pretrained_source(pretrained_model_name_or_path, hf_config) as source:
        return family.loader.from_pretrained(source, force_hf=force_hf, **kwargs)


__all__ = [
    "DraftInputs",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpModel",
    "Qwen4ExpMultiTokenPrediction",
    "Qwen4ExpTextDecoderLayer",
    "Qwen4ExpTextModel",
    "Qwen4ExpVisionBlock",
    "Qwen4ExpVisionModel",
    "load_model",
]
