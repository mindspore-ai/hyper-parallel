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
"""Qwen4 decoder components with contiguous CP intervals and routed experts."""

from __future__ import annotations

import math
from typing import Any, Callable

import torch
import transformers
from packaging.version import Version
from torch import Tensor, nn
from transformers import initialization as init
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

from hyper_parallel.components.functional.gated_residual import gated_residual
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
from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNormModule
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsModule,
)
from hyper_parallel.components.ops import causal_conv1d, rms_norm_fp32_affine
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.distributed.context_parallel.cp_context import CPContext

from .gated_delta_net import build_gated_delta_net
from .moe import Qwen4ExpTextSparseMoeBlock
from .sequence import local_slice


class _AutoGatedResidual(GatedResidualModule):
    """Choose the mixer from the actual execution tensors after meta initialization."""

    def forward(self, hyper_input: Tensor) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        """Keep the residual stream in its original dtype when only the mixer uses AscendC."""
        if hyper_input.device.type != "npu":
            return super().forward(hyper_input)
        down = self.input_mix_weight_down.weight
        dtype = hyper_input.dtype
        if dtype == torch.float32:
            dtype = torch.get_autocast_dtype("npu") if torch.is_autocast_enabled("npu") else down.dtype
        if dtype not in (torch.bfloat16, torch.float16):
            return super().forward(hyper_input)
        mixed, injection = gated_residual(
            hyper_input.to(dtype), down, self.input_mix_weight_up.weight,
            self.block_inject_weight.weight if self.use_combine else None,
            channels=self.hc_count, gamma=self.hc_norm.weight, eps=self.hc_norm.eps, backend="ascendc",
        )
        mixed = mixed.to(hyper_input.dtype)
        if not self.use_combine:
            return mixed
        if injection is None:
            raise RuntimeError("GatedResidual combine requires injection weights")
        return mixed, hyper_input, injection.to(hyper_input.dtype)


def build_residual(config: hf.Qwen4ExpTextConfig, *, use_combine: bool = True) -> GatedResidualModule:
    """Keep HF's zero-offset gamma initialization during meta materialization."""
    source = hf.Qwen4ExpTextGatedResidual(config, use_combine=use_combine)
    if getattr(config, "gated_residual_backend", None) == "auto":
        # Adopt the HF weights with the shared module's eager fallback, without mutating the text config.
        return _AutoGatedResidual(module=source)
    source.config = config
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
