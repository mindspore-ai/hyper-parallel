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
"""Qwen pooled sparse attention with shared eager/fused math and trainable indexing."""
from __future__ import annotations

from math import isfinite
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.modules.linear import Linear
from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNorm

from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale
from hyper_parallel.components.ops import prepare_block_routes, pooled_attention_kl, block_sparse_attention, rope
from hyper_parallel.components.csa_layout import CSATNDPlan, causal_prefix_plan
from ..compressed_sparse_attention2.document_layout import packed_lengths, document_ranges
from .qsa_indexer import QSAIndexer


def validate_training_options(loss_coeff: float) -> None:
    """Check scalar options independently of the selected kernel implementation."""
    if isinstance(loss_coeff, bool) or not isinstance(loss_coeff, (int, float)):
        raise TypeError('indexer_loss_coeff must be a real scalar')
    if not isfinite(loss_coeff) or loss_coeff < 0:
        raise ValueError('indexer_loss_coeff must be finite and nonnegative')


class QwenSparseAttentionModule(nn.Module):
    """Complete local QSA; kernel selection comes from the existing ops configuration."""

    def __init__(self, *, config: Any = None, module: nn.Module | None = None, layer_idx: int = 0,
                 indexer_loss_coeff: float = 0.0) -> None:
        """Build local training math or adopt a compatible source without copying Parameters."""
        super().__init__()
        if (config is None) == (module is None):
            raise ValueError('provide exactly one of config or module')
        validate_training_options(indexer_loss_coeff)
        self.config = module.config if module is not None else config
        self.layer_idx = getattr(module, 'layer_idx', layer_idx)
        config = self.config
        self.num_heads, self.num_kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.head_dim = getattr(config, 'head_dim', config.hidden_size // self.num_heads)
        if min(self.num_heads, self.num_kv_heads, self.head_dim) < 1 or self.num_heads % self.num_kv_heads:
            raise ValueError('QSA requires positive dimensions and whole Q/KV groups')
        if getattr(config, 'attention_dropout', 0.0):
            raise ValueError('QSA currently requires attention_dropout=0')
        self.scaling = self.head_dim ** -0.5
        self.indexer_loss_coeff = float(indexer_loss_coeff)
        if module is None:
            bias = getattr(config, 'attention_bias', False)
            self.q_proj = Linear.from_shape(
                config.hidden_size,
                2 * self.num_heads * self.head_dim,
                bias=bias,
                name='q_proj',
            )
            self.k_proj = Linear.from_shape(
                config.hidden_size,
                self.num_kv_heads * self.head_dim,
                bias=bias,
                name='k_proj',
            )
            self.v_proj = Linear.from_shape(
                config.hidden_size,
                self.num_kv_heads * self.head_dim,
                bias=bias,
                name='v_proj',
            )
            self.o_proj = Linear.from_shape(
                self.num_heads * self.head_dim,
                config.hidden_size,
                bias=bias,
                name='o_proj',
            )
            self.q_norm = OffsetRMSNorm(dim=self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = OffsetRMSNorm(dim=self.head_dim, eps=config.rms_norm_eps)
            self.indexer = QSAIndexer(config=config)
            self.reset_parameters()
        else:
            for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'q_norm', 'k_norm'):
                setattr(self, name, getattr(module, name))
            self.indexer = QSAIndexer(module=module.indexer)
            self.scaling = module.scaling
            self.training = module.training
        expected = {'q_proj': (2*self.num_heads*self.head_dim, config.hidden_size),
                    'k_proj': (self.num_kv_heads*self.head_dim, config.hidden_size),
                    'v_proj': (self.num_kv_heads*self.head_dim, config.hidden_size),
                    'o_proj': (config.hidden_size, self.num_heads*self.head_dim)}
        if any(tuple(getattr(self, name).weight.shape) != shape for name, shape in expected.items()):
            raise ValueError('QSA source projections do not match the configured heads and gate')

    def reset_parameters(self) -> None:
        """Initialize new/meta-materialized parameters with Qwen offset-scale semantics."""
        for child in self.modules():
            if isinstance(child, nn.Linear):
                nn.init.normal_(child.weight, std=getattr(self.config, 'initializer_range', 0.02))
                if child.bias is not None:
                    nn.init.zeros_(child.bias)
        for norm in (self.q_norm, self.k_norm, self.indexer.q_layernorm, self.indexer.k_layernorm):
            nn.init.zeros_(norm.weight)

    @staticmethod
    def make_transforms() -> list:
        """Keep the source checkpoint's parameter names and representations."""
        return []

    def project_attention_inputs(self, hidden_states: torch.Tensor,
                                 position_embeddings: tuple[torch.Tensor, torch.Tensor]) -> tuple:
        """Prepare main Q/K/V and a single differentiable indexer projection."""
        positions = self.prepare_positions(hidden_states, position_embeddings)
        query, gate = self.project_query(hidden_states, positions)
        key, value = self.project_key_value(hidden_states, positions)
        index_query, index_key = self.indexer.project(hidden_states, positions)
        return query, key, value, gate, index_query, index_key, positions

    @staticmethod
    def prepare_positions(hidden_states: torch.Tensor,
                          position_embeddings: tuple[torch.Tensor, torch.Tensor]) -> tuple:
        """Validate and broadcast the caller's token positions without changing document semantics."""
        batch, length = hidden_states.shape[:2]
        cos, sin = position_embeddings
        if cos.shape != sin.shape or cos.ndim != 3 or cos.shape[:2] not in ((1, length), (batch, length)):
            raise ValueError('QSA cos/sin must have matching [B or 1,S,rotary_dim] shapes')
        return cos.expand(batch, -1, -1), sin.expand(batch, -1, -1)

    def project_query(self, hidden_states: torch.Tensor, positions: tuple) -> tuple:
        """Produce main Q and its output gate without reading any KV bank."""
        batch, length = hidden_states.shape[:2]
        query, gate = self.q_proj(hidden_states).reshape(batch, length, -1, 2*self.head_dim).chunk(2, -1)
        query = rope(self.q_norm(query), positions[0].unsqueeze(2), positions[1].unsqueeze(2)).to(gate.dtype)
        return query, gate

    def project_key_value(self, hidden_states: torch.Tensor, positions: tuple) -> tuple:
        """Produce source-owned main K/V independently of Q."""
        batch, length = hidden_states.shape[:2]
        key = self.k_proj(hidden_states).reshape(batch, length, -1, self.head_dim)
        key = rope(self.k_norm(key), positions[0].unsqueeze(2), positions[1].unsqueeze(2)).to(key.dtype)
        value = self.v_proj(hidden_states).reshape(batch, length, -1, self.head_dim)
        return key, value

    def prepare_attention_inputs(self, hidden_states: torch.Tensor,
                                 position_embeddings: tuple[torch.Tensor, torch.Tensor],
                                 sequence_layout: CSATNDPlan | None = None) -> tuple:
        """Pool and select within the declared document boundaries."""
        query, key, value, gate, index_query, index_key, positions = self.project_attention_inputs(
            hidden_states, position_embeddings)
        pooled = torch.stack([self.indexer.pool(index_key[b], tuple(p[b] for p in positions), sequence_layout)
                              for b in range(hidden_states.shape[0])])
        lengths = None if sequence_layout is None else (sequence_layout.q_lengths, sequence_layout.k_lengths)
        index = prepare_block_routes(index_query, pooled, None, self.indexer.pool_size,
                                     self.indexer.topk, lengths, selection=self.indexer.select_blocks)
        return query, key, value, gate, index

    def run_attention(
        self, inputs: tuple,
    ) -> torch.Tensor:
        """Run sparse attention and connect KL through the shared scaler.

        Args:
            inputs: Main Q/K/V, output gate, and selected-block indexer inputs."""
        query, key, value, _, index = inputs
        output, lse = block_sparse_attention(query, key, value, index.indices, block_size=self.indexer.pool_size,
                                             scale=self.scaling,
                                             sequence_lengths=index.sequence_lengths)
        if self.training and self.indexer_loss_coeff > 0 and torch.is_grad_enabled():
            loss = self.compute_indexer_loss(query, key, lse, index)
            output = aux_loss_auto_scale(output, self.indexer_loss_coeff * loss)
        return output

    def compute_indexer_loss(self, query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor,
                             index: Any) -> torch.Tensor:
        """Train the indexer against the detached main-attention block distribution."""
        return pooled_attention_kl(query, key, lse, index, pool_size=self.indexer.pool_size, scale=self.scaling,
                                  teacher_fn=self.indexer.teacher)

    def project_output(self, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Apply the Qwen elementwise output gate, then the loaded output projection."""
        return self.o_proj((output * gate.sigmoid()).flatten(-2))

    @staticmethod
    def _validate_inputs(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None,
                                  cache: Any, kwargs: dict[str, Any]) -> None:
        """Require host document metadata instead of custom masks or cached decoding."""
        if hidden_states.ndim != 3 or min(hidden_states.shape) < 1:
            raise ValueError('hidden_states must be nonempty [B,S,H]')
        if attention_mask is not None or cache is not None or kwargs.get("use_cache", False):
            raise ValueError('Use cumulative document lengths; custom masks and KV cache are unsupported')
        unsupported = {key for key, value in kwargs.items() if value is not None
                       and key not in ('position_ids', 'input_ids', 'use_cache',
                                       'output_attentions', 'output_router_logits')}
        if unsupported or kwargs.get('output_attentions', False):
            raise ValueError(f'Unsupported options: {sorted(unsupported)}; attention weights unavailable')

    def forward(self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
                attention_mask: torch.Tensor | None = None, cache: Any = None,
                actual_seq_len: tuple[int, ...] | None = None,
                cu_seq_lens: torch.Tensor | tuple[int, ...] | None = None,
                cu_seq_lens_q: torch.Tensor | tuple[int, ...] | None = None,
                cu_seq_lens_k: torch.Tensor | tuple[int, ...] | None = None, **kwargs: Any) -> tuple:
        """Run attention over the supplied documents.

        Args:
            hidden_states: [B,S,H] states or flattened [T,H] states.
            position_embeddings: Cosine/sine tables for the supplied token positions.
            attention_mask: Must be None; document lengths define causal visibility.
            cache: Must be None; KV-cache inference is unsupported.
            actual_seq_len: Cumulative document ends without a leading zero.
            cu_seq_lens: Equivalent cumulative lengths with an optional leading zero.
            cu_seq_lens_q: Query alias of the same full document boundaries.
            cu_seq_lens_k: Key alias; must agree with the query boundaries.
            **kwargs: Supported model call options, checked by input validation."""
        flattened = hidden_states.ndim == 2
        if flattened:
            hidden_states = hidden_states.unsqueeze(0)
            position_embeddings = tuple(p.unsqueeze(0) if p.ndim == 2 else p for p in position_embeddings)
        self._validate_inputs(hidden_states, attention_mask, cache, kwargs)
        ends = packed_lengths(actual_seq_len, cu_seq_lens, cu_seq_lens_q, cu_seq_lens_k,
                              total_tokens=hidden_states.shape[0] * hidden_states.shape[1])
        if ends is None:
            inputs = self.prepare_attention_inputs(hidden_states, position_embeddings)
            attention_output = self.run_attention(inputs)
            output = self.project_output(attention_output, inputs[3])
        else:
            output = self._forward_packed(hidden_states, position_embeddings, ends)
        return output.squeeze(0) if flattened else output, None

    def _forward_packed(self, hidden_states, position_embeddings, ends):
        """Execute packed documents with shared TND boundaries for attention and indexer."""
        batch, length = hidden_states.shape[:2]
        ranges = document_ranges(batch, length, ends)
        cos, sin = position_embeddings
        if cos.shape != sin.shape or cos.ndim != 3 or cos.shape[:2] not in ((1, length), (batch, length)):
            raise ValueError('QSA cos/sin must have matching [B or 1,S,rotary_dim] shapes')
        lengths = tuple(end-start for _, start, end in ranges)
        layout = causal_prefix_plan(lengths, lengths)
        positions = tuple(p.expand(batch, -1, -1).flatten(0, 1).unsqueeze(0) for p in (cos, sin))
        inputs = self.prepare_attention_inputs(hidden_states.flatten(0, 1).unsqueeze(0), positions, layout)
        attention_output = self.run_attention(inputs)
        return self.project_output(attention_output, inputs[3]).reshape_as(hidden_states)
