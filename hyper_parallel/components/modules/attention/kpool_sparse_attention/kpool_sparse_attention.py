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
"""NoPE GLM KPool attention using original-token shared latent KV."""
from __future__ import annotations

from math import isfinite
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale
from hyper_parallel.components.modules.common.rms_norm import RMSNorm
from hyper_parallel.components.ops import prepare_block_routes, pooled_attention_kl, block_sparse_mla
from hyper_parallel.components.ops.impl.block_sparse_attention import block_token_mask
from hyper_parallel.components.functional.sparse_flash_mla import CSATNDPlan, causal_prefix_plan
from ..compressed_sparse_attention2.document_layout import packed_lengths, document_ranges
from .kpool_indexer import KPoolIndexer, validate_budget, export_token_routes, import_block_routes


def validate_training_options(loss_coeff: float) -> None:
    """Check scalar options independently of the selected kernel implementation."""
    if isinstance(loss_coeff, bool) or not isinstance(loss_coeff, (int, float)):
        raise TypeError('indexer_loss_coeff must be a real scalar')
    if not isfinite(loss_coeff) or loss_coeff < 0:
        raise ValueError('indexer_loss_coeff must be finite and nonnegative')


class KPoolSparseAttentionModule(nn.Module):
    """Local KPool with expanded attention or differentiable K/V absorption and indexer KL."""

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
        self._configure_routing(config)
        layout = getattr(config, "kpool_layout", "absorbed")
        if layout not in ("expanded", "absorbed"):
            raise ValueError("kpool_layout must be expanded or absorbed")
        self.absorb_kv = layout == "absorbed"
        self.num_heads, self.qk_head_dim = config.num_attention_heads, config.qk_nope_head_dim
        self.kv_lora_rank, self.v_head_dim = config.kv_lora_rank, config.v_head_dim
        if min(self.num_heads, self.qk_head_dim, self.kv_lora_rank, self.v_head_dim, config.q_lora_rank) < 1:
            raise ValueError('KPool attention dimensions must be positive')
        self.scaling = self.qk_head_dim ** -0.5
        self.indexer_loss_coeff = float(indexer_loss_coeff)
        if module is None:
            bias = getattr(config, 'attention_bias', False)
            self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=bias)
            self.q_a_layernorm = RMSNorm(hidden_size=config.q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads*self.qk_head_dim, bias=False)
            self.kv_a_proj_with_mqa = nn.Linear(config.hidden_size, self.kv_lora_rank, bias=bias)
            self.kv_a_layernorm = RMSNorm(hidden_size=self.kv_lora_rank, eps=config.rms_norm_eps)
            self.kv_b_proj = nn.Linear(self.kv_lora_rank, self.num_heads*(self.qk_head_dim+self.v_head_dim), bias=False)
            self.o_proj = nn.Linear(self.num_heads*self.v_head_dim, config.hidden_size, bias=bias)
            self.indexer = None if self.skip_topk else KPoolIndexer(config=config)
            self.reset_parameters()
        else:
            if (module.indexer is None) != self.skip_topk or module.kv_b_proj.bias is not None:
                raise ValueError('KPool source indexer mode or bias-free KV up-projection does not match config')
            for name in ('q_a_proj', 'q_a_layernorm', 'q_b_proj', 'kv_a_proj_with_mqa',
                         'kv_a_layernorm', 'kv_b_proj', 'o_proj'):
                setattr(self, name, getattr(module, name))
            self.indexer = None if self.skip_topk else KPoolIndexer(module=module.indexer)
            self.scaling = module.scaling
            self.training = module.training
        expected = {'q_a_proj': (config.q_lora_rank, config.hidden_size),
                    'q_b_proj': (self.num_heads*self.qk_head_dim, config.q_lora_rank),
                    'kv_a_proj_with_mqa': (self.kv_lora_rank, config.hidden_size),
                    'kv_b_proj': (self.num_heads*(self.qk_head_dim+self.v_head_dim), self.kv_lora_rank),
                    'o_proj': (config.hidden_size, self.num_heads*self.v_head_dim)}
        if any(tuple(getattr(self, name).weight.shape) != shape for name, shape in expected.items()):
            raise ValueError('KPool source projections do not match the configured MLA dimensions')

    def _configure_routing(self, config):
        """Validate NoPE and assign full/shared routing before constructing projections."""
        if config.qk_rope_head_dim != 0 or getattr(config, 'attention_dropout', 0.0):
            raise ValueError('KPool attention requires NoPE and zero attention dropout')
        modes = getattr(config, 'indexer_types', None)
        if modes is not None and (not 0 <= self.layer_idx < len(modes)
                                  or any(m not in ('full', 'shared') for m in modes)):
            raise ValueError('indexer_types must specify full/shared for every layer')
        self.skip_topk = modes is not None and modes[self.layer_idx] == 'shared'
        if self.skip_topk and self.layer_idx == 0:
            raise ValueError('the first KPool layer must have a full indexer')
        self.next_skip_topk = (modes is not None and self.layer_idx+1 < len(modes)
                              and modes[self.layer_idx+1] == 'shared')
        self.pool_size, self.topk = config.index_kpool, config.index_topk
        validate_budget(self.pool_size, self.topk)
        if not config.index_kpool_always_select_tail:
            raise ValueError('KPool attention requires always-select-tail')

    def reset_parameters(self) -> None:
        """Initialize direct/meta builds while preserving GLM's scale and pooling conventions."""
        for child in self.modules():
            if isinstance(child, nn.Linear):
                nn.init.normal_(child.weight, std=getattr(self.config, 'initializer_range', 0.02))
                if child.bias is not None:
                    nn.init.zeros_(child.bias)
        for norm in (self.q_a_layernorm, self.kv_a_layernorm):
            nn.init.ones_(norm.weight)
        if self.indexer is not None:
            nn.init.ones_(self.indexer.k_norm.weight)
            nn.init.zeros_(self.indexer.k_norm.bias)
            nn.init.zeros_(self.indexer.index_kpool_compress_ape)
            nn.init.ones_(self.indexer.index_kpool_compress_gate)

    @staticmethod
    def make_transforms() -> list:
        """Retain the source's kv_b_proj Parameter rather than materializing absorbed weights."""
        return []

    def project_attention_inputs(self, hidden_states: torch.Tensor) -> tuple:
        """Keep the KV bank compressed through routing and CP exchange.

        Args:
            hidden_states: Local token states in batch-first order.
        """
        query, latent = self.project_query(hidden_states)
        bank = self.project_key_value(hidden_states)
        index = None if self.skip_topk else self.indexer.project(hidden_states, latent)
        return query, bank, index

    def project_query(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Produce main Q and the latent used by indexer Q.

        Args:
            hidden_states: Local token states in batch-first order.
        """
        batch, length = hidden_states.shape[:2]
        latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query = self.q_b_proj(latent).reshape(batch, length, -1, self.qk_head_dim)
        if not self.absorb_kv:
            return query, latent
        weights = self.kv_b_proj.weight.reshape(-1, self.qk_head_dim+self.v_head_dim, self.kv_lora_rank)
        query = torch.einsum('bshd,hdc->bshc', query, weights[:, :self.qk_head_dim])
        return query, latent

    def project_key_value(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Produce the shared token bank before query-side projection when scheduled by CP."""
        bank = self.kv_a_proj_with_mqa(hidden_states)
        # FP32 norm parameters can promote activations under autocast; FA consumes the projection dtype.
        return self.kv_a_layernorm(bank).to(bank.dtype).unsqueeze(2)

    def prepare_attention_inputs(self, hidden_states: torch.Tensor,
                                 prev_topk_indices: torch.Tensor | None = None,
                                 sequence_layout: CSATNDPlan | None = None) -> tuple:
        """Pool full-layer keys or import discrete routes from the preceding layer."""
        query, bank, projected = self.project_attention_inputs(hidden_states)
        if self.skip_topk:
            indices = import_block_routes(prev_topk_indices, self.pool_size, self.topk, sequence_layout)
            return query, bank, indices
        iq, ik, gates, iw = projected
        pooled = torch.stack([self.indexer.pool(ik[b], gates[b], sequence_layout)
                              for b in range(hidden_states.shape[0])])
        lengths = None if sequence_layout is None else (sequence_layout.q_lengths, sequence_layout.k_lengths)
        index = prepare_block_routes(iq, pooled, iw, self.pool_size,
                                     self.topk, lengths, selection=self.indexer.select_blocks)
        return query, bank, index

    def run_attention(
        self, inputs: tuple, sequence_layout: CSATNDPlan | None = None,
    ) -> torch.Tensor:
        """Shared layers reuse discrete routes; full layers train their indexer.

        Args:
            inputs: Main query, latent KV bank, and routes or full indexer inputs.
            sequence_layout: Per-document Q/K lengths for packed or CP execution."""
        query, bank, index = inputs
        indices = index if self.skip_topk else index.indices
        train_indexer = (not self.skip_topk and self.training and self.indexer_loss_coeff > 0
                         and torch.is_grad_enabled())
        if not self.skip_topk and sequence_layout is None and index.sequence_lengths is not None:
            sequence_layout = causal_prefix_plan(*index.sequence_lengths)
        if self.absorb_kv:
            lengths = None if sequence_layout is None else (sequence_layout.q_lengths, sequence_layout.k_lengths)
            output, lse = block_sparse_mla(query, bank, indices, block_size=self.pool_size,
                                           scale=self.scaling, sequence_lengths=lengths)
        else:
            output, lse, bank = self._expanded_attention(query, bank, indices, sequence_layout, train_indexer)
        if train_indexer:
            loss = self.compute_indexer_loss(query, bank, lse, index)
            output = aux_loss_auto_scale(output, self.indexer_loss_coeff * loss)
        return output

    def _expanded_attention(self, query, bank, indices, layout, train_indexer):
        """Match HF rounding at KV projection, score scaling and probability storage."""
        kv = self.kv_b_proj(bank.squeeze(2)).view(*bank.shape[:2], -1, self.qk_head_dim + self.v_head_dim)
        key, value = kv.split((self.qk_head_dim, self.v_head_dim), dim=-1)
        scores = query.transpose(1, 2) @ key.permute(0, 2, 3, 1) * self.scaling
        valid = block_token_mask(indices, self.pool_size, 0, query.shape[1], layout)
        # Imported routes can contain an empty row. Avoid NaN gradients from softmax(-inf).
        active = valid.any(-1)[:, None, :, None]
        scores = scores.masked_fill(~valid[:, None], float("-inf"))
        scores = torch.where(active, scores, 0.0)
        probs = scores.softmax(-1, dtype=torch.float32).to(query.dtype)
        output = ((probs * active) @ value.transpose(1, 2)).transpose(1, 2).contiguous()
        lse = scores.detach().float().logsumexp(-1).transpose(1, 2) if train_indexer else None
        return output, lse, key

    def compute_indexer_loss(self, query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor,
                             index: Any) -> torch.Tensor:
        """Train the indexer against the detached main-attention block distribution."""
        return pooled_attention_kl(query, key, lse, index, pool_size=self.pool_size, scale=self.scaling,
                                  teacher_fn=self.indexer.teacher)

    def project_output(self, output: torch.Tensor) -> torch.Tensor:
        """Restore V after absorbed attention or directly project expanded heads.

        Args:
            output: Per-head latent or value states from the selected layout.
        """
        if not self.absorb_kv:
            return self.o_proj(output.flatten(-2))
        weights = self.kv_b_proj.weight.reshape(-1, self.qk_head_dim+self.v_head_dim, self.kv_lora_rank)
        projected = torch.einsum('bshc,hvc->bshv', output, weights[:, self.qk_head_dim:])
        return self.o_proj(projected.flatten(-2))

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

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None,
                cache: Any = None, prev_topk_indices: torch.Tensor | None = None,
                actual_seq_len: tuple[int, ...] | None = None,
                cu_seq_lens: torch.Tensor | tuple[int, ...] | None = None,
                cu_seq_lens_q: torch.Tensor | tuple[int, ...] | None = None,
                cu_seq_lens_k: torch.Tensor | tuple[int, ...] | None = None, **kwargs: Any) -> tuple:
        """Run attention over the supplied documents.

        Args:
            hidden_states: [B,S,H] states or flattened [T,H] states.
            attention_mask: Must be None; document lengths define causal visibility.
            cache: Must be None; KV-cache inference is unsupported.
            prev_topk_indices: Prior full-layer token routes for a shared layer.
            actual_seq_len: Cumulative document ends without a leading zero.
            cu_seq_lens: Equivalent cumulative lengths with an optional leading zero.
            cu_seq_lens_q: Query alias of the same full document boundaries.
            cu_seq_lens_k: Key alias; must agree with the query boundaries.
            **kwargs: Supported model call options, checked by input validation."""
        flattened = hidden_states.ndim == 2
        if flattened:
            hidden_states = hidden_states.unsqueeze(0)
            if prev_topk_indices is not None and prev_topk_indices.ndim == 2:
                prev_topk_indices = prev_topk_indices.unsqueeze(0)
        self._validate_inputs(hidden_states, attention_mask, cache, kwargs)
        ends = packed_lengths(actual_seq_len, cu_seq_lens, cu_seq_lens_q, cu_seq_lens_k,
                              total_tokens=hidden_states.shape[0] * hidden_states.shape[1])
        if self.skip_topk:
            expected = (*hidden_states.shape[:2], self.topk+self.pool_size-1)
            if prev_topk_indices is None or prev_topk_indices.shape != expected:
                raise ValueError('shared KPool layer requires matching previous token routes [B,S,budget+pool-1]')
            if (prev_topk_indices.device != hidden_states.device
                    or prev_topk_indices.dtype not in (torch.int32, torch.int64)):
                raise ValueError('previous token routes must be integers on the hidden-state device')
        if ends is None:
            output, routes = self._forward_document(hidden_states, prev_topk_indices)
        else:
            output, routes = self._forward_packed(hidden_states, ends, prev_topk_indices)
        if flattened:
            output = output.squeeze(0)
            routes = None if routes is None else routes.squeeze(0)
        return output, None, routes

    def _forward_document(self, hidden_states, previous):
        inputs = self.prepare_attention_inputs(hidden_states, previous)
        attention_output = self.run_attention(inputs)
        output = self.project_output(attention_output)
        routes = None
        if self.next_skip_topk:
            routes = previous if self.skip_topk else export_token_routes(inputs[2].indices, self.pool_size)
        return output, routes

    def _forward_packed(self, hidden_states, ends, previous):
        """Execute packed documents with document-local routing and shared route restoration."""
        batch, length = hidden_states.shape[:2]
        ranges = document_ranges(batch, length, ends)
        starts = torch.cat([torch.full((end-start,), start, device=hidden_states.device, dtype=torch.long)
                            for _, start, end in ranges])[None, :, None]
        lengths = tuple(end-start for _, start, end in ranges)
        layout = causal_prefix_plan(lengths, lengths)
        local_routes = None
        if self.skip_topk:
            local_routes = previous.flatten(0, 1).unsqueeze(0)
            local_routes = torch.where(local_routes >= starts, local_routes-starts, -1)
        inputs = self.prepare_attention_inputs(hidden_states.flatten(0, 1).unsqueeze(0), local_routes, layout)
        attention_output = self.run_attention(inputs, sequence_layout=layout)
        result = self.project_output(attention_output).reshape_as(hidden_states)
        routes = None
        if self.next_skip_topk:
            routes = (local_routes if self.skip_topk
                      else export_token_routes(inputs[2].indices, self.pool_size, layout))
            routes = torch.where(routes >= 0, routes+starts, -1).to(torch.int32)
            routes = routes.reshape(batch, length, -1)
        return result, routes
