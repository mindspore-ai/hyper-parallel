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
"""GLM sparse attention preserving the released BF16 projection/softmax order."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextRMSNorm

from hyper_parallel.components.functional.sparse_flash_mla import CSATNDPlan, causal_prefix_plan
from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    document_ranges, packed_lengths,
)
from hyper_parallel.components.modules.attention.kpool_sparse_attention.cp_kpool_sparse_attention import (
    CPKPoolSparseAttentionModule,
)
from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_sparse_attention import (
    KPoolSparseAttentionModule,
)
from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_indexer import (
    export_token_routes, import_block_routes,
)
from hyper_parallel.components.modules.attention.kpool_sparse_attention.kpool_sparse_attention_family import (
    kpool_parallel_spec, kpool_sharding, validate_kpool_family,
)
from hyper_parallel.components.modules.module_family import (
    ModuleFamily, VariantRule, build_family, register_module_family,
)
from hyper_parallel.components.ops import pooled_indexer_kl, prepare_block_routes
from hyper_parallel.components.ops.impl.block_sparse_attention import block_token_mask
from hyper_parallel.distributed.context_parallel.sequence_dispatch import QueryPrefixPartition


class _GlmNoPEMathMixin:
    """Reuse routing/transport while retaining HF's finite-precision arithmetic graph."""

    def __init__(self, *, config: Any, layer_idx: int, indexer_loss_coeff: float = 0.0,
                 query_chunk_size: int = 128) -> None:
        super().__init__(config=config, layer_idx=layer_idx, indexer_loss_coeff=indexer_loss_coeff)
        if isinstance(query_chunk_size, bool) or not isinstance(query_chunk_size, int) or query_chunk_size < 1:
            raise ValueError("query_chunk_size must be a positive integer")
        self.query_chunk_size = query_chunk_size
        self.indexer_loss = None
        self.q_a_layernorm = Glm5NextTextRMSNorm(config.q_lora_rank, config.rms_norm_eps)
        self.kv_a_layernorm = Glm5NextTextRMSNorm(config.kv_lora_rank, config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None,
                cache: Any = None, prev_topk_indices: torch.Tensor | None = None,
                actual_seq_len: tuple[int, ...] | None = None,
                cu_seq_lens: torch.Tensor | tuple[int, ...] | None = None,
                document_lengths: tuple[int, ...] | None = None, **kwargs: Any) -> tuple:
        """Run GLM attention and exclude padding from pooling, routing and KL.

        Args:
            hidden_states: Locally owned token representations.
            attention_mask: Must be None when using packed metadata.
            cache: Must be None for this training path.
            prev_topk_indices: Original-token routes consumed by a shared layer.
            actual_seq_len: Cumulative global document ends.
            cu_seq_lens: Global document boundaries, including the leading zero.
            document_lengths: Valid prefix lengths for padded document slots.
            **kwargs: Additional supported model attention options.
        """
        cp = getattr(self, "cp_context", None)
        self.indexer_loss = None
        if cp is None and self._requires_cp:
            raise RuntimeError("Bind GLM NoPE CP before forward")
        if cp is None and all(value is None for value in (actual_seq_len, cu_seq_lens, document_lengths)):
            return super().forward(hidden_states, attention_mask=attention_mask, cache=cache,
                                   prev_topk_indices=prev_topk_indices, **kwargs)
        flattened = hidden_states.ndim == 2
        if flattened:
            hidden_states = hidden_states.unsqueeze(0)
            if prev_topk_indices is not None and prev_topk_indices.ndim == 2:
                prev_topk_indices = prev_topk_indices.unsqueeze(0)
        self._validate_inputs(hidden_states, attention_mask, cache, kwargs)
        batch, length = hidden_states.shape[:2]
        size, rank = (1, 0) if cp is None else (cp.size, cp.rank)
        ends = packed_lengths(actual_seq_len, cu_seq_lens, total_tokens=batch * length * size)
        ranges = _valid_document_ranges(batch, length * size, ends, document_lengths)
        plan = QueryPrefixPartition.build(ranges, length, size, rank, hidden_states.device)
        output, route = self._packed_attention(hidden_states, prev_topk_indices, plan, ranges, cp)
        routes = None
        if self.next_skip_topk:
            routes = torch.full((*hidden_states.shape[:2], self.topk + self.pool_size - 1), -1,
                                device=hidden_states.device, dtype=torch.int32)
            if route is not None:
                routes = routes.flatten(0, 1).index_copy(0, plan.query_rows, route.squeeze(0)).reshape_as(routes)
        if flattened:
            output = output.squeeze(0)
            routes = None if routes is None else routes.squeeze(0)
        return output, None, routes

    def _packed_attention(self, hidden_states, previous, plan, ranges, cp):
        query, bank, projected = self.project_attention_inputs(plan.local_input(hidden_states))
        if projected is None:
            bank = plan.key(bank) if cp is None else self._gather_key(bank, plan)
        else:
            iq, ik, gates, iw = projected
            bank, ik, gates = (tuple(plan.key(value) for value in (bank, ik, gates)) if cp is None
                               else self._gather_keys((bank, ik, gates), plan))
            projected = iq, ik, gates, iw
        if plan.sequence_lengths is None:
            # Retain the gather in backward on padding-only ranks.
            zero = bank[..., :0].sum()
            if projected is not None:
                zero = zero + projected[1][..., :0].sum() + projected[2][..., :0].sum()
            for parameter in self.parameters():
                if parameter.requires_grad:
                    zero = zero + parameter.reshape(-1)[:0].sum().to(hidden_states.dtype)
            return torch.zeros_like(hidden_states) + zero, None
        layout = causal_prefix_plan(*plan.sequence_lengths)
        starts = plan.document_starts[None, :, None]
        if projected is None:
            expected = (*hidden_states.shape[:2], self.topk + self.pool_size - 1)
            if previous is None or previous.shape != expected:
                raise ValueError("shared GLM attention requires previous token routes")
            route = plan.query(previous)
            route = torch.where(route >= starts, route - starts, -1)
            index = import_block_routes(route, self.pool_size, self.topk, layout)
        else:
            iq, ik, gates, iw = projected
            pooled = self.indexer.pool(ik[0], gates[0], layout)[None]
            index = prepare_block_routes(plan.query(iq), pooled, plan.query(iw), self.pool_size,
                                         self.topk, plan.sequence_lengths, selection=self.indexer.select_blocks)
            route = export_token_routes(index.indices, self.pool_size, layout) if self.next_skip_topk else None
        count = sum(max(0, end - start - self.pool_size + 1) for _, start, end in ranges)
        weight = layout.valid_query_count(self.pool_size) / max(1, count)
        attention = self.run_attention((plan.query(query), bank, index), layout, loss_weight=weight)
        if route is not None:
            route = torch.where(route >= 0, route + starts, -1).to(torch.int32)
        return plan.restore(self.project_output(attention), hidden_states), route

    def project_attention_inputs(self, hidden_states: torch.Tensor) -> tuple:
        """Project local Q and the shared latent KV bank without absorbing weights.

        Args:
            hidden_states: Input representations in BSH layout.
        """
        latent = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query = self.q_b_proj(latent).unflatten(-1, (self.num_heads, self.qk_head_dim))
        bank = self.kv_a_layernorm(self.kv_a_proj_with_mqa(hidden_states)).unsqueeze(2)
        projected = None
        if not self.skip_topk:
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.training and self.indexer_loss_coeff > 0):
                projected = self.indexer.project(hidden_states, latent)
        return query, bank, projected

    def run_attention(self, inputs: tuple, sequence_layout: CSATNDPlan | None = None,
                      *, loss_weight: float = 1.0) -> torch.Tensor:
        """Expand KV after CP gathering; bound score storage by query chunks.

        Args:
            inputs: Local Q, global latent KV, and selected block routes.
            loss_weight: CP contribution to the global indexer objective.
            sequence_layout: Optional independent packed document coordinates.
        """
        query, bank, index = inputs
        indices = index if self.skip_topk else index.indices
        expanded = self.kv_b_proj(bank.squeeze(2)).unflatten(
            -1, (self.num_heads, self.qk_head_dim + self.v_head_dim)).transpose(1, 2)
        key, value = expanded.split((self.qk_head_dim, self.v_head_dim), dim=-1)
        key = key.contiguous()
        train_indexer = not self.skip_topk and self.training and self.indexer_loss_coeff > 0 and torch.is_grad_enabled()
        outputs, teachers = [], []
        for start in range(0, query.shape[1], self.query_chunk_size):
            end = min(start + self.query_chunk_size, query.shape[1])
            scores = torch.matmul(query[:, start:end].transpose(1, 2), key.transpose(-2, -1)) * self.scaling
            valid = block_token_mask(indices, self.pool_size, start, end, sequence_layout)
            scores = scores.masked_fill(~valid[:, None], torch.finfo(scores.dtype).min)
            probabilities = scores.softmax(-1, dtype=torch.float32)
            probabilities = probabilities * valid.any(-1)[:, None, :, None]
            outputs.append(torch.matmul(probabilities.to(query.dtype), value).transpose(1, 2))
            if train_indexer:
                teachers.append(self._teacher_mass(probabilities, indices, start, end, sequence_layout))
        output = torch.cat(outputs, dim=1)
        loss = None
        if train_indexer:
            loss = self._indexer_loss(index, torch.cat(teachers, dim=1), query.shape[:2])
            output = aux_loss_auto_scale(output, self.indexer_loss_coeff * loss_weight * loss)
        self.indexer_loss = None if loss is None else loss.detach() * loss_weight
        return output

    @torch.no_grad()
    def _teacher_mass(self, probabilities, indices, start, end, layout):
        """Pool the actual FP32 softmax before its BF16 V-matmul cast."""
        ids = indices[:, start:end]
        device = ids.device
        positions = (torch.arange(start, end, device=device) if layout is None
                     else layout.query_positions(device)[start:end])
        valid = (ids >= 0) & (ids < ((positions + 1) // self.pool_size)[None, :, None])
        tokens = ids.clamp_min(0)[..., None] * self.pool_size + torch.arange(self.pool_size, device=device)
        if layout is not None:
            tokens = tokens + layout.query_key_starts(device)[None, start:end, None, None]
        mean_probability = probabilities.mean(dim=1)
        selected = mean_probability.gather(-1, tokens.flatten(-2).clamp_max(probabilities.shape[-1] - 1).long())
        mass = selected.unflatten(-1, (ids.shape[-1], self.pool_size)).sum(-1).masked_fill(~valid, 0)
        return mass / mass.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)

    def _indexer_loss(self, index, teacher, shape):
        if index.key.shape[1] == 0:
            return sum(tensor.float().sum() * 0 for tensor in (index.query, index.key, index.weights))
        loss = pooled_indexer_kl(index.query, index.key, index.weights, index.indices, teacher,
                                pool_size=self.pool_size, sequence_lengths=index.sequence_lengths)
        count = (shape[0] * max(0, shape[1] - self.pool_size + 1) if index.sequence_lengths is None
                 else causal_prefix_plan(*index.sequence_lengths).valid_query_count(self.pool_size))
        return loss / max(count, 1)

    def project_output(self, output: torch.Tensor) -> torch.Tensor:
        """Apply the HF output projection after attention over expanded V.

        Args:
            output: Per-head attention output in BSHD layout.
        """
        return self.o_proj(output.flatten(-2))


class GlmNoPEModule(_GlmNoPEMathMixin, KPoolSparseAttentionModule):
    """Local GLM attention retaining released BF16 rounding boundaries."""

    _requires_cp = False


class GlmCPNoPEModule(_GlmNoPEMathMixin, CPKPoolSparseAttentionModule):
    """CP attention exchanging only latent KV before local HF-compatible math."""

    _requires_cp = True


def _valid_document_ranges(batch, length, ends, document_lengths):
    ranges = document_ranges(batch, length, ends)
    if document_lengths is None:
        return ranges
    if len(document_lengths) != len(ranges) or any(
            isinstance(valid, bool) or not isinstance(valid, int) or not 0 <= valid <= end - start
            for valid, (_, start, end) in zip(document_lengths, ranges)):
        raise ValueError("document_lengths must give a valid prefix for every packed document")
    return [(b, start, start + valid) for valid, (b, start, _) in zip(document_lengths, ranges) if valid]


def GlmNoPEAttention(*, config: Any, layer_idx: int, context: Any = None,
                    indexer_loss_coeff: float = 0.0, query_chunk_size: int = 128) -> nn.Module:
    """Select the complete local/CP GLM attention member during construction.

    Args:
        config: GLM text configuration.
        layer_idx: Decoder or MTP layer index.
        context: Existing job topology used to select local or CP execution.
        indexer_loss_coeff: Weight of the training-only pooled indexer objective.
        query_chunk_size: Maximum attention score rows materialized per chunk.
    """
    return build_family(GlmNoPEAttention, config=config, layer_idx=layer_idx, context=context,
                        indexer_loss_coeff=indexer_loss_coeff, query_chunk_size=query_chunk_size)


register_module_family(ModuleFamily(
    name="glm5_next_nope", baseline=GlmNoPEAttention,
    variants={"local": "hyper_parallel.models.glm5_next.components.sparse_attention.GlmNoPEModule",
              "cp": "hyper_parallel.models.glm5_next.components.sparse_attention.GlmCPNoPEModule"},
    default_variant="local", parallel_axis="cp", variant_rules=(VariantRule({"parallel": True}, "cp"),),
    validate=validate_kpool_family, sharding=kpool_sharding, parallel_spec=kpool_parallel_spec,
))
