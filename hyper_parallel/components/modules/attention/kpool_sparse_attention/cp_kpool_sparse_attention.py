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
"""KPool local-Q/shared-latent-KV AllGather, including cross-layer route reuse."""
from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.core.utils.communication import differentiable_all_reduce
from hyper_parallel.distributed.context_parallel.sequence_dispatch import QueryPrefixPartition
from hyper_parallel.distributed.context_parallel.compressed_document import (
    document_compression_plan, exchange_compression_boundary, launch_raw_and_compressed,
    select_compressed_prefixes,
)
from hyper_parallel.components.functional.sparse_flash_mla import causal_prefix_plan
from hyper_parallel.components.ops import prepare_block_routes, pooled_attention_kl
from ..compressed_sparse_attention2.document_layout import document_ranges, packed_lengths
from .kpool_indexer import export_token_routes, import_block_routes
from .kpool_sparse_attention import KPoolSparseAttentionModule


class _TPKPoolSparseAttentionModule(KPoolSparseAttentionModule):
    """Merge teacher heads; framework DTensor boundaries own input/output redistribution."""

    _tp_group = None
    _tp_size = 1

    def bind_parallel(self, binding: Any) -> None:
        """Borrow the existing TP group without creating a second TP execution path.

        Args:
            binding: Parallel configuration for this attention layer.
        """
        mesh = binding.mesh_binding.mesh_context.device_mesh
        if "tp" in mesh.mesh_dim_names and mesh["tp"].size() > 1:
            mesh = binding.mesh_binding.axis_mesh("tp")
            self._tp_group, self._tp_size = mesh.get_group(), mesh.size()

    def _sum_teacher_heads(self, mass: torch.Tensor) -> torch.Tensor:
        dist.all_reduce(mass, group=self._tp_group)
        return mass

    def compute_indexer_loss(self, query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor,
                             index: Any) -> torch.Tensor:
        """Merge the teacher; the common auxiliary-loss context owns the backward multiplier.

        Args:
            query: Local attention queries.
            key: Attention key bank.
            lse: Attention log-sum-exp values.
            index: Pooled routing inputs for the indexer objective.
        """
        return pooled_attention_kl(query, key, lse, index, pool_size=self.pool_size, scale=self.scaling,
                                  head_reduce=self._sum_teacher_heads if self._tp_size > 1 else None,
                                  teacher_fn=self.indexer.teacher)


class CPKPoolSparseAttentionModule(_TPKPoolSparseAttentionModule):
    """Gather the latent bank, never a head-expanded KV representation."""

    def __init__(self, *, config: Any = None, module: torch.nn.Module | None = None, layer_idx: int = 0,
                 indexer_loss_coeff: float = 0.0, overlap: bool = False) -> None:
        """Optionally cover the joint bank AG with independent query-side projections."""
        if not isinstance(overlap, bool):
            raise TypeError("overlap must be a bool")
        super().__init__(config=config, module=module, layer_idx=layer_idx, indexer_loss_coeff=indexer_loss_coeff)
        self.overlap = overlap

    def bind_parallel(self, binding: Any) -> None:
        """Borrow the existing CP context without creating process groups.

        Args:
            binding: Parallel configuration for this attention layer.
        """
        if binding.cp_context is None:
            raise ValueError("KPool AG requires CPContext")
        super().bind_parallel(binding)
        self.cp_context = binding.cp_context

    def compute_indexer_loss(self, query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor,
                             index: Any) -> torch.Tensor:
        """Average equal query shards before Trainer weights the loss by local valid labels.

        Args:
            query: Local attention queries.
            key: Attention key bank.
            lse: Attention log-sum-exp values.
            index: Pooled routing inputs for the indexer objective.
        """
        local_mean = super().compute_indexer_loss(query, key, lse, index)
        # Backward sums the label-dependent multipliers across CP. Each query shard
        # then receives the same share of the full row weight, even with masked labels.
        return differentiable_all_reduce(local_mean, "sum", self.cp_context.mesh.get_group()) / self.cp_context.size

    def forward(self, hidden_states: torch.Tensor,
                attention_mask: torch.Tensor | None = None, cache: Any = None,
                prev_topk_indices: torch.Tensor | None = None,
                actual_seq_len: tuple[int, ...] | None = None,
                cu_seq_lens: torch.Tensor | tuple[int, ...] | None = None,
                cu_seq_lens_q: torch.Tensor | tuple[int, ...] | None = None,
                cu_seq_lens_k: torch.Tensor | tuple[int, ...] | None = None, **kwargs: Any) -> tuple:
        """Run attention over locally owned queries and gathered KV.

        Args:
            hidden_states: Local [B,S,H] states or flattened [T,H] states.
            attention_mask: Must be None; document lengths define causal visibility.
            cache: Must be None; KV-cache inference is unsupported.
            prev_topk_indices: Prior full-layer token routes for a shared layer.
            actual_seq_len: Cumulative global document ends without a leading zero.
            cu_seq_lens: Equivalent cumulative lengths with an optional leading zero.
            cu_seq_lens_q: Query alias of the same full document boundaries.
            cu_seq_lens_k: Key alias; must agree with the query boundaries.
            **kwargs: Supported model call options, checked by input validation."""
        if not hasattr(self, 'cp_context'):
            raise RuntimeError("Bind KPool CP before forward")
        flattened = hidden_states.ndim == 2
        if flattened:
            hidden_states = hidden_states.unsqueeze(0)
            if prev_topk_indices is not None and prev_topk_indices.ndim == 2:
                prev_topk_indices = prev_topk_indices.unsqueeze(0)
        self._validate_inputs(hidden_states, attention_mask, cache, kwargs)
        ends = packed_lengths(actual_seq_len, cu_seq_lens, cu_seq_lens_q, cu_seq_lens_k,
                              total_tokens=hidden_states.shape[0] * hidden_states.shape[1] * self.cp_context.size)
        plan, layout = self._prepare_partition(hidden_states, ends)
        local = plan.local_input(hidden_states)
        local_routes = None
        if self.overlap and self.skip_topk:
            pending = self.cp_context.launch_gather_sequence(self.project_key_value(local), dim=1)
            query, _ = self.project_query(local)
            bank = plan.key(pending.wait()[0])
            local_routes, index = self._shared_routes(hidden_states, prev_topk_indices, plan, layout)
        elif self.overlap and self.pool_size > 1:
            bank = self.project_key_value(local)
            ik, gates = self.indexer.project_key(local)
            pending, documents = self._launch_pooled_keys(bank, ik, gates, ends)
            query, latent = self.project_query(local)
            iq, iw = self.indexer.project_query(local, latent)
            bank, pooled = self._finish_pooled_keys(pending, documents, plan, local.shape[1])
            index = prepare_block_routes(plan.query(iq), pooled, plan.query(iw), self.pool_size,
                                         self.topk, plan.sequence_lengths, selection=self.indexer.select_blocks)
        else:
            query, bank, projected = self.project_attention_inputs(local)
            if self.skip_topk:
                bank = self._gather_key(bank, plan)
                local_routes, index = self._shared_routes(hidden_states, prev_topk_indices, plan, layout)
            else:
                bank, index = self._gather_full_inputs(bank, projected, plan, layout, ends)
        routes = (torch.full((*hidden_states.shape[:2], self.topk+self.pool_size-1), -1,
                             device=hidden_states.device, dtype=torch.int32) if self.next_skip_topk else None)
        inputs = plan.query(query), bank, index
        attention = self.run_attention(inputs, layout)
        output = plan.restore(self.project_output(attention), hidden_states)
        if routes is not None:
            selected = (local_routes if self.skip_topk
                        else export_token_routes(index.indices, self.pool_size, layout))
            selected = torch.where(selected >= 0, selected+plan.document_starts[None, :, None], -1)
            routes = routes.flatten(0, 1).index_copy(
                0, plan.query_rows, selected[0].to(torch.int32)).reshape_as(routes)
        if flattened:
            output, routes = output.squeeze(0), None if routes is None else routes.squeeze(0)
        return output, None, routes

    def _shared_routes(self, hidden_states, prev_topk_indices, plan, layout):
        """Convert prior global token routes without depending on the main bank."""
        expected = (*hidden_states.shape[:2], self.topk+self.pool_size-1)
        if prev_topk_indices is None or prev_topk_indices.shape != expected:
            raise ValueError("shared KPool CP requires local query routes with global token IDs")
        local_routes = plan.query(prev_topk_indices)
        starts = plan.document_starts[None, :, None]
        local_routes = torch.where(local_routes >= starts, local_routes-starts, -1)
        index = import_block_routes(
            local_routes, self.pool_size, self.topk, layout)
        return local_routes, index

    def _gather_full_inputs(self, bank, projected, plan, layout, ends):
        """Keep main KV, indexer K and pool gates in one ordered collective."""
        iq, ik, gates, iw = projected
        if self.pool_size == 1:
            if not (self.training and self.indexer_loss_coeff > 0):
                ik, gates = ik.detach(), gates.detach()
            bank, ik, gates = self._gather_keys((bank, ik, gates), plan)
            pooled = self.indexer.pool(ik[0], gates[0], layout)[None]
        else:
            bank, pooled = self._gather_pooled_keys(bank, ik, gates, plan, ends)
        index = prepare_block_routes(plan.query(iq), pooled, plan.query(iw), self.pool_size,
                                     self.topk, plan.sequence_lengths, selection=self.indexer.select_blocks)
        return bank, index

    def _prepare_partition(self, hidden_states, ends):
        """Resolve local Q ownership and its document-prefix KV bank."""
        batch, length = hidden_states.shape[:2]
        documents = document_ranges(batch, length*self.cp_context.size, ends)
        plan = QueryPrefixPartition.build(documents, length, self.cp_context.size,
                                         self.cp_context.rank, hidden_states.device)
        layout = causal_prefix_plan(plan.q_lengths, plan.k_lengths)
        return plan, layout

    def _gather_key(self, tensor: torch.Tensor, plan: QueryPrefixPartition) -> torch.Tensor:
        """Gather source-owned tokens, then select only prefixes needed by local Q."""
        gathered, _ = self.cp_context.gather_sequence(tensor, dim=1)
        return plan.key(gathered)

    def _gather_keys(self, tensors: tuple[torch.Tensor, ...], plan: QueryPrefixPartition) -> tuple[torch.Tensor, ...]:
        """One payload keeps all ranks on the same backward collective, with the same backward collective order."""
        shapes = [tensor.shape[2:] for tensor in tensors]
        flat = [tensor.flatten(2) for tensor in tensors]
        payload = self._gather_key(torch.cat(flat, dim=-1), plan)
        pieces = payload.split([tensor.shape[-1] for tensor in flat], dim=-1)
        return tuple(piece.reshape(*payload.shape[:2], *shape) for piece, shape in zip(pieces, shapes))


    def _gather_pooled_keys(self, bank, key, gates, partition, ends):
        pending, documents = self._launch_pooled_keys(bank, key, gates, ends)
        return self._finish_pooled_keys(pending, documents, partition, key.shape[1])

    def _launch_pooled_keys(self, bank, key, gates, ends):
        """Pool local index keys, then gather them jointly with the main KV bank."""
        batch, length = key.shape[:2]
        documents = document_ranges(batch, length*self.cp_context.size, ends)
        banks, counts = [], []
        for item in range(batch):
            boundaries = (0, *(end for b, _, end in documents if b == item))
            plan = document_compression_plan(boundaries, self.pool_size, length,
                                            self.cp_context.size, self.cp_context.rank)
            payload = torch.cat((key[item:item+1], gates[item:item+1]), dim=-1)
            completed = exchange_compression_boundary(payload, plan.route, self.cp_context)
            rows, _ = plan.indices(key.device)
            block_key, block_gate = completed[0].index_select(0, rows).chunk(2, dim=-1)
            banks.append(self.indexer.pool(block_key, block_gate))
            counts.append(plan.counts)
        # Without KL, the shared KV payload must not create zero indexer grads:
        # AdamW would otherwise decay parameters absent from the local loss graph.
        if not (self.training and self.indexer_loss_coeff > 0):
            banks = [bank.detach() for bank in banks]
        pending = launch_raw_and_compressed((bank,), tuple(banks), tuple(counts), self.cp_context)
        return pending, documents

    def _finish_pooled_keys(self, pending, documents, partition, length):
        (bank,), banks = pending.wait()
        pooled = select_compressed_prefixes(banks, documents, length, self.cp_context.rank, self.pool_size)
        return partition.key(bank), pooled
