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
"""QSA local-Q/global-KV AllGather baseline; mathematical projections stay local."""
from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist


from hyper_parallel.distributed.context_parallel.sequence_dispatch import QueryPrefixPartition
from hyper_parallel.distributed.context_parallel.compressed_document import (
    document_compression_plan, exchange_compression_boundary, launch_raw_and_compressed,
    select_compressed_prefixes,
)
from hyper_parallel.components.functional.sparse_flash_mla import causal_prefix_plan
from hyper_parallel.components.ops import prepare_block_routes, pooled_attention_kl
from ..compressed_sparse_attention2.document_layout import document_ranges, packed_lengths
from .qwen_sparse_attention import QwenSparseAttentionModule


class _TPQwenSparseAttentionModule(QwenSparseAttentionModule):
    """Merge teacher heads; framework DTensor boundaries own input/output redistribution."""

    _tp_group = None
    _tp_size = 1

    def bind_parallel(self, binding: Any) -> None:
        """Borrow the existing TP group without creating a second TP execution path."""
        mesh = binding.mesh_binding.mesh_context.device_mesh
        if "tp" in mesh.mesh_dim_names and mesh["tp"].size() > 1:
            mesh = binding.mesh_binding.axis_mesh("tp")
            self._tp_group, self._tp_size = mesh.get_group(), mesh.size()

    def _sum_teacher_heads(self, mass: torch.Tensor) -> torch.Tensor:
        dist.all_reduce(mass, group=self._tp_group)
        return mass

    def compute_indexer_loss(self, query: torch.Tensor, key: torch.Tensor, lse: torch.Tensor,
                             index: Any) -> torch.Tensor:
        """Merge the teacher; the common auxiliary-loss context owns the backward multiplier."""
        return pooled_attention_kl(query, key, lse, index, pool_size=self.indexer.pool_size, scale=self.scaling,
                                  head_reduce=self._sum_teacher_heads if self._tp_size > 1 else None,
                                  teacher_fn=self.indexer.teacher)


class CPQwenSparseAttentionModule(_TPQwenSparseAttentionModule):
    """Equal contiguous source shards; global document metadata and local RoPE inputs."""

    def __init__(self, *, config: Any = None, module: torch.nn.Module | None = None, layer_idx: int = 0,
                 indexer_loss_coeff: float = 0.0, overlap: bool = False) -> None:
        """Optionally cover the joint bank AG with independent query-side projections."""
        if not isinstance(overlap, bool):
            raise TypeError("overlap must be a bool")
        super().__init__(config=config, module=module, layer_idx=layer_idx, indexer_loss_coeff=indexer_loss_coeff)
        self.overlap = overlap

    def bind_parallel(self, binding: Any) -> None:
        """Borrow the framework's CP communication domain."""
        if binding.cp_context is None:
            raise ValueError("QSA AG requires CPContext")
        super().bind_parallel(binding)
        self.cp_context = binding.cp_context

    def forward(self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
                attention_mask: torch.Tensor | None = None, cache: Any = None,
                actual_seq_len: tuple[int, ...] | None = None,
                cu_seq_lens: torch.Tensor | tuple[int, ...] | None = None,
                cu_seq_lens_q: torch.Tensor | tuple[int, ...] | None = None,
                cu_seq_lens_k: torch.Tensor | tuple[int, ...] | None = None, **kwargs: Any) -> tuple:
        """Run attention over locally owned queries and gathered KV.

        Args:
            hidden_states: Local [B,S,H] states or flattened [T,H] states.
            position_embeddings: Cosine/sine tables for the supplied token positions.
            attention_mask: Must be None; document lengths define causal visibility.
            cache: Must be None; KV-cache inference is unsupported.
            actual_seq_len: Cumulative global document ends without a leading zero.
            cu_seq_lens: Equivalent cumulative lengths with an optional leading zero.
            cu_seq_lens_q: Query alias of the same full document boundaries.
            cu_seq_lens_k: Key alias; must agree with the query boundaries.
            **kwargs: Supported model call options, checked by input validation."""
        if not hasattr(self, 'cp_context'):
            raise RuntimeError("Bind QSA CP before forward")
        flattened = hidden_states.ndim == 2
        if flattened:
            hidden_states = hidden_states.unsqueeze(0)
            position_embeddings = tuple(p.unsqueeze(0) if p.ndim == 2 else p for p in position_embeddings)
        self._validate_inputs(hidden_states, attention_mask, cache, kwargs)
        ends = packed_lengths(actual_seq_len, cu_seq_lens, cu_seq_lens_q, cu_seq_lens_k,
                              total_tokens=hidden_states.shape[0] * hidden_states.shape[1] * self.cp_context.size)
        plan, layout = self._prepare_partition(hidden_states, ends)
        local = plan.local_input(hidden_states)
        if self.overlap and self.indexer.pool_size > 1:
            positions = self.prepare_positions(local, position_embeddings)
            k, v = self.project_key_value(local, positions)
            raw_iq, ik = self.indexer.project_raw(local)
            pending, documents = self._launch_pooled_keys(k, v, ik, positions, ends)
            q, gate = self.project_query(local, positions)
            iq = self.indexer.prepare_query(raw_iq, positions)
            k, v, pooled = self._finish_pooled_keys(pending, documents, plan, local.shape[1])
        else:
            q, k, v, gate, iq, ik, positions = self.project_attention_inputs(plan.local_input(hidden_states),
                                                                            position_embeddings)
            if self.indexer.pool_size == 1:
                if not (self.training and self.indexer_loss_coeff > 0):
                    ik = ik.detach()
                k, v, ik = self._gather_keys((k, v, ik), plan)
                global_positions = tuple(self._gather_key(p, plan)[0] for p in positions)
                pooled = self.indexer.pool(ik[0], global_positions, layout)[None]
            else:
                k, v, pooled = self._gather_pooled_keys(k, v, ik, positions, plan, ends)
        index = prepare_block_routes(plan.query(iq), pooled, None, self.indexer.pool_size,
                                     self.indexer.topk, plan.sequence_lengths, selection=self.indexer.select_blocks)
        inputs = plan.query(q), k, v, plan.query(gate), index
        attention = self.run_attention(inputs)
        output = plan.restore(self.project_output(attention, inputs[3]), hidden_states)
        return output.squeeze(0) if flattened else output, None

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


    def _gather_pooled_keys(self, key, value, index_key, positions, partition, ends):
        pending, documents = self._launch_pooled_keys(key, value, index_key, positions, ends)
        return self._finish_pooled_keys(pending, documents, partition, key.shape[1])

    def _launch_pooled_keys(self, key, value, index_key, positions, ends):
        """Pool local index keys, then gather them jointly with attention K/V."""
        batch, length = key.shape[:2]
        documents = document_ranges(batch, length*self.cp_context.size, ends)
        banks, counts = [], []
        features = (index_key.shape[-1], *(p.shape[-1] for p in positions))
        for item in range(batch):
            boundaries = (0, *(end for b, _, end in documents if b == item))
            plan = document_compression_plan(boundaries, self.indexer.pool_size, length,
                                            self.cp_context.size, self.cp_context.rank)
            payload = torch.cat((index_key[item:item+1], *(p[item:item+1] for p in positions)), dim=-1)
            completed = exchange_compression_boundary(payload, plan.route, self.cp_context)
            rows, _ = plan.indices(key.device)
            block_key, cos, sin = completed[0].index_select(0, rows).split(features, dim=-1)
            banks.append(self.indexer.pool(block_key, (cos, sin)))
            counts.append(plan.counts)
        # Without KL, the shared KV payload must not create zero indexer grads:
        # AdamW would otherwise decay parameters absent from the local loss graph.
        if not (self.training and self.indexer_loss_coeff > 0):
            banks = [bank.detach() for bank in banks]
        pending = launch_raw_and_compressed((key, value), tuple(banks), tuple(counts), self.cp_context)
        return pending, documents

    def _finish_pooled_keys(self, pending, documents, partition, length):
        (key, value), banks = pending.wait()
        pooled = select_compressed_prefixes(banks, documents, length, self.cp_context.rank, self.indexer.pool_size)
        return partition.key(key), partition.key(value), pooled
