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
"""Explicit local-query KV-AllGather scheduling for DeepSeek sparse attention."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from hyper_parallel.components.functional.npu_fusion_attention import resolve_packed_sequence_lengths
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.deepseek_sparse_attention import (
    DeepseekSparseAttentionModule,
    SparseAttentionInputs, SparseAttentionSequenceMetadata,
)
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.deepseek_sparse_attention_family import (
    sparse_attention_parallel_spec, validate_sparse_attention_layout,
)
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.distributed.module_binding import ParallelBinding, ParallelModuleSpec


@dataclass(frozen=True)
class CPSparseAttentionSequenceMetadata(SparseAttentionSequenceMetadata):
    """CP kernel segments and optional ranges into the flattened global key bank.

    ``key_ranges`` records compacted packed-document key prefixes when needed.
    """

    key_ranges: tuple[tuple[int, int], ...] = ()


def _split_packed_prefixes(
    queries: Sequence[int], keys: Sequence[int], *, global_seq_len: int, local_seq_len: int, rank: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[tuple[int, int], ...]]:
    """Pair each contiguous local Q segment with its complete document KV prefix."""
    query_ends, key_ends, key_ranges = [], [], []
    query_start = key_start = query_total = key_total = 0
    for query_end, key_end in zip(queries, keys):
        for row in range(query_start // global_seq_len, (query_end - 1) // global_seq_len + 1):
            shard_start = row * global_seq_len + rank * local_seq_len
            begin, end = max(query_start, shard_start), min(query_end, shard_start + local_seq_len)
            if begin >= end:
                continue
            prefix_end = key_end - (query_end - end)
            query_total += end - begin
            key_total += prefix_end - key_start
            query_ends.append(query_total)
            key_ends.append(key_total)
            key_ranges.append((key_start, prefix_end))
        query_start, key_start = query_end, key_end
    return tuple(query_ends), tuple(key_ends), tuple(key_ranges)


def _project_ends(
    boundaries: Sequence[int], *, global_seq_len: int, local_seq_len: int, rank: int, query: bool,
) -> tuple[int, ...]:
    """Intersect every document with the Q shard or causal KV prefix in each row."""
    previous = total = 0
    result = []
    for end in boundaries:
        length = 0
        for row in range(previous // global_seq_len, (end - 1) // global_seq_len + 1):
            row_start = row * global_seq_len
            begin = row_start + rank * local_seq_len if query else row_start
            stop = row_start + (rank + 1) * local_seq_len
            length += max(0, min(end, stop) - max(previous, begin))
        total += length
        result.append(total)
        previous = end
    return tuple(result)


def _project_rank_metadata(
    queries: Sequence[int], keys: Sequence[int], *, global_length: int, local_seq_len: int,
    rank: int, compact: bool,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[tuple[int, int], ...]]:
    """Project one rank's sequence metadata and causal KV prefixes."""
    if compact:
        return _split_packed_prefixes(
            queries, keys, global_seq_len=global_length, local_seq_len=local_seq_len, rank=rank,
        )
    query = _project_ends(
        queries, global_seq_len=global_length, local_seq_len=local_seq_len, rank=rank, query=True,
    )
    key = _project_ends(
        keys, global_seq_len=global_length, local_seq_len=local_seq_len, rank=rank, query=False,
    )
    return query, key, ()


def build_cp_sequence_metadata(
    *, batch_size: int, local_seq_len: int, device: torch.device, cp_size: int, cp_rank: int,
    actual_seq_len: torch.Tensor | Sequence[int] | None = None, kwargs: Mapping[str, Any] | None = None,
) -> CPSparseAttentionSequenceMetadata:
    """Project each rank's non-empty query fragments and causal KV prefixes.

    Args:
        batch_size: Number of batch-major rows.
        local_seq_len: Equal contiguous token count per row and CP rank.
        device: Kernel metadata device.
        cp_size: Context-parallel degree.
        cp_rank: Rank within the borrowed CP group.
        actual_seq_len: Global cumulative packed endpoints without leading zero.
        kwargs: Supported packed aliases, including packed_seq_params.

    Returns:
        This rank's cumulative Q/K endpoints and the consumed key-bank ranges.
    """
    global_length = local_seq_len * cp_size
    total = batch_size * global_length
    packed = dict(kwargs or {})
    if actual_seq_len is not None:
        packed["actual_seq_len"] = actual_seq_len
    queries, keys = resolve_packed_sequence_lengths(packed, total, total)
    compact = cp_size > 1 and queries is not None
    if queries is None:
        queries = keys = [(row + 1) * global_length for row in range(batch_size)]
    if len(queries) != len(keys):
        raise ValueError("Sparse attention requires the same number of packed Q and KV documents")
    if cp_size > 1 and queries != keys:
        raise ValueError("Sparse attention CP requires matching packed Q and KV document boundaries")
    projected = tuple(
        _project_rank_metadata(
            queries, keys, global_length=global_length, local_seq_len=local_seq_len,
            rank=rank, compact=compact,
        )
        for rank in range(cp_size)
    )
    local_query, local_key, key_ranges = projected[cp_rank]
    return CPSparseAttentionSequenceMetadata(
        local_key[-1] if key_ranges else (cp_rank + 1) * local_seq_len,
        torch.tensor(local_query, dtype=torch.int32, device=device),
        torch.tensor(local_key, dtype=torch.int32, device=device),
        key_ranges,
    )


def _gather_key_banks(
    context: CPContext, overlap: bool,
    index_states: tuple[torch.Tensor, ...], attention_states: tuple[torch.Tensor, ...],
    metadata: CPSparseAttentionSequenceMetadata,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Gather each layer's KV and only a Full layer's Indexer key bank.

    Shared layers consume their leader's already-gathered Indexer states and
    local-query Top-K. Their own main-attention KV must still be exchanged.
    Every rank follows the same construction-time role and collective order.
    """
    query, latent_kv, query_rope, key_rope = attention_states
    tensors = (index_states[1], latent_kv, key_rope) if index_states else (latent_kv, key_rope)
    if overlap:
        pending = tuple(context.launch_gather_sequence(tensor, dim=1) for tensor in tensors)
        gathered = tuple(receipt.wait()[0] for receipt in pending)
    else:
        gathered = tuple(context.gather_sequence(tensor, dim=1)[0] for tensor in tensors)
    indexer_bank_count = 1 if index_states else 0
    if metadata.key_ranges:
        # Repeated prefixes remain in autograd so their key gradients accumulate
        # before the existing gather adjoint reduces them to the source shards.
        gathered = (
            torch.cat([tensor.flatten(0, 1)[begin:end] for begin, end in metadata.key_ranges]).unsqueeze(0)
            for tensor in gathered
        )
    else:
        gathered = (
            tensor[:, :metadata.kv_prefix_length].contiguous() for tensor in gathered
        )
    if indexer_bank_count:
        index_key, latent_kv, key_rope = gathered
        ready_index_states = (index_states[0], index_key, index_states[2])
    else:
        latent_kv, key_rope = gathered
        ready_index_states = ()
    return ready_index_states, (query, latent_kv, query_rope, key_rope)


class CPDeepseekSparseAttentionModule(DeepseekSparseAttentionModule):
    """Borrow CP transport while reusing the local constructor and kernel stages.

    Binding installs the borrowed context on each instance; construction needs no mesh.
    """

    _cp_context: CPContext | None = None

    @staticmethod
    def parallel_module_spec() -> ParallelModuleSpec:
        """Declare operand exchange while the local algorithm owns mathematical dispatch."""
        local_spec = sparse_attention_parallel_spec(module=None, member=None)
        return ParallelModuleSpec(
            "attention.deepseek_sparse_attention.cp", binding_kind="cp",
            stages=local_spec.stages,
            validate=validate_sparse_attention_layout,
        )

    def bind_parallel(self, binding: ParallelBinding) -> None:
        """Borrow an existing CPContext before FSDP installs projection hooks.

        Args:
            binding: Existing CP context and mesh resources owned by the job.
        """
        context = binding.cp_context
        if context is None or context.size <= 1:
            raise ValueError("DeepSeek sparse-attention CP member requires an active CPContext")
        mesh = binding.mesh_binding.mesh_context
        if mesh.cp_size != context.size:
            raise ValueError("Job cp_size must equal the bound CPContext size")
        if self._cp_context is not None and self._cp_context.mesh is not context.mesh:
            raise ValueError("DeepSeek sparse-attention CP member already belongs to another mesh")
        options = getattr(mesh, "cp_config", None)
        if getattr(options, "dsa_kv_cp_strategy", "allgather") != "allgather":
            raise ValueError("DeepSeek sparse attention supports only dsa_kv_cp_strategy='allgather'")
        overlap = getattr(options, "dsa_comm_overlap", False)
        if not isinstance(overlap, bool):
            raise ValueError("dsa_comm_overlap must be bool")
        super().bind_parallel(binding)
        self._cp_context = context
        self.cp_comm_overlap = overlap

    def prepare_key_bank(
        self, index_states: tuple[torch.Tensor, ...], attention_states: tuple[torch.Tensor, ...],
        metadata: CPSparseAttentionSequenceMetadata,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Gather owned banks in fixed order and consume their causal prefixes.

        All readiness receipts belong to this invocation. The existing gather
        adjoint sums consumers into each source shard, including the zero
        gradients from unused suffix tokens.

        Args:
            index_states: Local indexer query, key and weight tensors.
            attention_states: Local attention query, latent KV and rotary tensors.
            metadata: Compact Q/K endpoints and ranges for this CP rank.

        Returns:
            Indexer and attention operands with compacted global key banks.
        """
        return _gather_key_banks(self._cp_context, self.cp_comm_overlap, index_states, attention_states, metadata)

    def exchange_attention(self, inputs: SparseAttentionInputs) -> SparseAttentionInputs:
        """Return ready key banks without taking ownership of the attention algorithm.

        Args:
            inputs: Invocation-local DSA states and compact sequence metadata.

        Returns:
            The same states with gathered and selected key banks.
        """
        index_states, attention_states = self.prepare_key_bank(
            inputs.index_states, inputs.attention_states, inputs.metadata,
        )
        return SparseAttentionInputs(index_states, attention_states, inputs.metadata, inputs.use_dense)

    def preflight_attention(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None,
        past_key_values: Any | None, position_ids: torch.Tensor | None,
        actual_seq_len: torch.Tensor | Sequence[int] | None,
        kwargs: dict[str, Any], *, use_dense: bool,
    ) -> SparseAttentionSequenceMetadata:
        """Validate every rank's packed geometry before any operand collective.

        Args:
            hidden_states: Local batch-major activation shard.
            attention_mask: Optional Transformers causal-mask carrier.
            past_key_values: Unsupported KV cache input.
            position_ids: Optional local or global position IDs.
            actual_seq_len: Global cumulative TND document endpoints.
            kwargs: Other supported packed-sequence aliases.
            use_dense: Whether the current training stage uses dense warm-up.

        Returns:
            This rank's compact local Q/K endpoints and key ranges.
        """
        del use_dense
        if self._cp_context is None:
            raise ValueError("DeepSeek sparse-attention CP member must be bound before execution")
        self._validate_forward_inputs(hidden_states, attention_mask, past_key_values, position_ids, kwargs)
        return build_cp_sequence_metadata(
            batch_size=hidden_states.shape[0], local_seq_len=hidden_states.shape[1],
            device=hidden_states.device, cp_size=self._cp_context.size, cp_rank=self._cp_context.rank,
            actual_seq_len=actual_seq_len, kwargs=kwargs,
        )
