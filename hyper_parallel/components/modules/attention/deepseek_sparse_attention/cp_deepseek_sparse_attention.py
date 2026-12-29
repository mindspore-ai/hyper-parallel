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
"""Packed CP transport and no-gradient selection scheduling for DeepSeek sparse attention."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import KW_ONLY, dataclass, replace
from typing import Any

import torch

from hyper_parallel.components.attention_layout import resolve_packed_sequence_lengths
from hyper_parallel.components.ops import dsa_indexer_packed
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.deepseek_sparse_attention import (
    DeepseekSparseAttentionModule,
    SparseAttentionInputs, SparseAttentionSequenceMetadata, cumulative_length_tensors,
    _apply_attention_rope, _apply_index_query_rope,
)
from hyper_parallel.components.modules.attention.deepseek_sparse_attention.deepseek_sparse_attention_family import (
    sparse_attention_parallel_spec, validate_sparse_attention_layout,
)
from hyper_parallel.core.activation_memory.api import checkpoint_exclude_wrapper
from hyper_parallel.core.activation_memory.recompute_state import get_recompute_state, is_recomputing
from hyper_parallel.distributed.context_parallel.batch_plan import (
    CPBatchPlan, CPBatchPlanConfig, PackedDocumentPlan, packed_document_plan, prepare_cp_batch,
)
from hyper_parallel.distributed.context_parallel.indexer_balance import launch_indexer_inputs
from hyper_parallel.distributed.context_parallel.sequence_dispatch import (
    async_sequence_dispatch, launch_differentiable_sequence_dispatch,
)
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.distributed.module_binding import ParallelBinding, ParallelModuleSpec

from .cp_kl_overlap import MainKVDispatch

_FORWARD_GRAD = object()


@dataclass(frozen=True)
class CPSparseAttentionSequenceMetadata(SparseAttentionSequenceMetadata):
    """CP kernel segments and optional ranges into the flattened global key bank."""

    key_ranges: tuple[tuple[int, int], ...] = ()
    _: KW_ONLY = KW_ONLY
    document_plan: PackedDocumentPlan | None = None
    aligned_documents: bool = True
    batch_plan: CPBatchPlan | None = None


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
    if queries is None:
        queries = keys = [(row + 1) * global_length for row in range(batch_size)]
    if len(queries) != len(keys):
        raise ValueError("Sparse attention requires the same number of packed Q and KV documents")
    if cp_size > 1 and queries != keys:
        raise ValueError("Sparse attention CP requires matching packed Q and KV document boundaries")
    plan = packed_document_plan(tuple(queries), tuple(keys), batch_size, local_seq_len, cp_size, cp_rank)
    return CPSparseAttentionSequenceMetadata(
        plan.key_ends[-1] if plan.key_ranges else (cp_rank + 1) * local_seq_len,
        *cumulative_length_tensors(plan.query_ends, plan.key_ends, device),
        key_ranges=plan.key_ranges, document_plan=plan, host_lengths=(plan.query_ends, plan.key_ends),
        aligned_documents=queries == keys,
    )


def _pack_key_prefixes(tensor: torch.Tensor, ranges: tuple) -> torch.Tensor:
    """Pack active prefixes without copying the common single-range case."""
    flat = tensor.flatten(0, 1)
    parts = [flat[begin:end] for begin, end in ranges]
    return (parts[0] if len(parts) == 1 else torch.cat(parts)).unsqueeze(0)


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
            _pack_key_prefixes(tensor, metadata.key_ranges)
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


@dataclass
class _PendingMainBanks:
    """Consume the latent KV and RoPE K exchanges once in their shared prefix order."""

    receipts: tuple[Any, ...] | None
    key_ranges: tuple | None

    def wait(self) -> tuple[torch.Tensor, ...]:
        """Wait before reading transport outputs and return native-compatible layouts."""
        if self.receipts is None:
            raise RuntimeError("Main key-bank exchange was already consumed")
        banks = []
        while self.receipts:
            receipt, self.receipts = self.receipts[0], self.receipts[1:]
            result = receipt.wait()
            banks.append(result if self.key_ranges is None else _pack_key_prefixes(result[0], self.key_ranges))
        self.receipts = None
        return tuple(banks)


@dataclass
class _PendingExchange:
    """Keep only outstanding transport receipts during a single CP invocation."""

    worker: Any = None
    index: Any = None
    main: _PendingMainBanks | None = None
    topk: Any = None

    def drain(self) -> None:
        """Finish posted transfers even on non-reentrant checkpoint early stop."""
        with torch.no_grad(), ExitStack() as drains:
            if self.worker is not None:
                for transfer in self.worker.transfers:
                    if not transfer.consumed:
                        drains.callback(transfer.work.wait)
            if self.index is not None and not self.index.waited:
                drains.callback(self.index.wait)
            if self.main is not None:
                for receipt in self.main.receipts or ():
                    drains.callback(receipt.wait)
            if self.topk is not None and not self.topk.consumed:
                drains.callback(self.topk.wait)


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
        if self.kv_cp_size != context.size:
            raise ValueError("kv_cp_size must equal the bound CPContext size")
        if self._cp_context is not None and self._cp_context.mesh is not context.mesh:
            raise ValueError("DeepSeek sparse-attention CP member already belongs to another mesh")
        super().bind_parallel(binding)
        self._cp_context = context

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

    def _can_stage(self, metadata: CPSparseAttentionSequenceMetadata, use_dense: bool) -> bool:
        """Keep the same schedule on both sides of a non-reentrant checkpoint."""
        if (not self.cp_staged_overlap or use_dense or not self.training or self.freeze_dsa
                or not self.aux_loss_coefficient or self._index_share_leader is not None
                or self._tp_size != 1 or metadata.batch_plan is None or metadata.host_lengths is None
                or torch.compiler.is_compiling()):
            return False
        state = get_recompute_state()
        if state is not None and not state.get_resource(_FORWARD_GRAD, torch.is_grad_enabled):
            return False
        plan = metadata.batch_plan.for_ratio(1)
        return bool(torch.is_grad_enabled() and plan.main_route is not None and plan.main_route.needs_exchange)

    def prepare_attention_inputs(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        metadata: CPSparseAttentionSequenceMetadata, *, use_dense: bool,
    ) -> SparseAttentionInputs:
        """Keep owner Q inside this invocation but project it after TopK submission.

        Args:
            hidden_states: Local hidden states.
            position_embeddings: Original-position cosine/sine tensors, or None.
            metadata: Owner geometry and optional shared CP plan.
            use_dense: Whether this invocation uses dense warm-up instead of sparse selection.
        """
        if self._can_stage(metadata, use_dense):
            return SparseAttentionInputs(
                (), (), metadata, False, position_embeddings=position_embeddings, staged_hidden=hidden_states,
            )
        if (self.indexer is None or use_dense or not self.cp_comm_overlap or metadata.batch_plan is None
                or metadata.batch_plan.for_ratio(1).worker_route is None):
            return super().prepare_attention_inputs(
                hidden_states, position_embeddings, metadata, use_dense=use_dense,
            )
        qr, index_states, states = self._project_local_inputs(
            hidden_states, position_embeddings, use_dense=use_dense, defer_index_query=True,
        )
        return SparseAttentionInputs(index_states, states, metadata, use_dense, qr, position_embeddings)

    def _enable_indexer_exclusion(self) -> None:
        """Exclude the completed owner result without caching async handles or worker buffers."""
        super()._enable_indexer_exclusion()
        object.__setattr__(self, "_finish_worker_topk", checkpoint_exclude_wrapper(self._finish_worker_topk))

    @staticmethod
    def _finish_worker_topk(pending: Any) -> torch.Tensor:
        """Restore the original owner order exactly once, after the optional overlap window."""
        return pending.wait().unsqueeze(1)

    def _launch_worker_inputs(self, inputs: SparseAttentionInputs) -> Any:
        """Launch detached selection operands; owner learning tensors stay local."""
        plan = inputs.metadata.batch_plan
        route = plan.for_ratio(1).worker_route
        qr, weights = inputs.query_residual, inputs.index_states[2]
        embeddings = inputs.position_embeddings
        if embeddings is None:
            shape = (1, qr.shape[1], self.qk_rope_head_dim)
            embeddings = (qr.new_ones(shape), qr.new_zeros(shape))
        else:
            embeddings = tuple(value.unsqueeze(0) if value.ndim == 2 else value for value in embeddings)
        return launch_indexer_inputs(
            qr, weights, embeddings, plan.lengths, 1, plan.config.mode, self._cp_context.mesh.get_group(),
            plan.config.block_size, plan.config.zigzag_min_length, prepared_route=route,
        )

    def _launch_index_bank(self, inputs: SparseAttentionInputs) -> Any:
        """Submit selection/learning keys before the larger main bank."""
        plan = inputs.metadata.batch_plan.for_ratio(1)
        context, group = self._cp_context, self._cp_context.mesh.get_group()
        if plan.index_key is None:
            return context.launch_gather_sequence(inputs.index_states[1], dim=1)
        if inputs.metadata.batch_plan.config.mode == "none":
            return launch_differentiable_sequence_dispatch(inputs.index_states[1], 1, plan.index_key.dispatch, group)
        route, gradient = plan.index_key.dispatch, plan.index_key.gradient
        if self.exclude_indexer_recompute and is_recomputing():
            # Cached TopK makes worker-only rows unnecessary. Keep the same owner adjoint.
            route = gradient.route
            gradient = replace(gradient, start=0)
        return async_sequence_dispatch(inputs.index_states[1], 1, route, group, gradient=gradient)

    def _launch_main_banks(self, inputs: SparseAttentionInputs) -> _PendingMainBanks:
        """Submit latent KV and RoPE K separately to preserve their contiguous field layouts."""
        plan = inputs.metadata.batch_plan.for_ratio(1)
        context, group = self._cp_context, self._cp_context.mesh.get_group()
        banks = (inputs.attention_states[1], inputs.attention_states[3])
        receipts = []
        try:
            for bank in banks:
                receipt = (context.launch_gather_sequence(bank, dim=1) if plan.main_route is None
                           else launch_differentiable_sequence_dispatch(bank, 1, plan.main_route, group))
                receipts.append(receipt)
        except BaseException:
            with torch.no_grad():
                for receipt in receipts:
                    receipt.wait()
            raise
        return _PendingMainBanks(tuple(receipts), inputs.metadata.key_ranges if plan.main_route is None else None)

    def _select_worker_queries(self, exchange: Any, worker: tuple,
                               selection_key: torch.Tensor, key_plan: Any) -> Any:
        """Produce document-local IDs and launch their return without repeating LI at the owner."""
        query, weights = worker
        if query is None:
            selected = weights.new_empty((0, self.index_topk), dtype=torch.int32)
        else:
            segments = exchange.route.segments
            if key_plan is not None:
                segments = key_plan.map_segments(segments)
            with torch.no_grad():
                selected = dsa_indexer_packed(
                    query, selection_key, weights, None, None, self.index_topk, segments=segments,
                )[0][:, 0]
        return exchange.launch_result(selected)

    @staticmethod
    def _consume_index_bank(pending: Any, inputs: SparseAttentionInputs) -> tuple:
        """Keep worker-only K detached while owner prefixes retain their adjoint."""
        plan = inputs.metadata.batch_plan.for_ratio(1).index_key
        if plan is not None:
            if inputs.metadata.batch_plan.config.mode == "none":
                key = pending.wait()
                return key.detach(), plan.owner_view(key)
            return pending.wait_with_gradient()
        selection_key = pending.wait()[0]
        return selection_key, _pack_key_prefixes(selection_key, inputs.metadata.key_ranges)

    def _prepare_worker_queries(self, exchange: Any, inputs: SparseAttentionInputs) -> tuple | None:
        """Consume received rows before worker projection, without building a learning graph."""
        if exchange is None:
            return None
        qr, weights, cos, sin = exchange.wait()
        query = None
        if exchange.route.query_count:
            query = self.project_worker_index_query(
                qr, (cos, sin) if inputs.position_embeddings is not None else None, exchange.owner_queries,
            )
        return query, weights

    def _owner_index_query(self, inputs: SparseAttentionInputs) -> torch.Tensor:
        """Build the original owner's learning query without waiting for selected IDs."""
        query = self.indexer.wq_b(inputs.query_residual.detach()).view(
            *inputs.query_residual.shape[:2], self.num_index_heads, self.index_head_dim,
        )
        return _apply_index_query_rope(
            query, inputs.position_embeddings, self.qk_rope_head_dim, self.index_rotary_interleaved,
        )

    def _stage_projections(self, inputs: SparseAttentionInputs, pending: _PendingExchange,
                           balanced: bool, replay: bool) -> SparseAttentionInputs:
        """Start selection transport before expanding the main query."""
        hidden = inputs.staged_hidden
        embeddings = inputs.position_embeddings
        weights = self._project_index_weights(hidden)
        latents = self._project_latents(hidden)
        inputs = replace(inputs, query_residual=latents[0], index_states=(None, None, weights))
        if balanced and not replay:
            pending.worker = self._launch_worker_inputs(inputs)
        key = _apply_index_query_rope(
            self._project_index_key(hidden), embeddings, self.qk_rope_head_dim, self.index_rotary_interleaved,
        )
        inputs = replace(inputs, index_states=(None, key, weights), staged_hidden=None)
        pending.index = self._launch_index_bank(inputs)
        _, states = self._project_main(*latents, use_dense=False, defer_absorption=True)
        query, latent, qr, kr = states
        qr, kr = _apply_attention_rope(qr, kr, embeddings, interleaved=self.rotary_interleaved)
        return replace(inputs, attention_states=(query, latent, qr, kr))

    def _stage_absorption(self, inputs: SparseAttentionInputs, pending: _PendingExchange,
                          balanced: bool) -> SparseAttentionInputs:
        """Submit both main banks before the large Q absorption BMM."""
        pending.main = self._launch_main_banks(inputs)
        latent, rotary = pending.main.receipts
        links = (latent.local, latent.send, rotary.local, rotary.send)
        query, *others = inputs.attention_states
        index_route = None
        if balanced:
            index_route = inputs.metadata.batch_plan.for_ratio(1).index_key.gradient.route
            links += (inputs.index_states[1], query, self._absorption_weight(query.shape[2]))
            # The joint node supplies this adjoint while dIndex K travels to its owners.
            with torch.no_grad():
                absorbed = self._absorb_query(query)
        else:
            absorbed = self._absorb_query(query)
        dispatch = MainKVDispatch(latent.route, latent.group, links, index_route)
        return replace(inputs, attention_states=(absorbed, *others), main_dispatch=dispatch)

    def _staged_exchange(self, inputs: SparseAttentionInputs) -> SparseAttentionInputs:
        """Restore owner projections before the first consumer of returned selection IDs."""
        plan = inputs.metadata.batch_plan.for_ratio(1)
        balanced = plan.worker_route is not None
        replay = self.exclude_indexer_recompute and is_recomputing()
        pending = _PendingExchange()
        try:
            inputs = self._stage_projections(inputs, pending, balanced, replay)
            inputs = self._stage_absorption(inputs, pending, balanced)
            worker = self._prepare_worker_queries(pending.worker, inputs)
            query, _, qr, _ = inputs.attention_states
            owner = None
            if pending.worker is not None:
                selection, owner = self._consume_index_bank(pending.index, inputs)
                pending.topk = self._select_worker_queries(pending.worker, worker, selection.detach(), plan.index_key)
            index_query = self._owner_index_query(inputs)
            query, qr = query.contiguous(), qr.contiguous()
            if owner is None:
                _, owner = self._consume_index_bank(pending.index, inputs)
            weights = inputs.index_states[2]
            if balanced:
                selected = self._finish_worker_topk(pending.topk)
            else:
                selected = self._owner_topk(index_query, owner, weights, inputs.metadata, self.index_topk)
            latent, kr = pending.main.wait()
            return replace(inputs, index_states=(index_query, owner, weights),
                           attention_states=(query, latent, qr, kr), selected=selected,
                           query_residual=None, position_embeddings=None)
        except BaseException:
            pending.drain()
            raise

    def _consume_banks(self, inputs: SparseAttentionInputs, exchange: Any, index_pending: Any,
                       main_pending: _PendingMainBanks) -> tuple:
        """Wait for banks before worker projection only in the synchronous schedule."""
        if self.cp_comm_overlap:
            worker = self._prepare_worker_queries(exchange, inputs)
            selection_key, owner_key = self._consume_index_bank(index_pending, inputs)
            return worker, selection_key, owner_key, None
        selection_key, owner_key = self._consume_index_bank(index_pending, inputs)
        main = main_pending.wait()
        return self._prepare_worker_queries(exchange, inputs), selection_key, owner_key, main

    def exchange_attention(self, inputs: SparseAttentionInputs) -> SparseAttentionInputs:
        """Exchange banks and sparse selection while retaining the original owner learning layout.

        Args:
            inputs: Invocation-owned projection states and prepared metadata.
        """
        if inputs.staged_hidden is not None:
            return self._staged_exchange(inputs)
        if inputs.metadata.batch_plan is None:
            index, attention = self.prepare_key_bank(inputs.index_states, inputs.attention_states, inputs.metadata)
            return replace(inputs, index_states=index, attention_states=attention, query_residual=None,
                           position_embeddings=None)
        if not inputs.index_states:
            # Shared layers reuse leader selection and differentiable Indexer
            # projections; only their own main-attention KV is exchanged.
            main = self._launch_main_banks(inputs).wait()
            query, _, query_rope, _ = inputs.attention_states
            return replace(inputs, attention_states=(query, main[0], query_rope, main[1]),
                           query_residual=None, position_embeddings=None)
        return self._exchange_with_indexer(inputs)

    def _exchange_with_indexer(self, inputs: SparseAttentionInputs) -> SparseAttentionInputs:
        """Submit the ordinary planned exchanges after local projections."""
        plan = inputs.metadata.batch_plan.for_ratio(1)
        balanced = not inputs.use_dense and plan.worker_route is not None
        replay = self.exclude_indexer_recompute and is_recomputing()
        exchange = self._launch_worker_inputs(inputs) if balanced and not replay else None
        index_pending = self._launch_index_bank(inputs)
        main_pending = self._launch_main_banks(inputs)
        worker, selection_key, owner_key, main = self._consume_banks(inputs, exchange, index_pending, main_pending)
        index_query, _, weights = inputs.index_states
        selected = pending_topk = None
        if exchange is not None:
            pending_topk = self._select_worker_queries(exchange, worker, selection_key.detach(), plan.index_key)
        elif not balanced and not inputs.use_dense:
            selected = self._owner_topk(index_query, owner_key, weights, inputs.metadata, self.index_topk)
        if balanced and not self.cp_comm_overlap:
            selected = self._finish_worker_topk(pending_topk)
        if index_query is None:
            # Owner learning is independent of TopK. Keep its parameter call
            # inside the same FSDP/checkpoint boundary, after return submission.
            index_query = self._owner_index_query(inputs)
        query, _, query_rope, _ = inputs.attention_states
        if not inputs.use_dense:
            # These copies do not depend on returned IDs. Keep them before wait
            # so the same layouts used by SFA and KL can cover TopK transport.
            query, query_rope = query.contiguous(), query_rope.contiguous()
        if main is None:
            main = main_pending.wait()
        if balanced and self.cp_comm_overlap:
            selected = self._finish_worker_topk(pending_topk)
        return replace(inputs, index_states=(index_query, owner_key, weights),
                       attention_states=(query, main[0], query_rope, main[1]), selected=selected,
                       query_residual=None, position_embeddings=None)

    def preflight_attention(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None,
        past_key_values: Any | None, position_ids: torch.Tensor | None,
        actual_seq_len: torch.Tensor | Sequence[int] | None,
        kwargs: dict[str, Any], *, use_dense: bool,
    ) -> SparseAttentionSequenceMetadata:
        """Validate every rank's packed geometry before any operand collective.

        Args:
            hidden_states: Local hidden states in batch-sequence-hidden layout.
            attention_mask: Optional causal-mask carrier; document ends define isolation.
            past_key_values: Reserved cache argument; training does not accept a KV cache.
            position_ids: Optional original token positions for the model rotary contract.
            actual_seq_len: Global cumulative document ends supplied by the caller.
            kwargs: Additional sequence metadata and optional immutable CP batch plan.
            use_dense: Whether this invocation uses dense warm-up instead of sparse attention.
        """
        if self._cp_context is None:
            raise ValueError("DeepSeek sparse-attention CP member must be bound before execution")
        self._validate_forward_inputs(hidden_states, attention_mask, past_key_values, position_ids, kwargs)
        metadata = build_cp_sequence_metadata(
            batch_size=hidden_states.shape[0], local_seq_len=hidden_states.shape[1],
            device=hidden_states.device, cp_size=self._cp_context.size, cp_rank=self._cp_context.rank,
            actual_seq_len=actual_seq_len, kwargs=kwargs,
        )
        advanced = (self.indexer_load_balance != "none"
                    or self.main_kv_comm != "all_gather" or self.index_k_comm != "all_gather")
        if not advanced and not self.cp_comm_overlap and kwargs.get("cp_batch_plan") is None:
            return metadata
        if not metadata.aligned_documents:
            if advanced or kwargs.get("cp_batch_plan") is not None:
                raise ValueError("DSA advanced CP options require matching self-attention document boundaries")
            return metadata
        if hidden_states.shape[0] != 1:
            if advanced or kwargs.get("cp_batch_plan") is not None:
                raise ValueError(
                    "DSA advanced CP options and prepared plans require physical batch one; flatten before CP"
                )
            return metadata
        return self._prepare_batch_metadata(metadata, kwargs.get("cp_batch_plan"), use_dense=use_dense)

    def _prepare_batch_metadata(self, metadata: SparseAttentionSequenceMetadata, prepared: CPBatchPlan | None,
                                *, use_dense: bool) -> SparseAttentionSequenceMetadata:
        """Validate and bind an invocation plan, bypassing worker selection during dense warm-up."""
        config = CPBatchPlanConfig(
            self._cp_context.size, self._cp_context.rank, ratios=(1,), windows=(),
            mode=self.indexer_load_balance, block_size=self.indexer_balance_block_size,
            zigzag_min_length=self.indexer_zigzag_min_length,
            main_kv_comm=self.main_kv_comm, index_k_comm=self.index_k_comm,
        )
        if prepared is not None:
            if not isinstance(prepared, CPBatchPlan) or prepared.config != config:
                raise ValueError("Prepared DSA batch options differ from the attention module")
            prepared.validate(metadata.document_plan.lengths, config.size, config.rank)
        if use_dense and config.mode != "none":
            config = replace(config, mode="none", block_size=None, zigzag_min_length=None)
            prepared = None
        if prepared is None:
            prepared = prepare_cp_batch(metadata.document_plan.lengths, config)
        return replace(metadata, batch_plan=prepared)
