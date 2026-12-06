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
"""CSA2 parallel stages: bank exchange, Indexer dispatch and internal head SUM."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable
import torch.distributed._functional_collectives as funcol

from hyper_parallel.components.quantization.quantizers.csa2 import CSA2CacheQuantizer
from hyper_parallel.components.quantization.tensor.csa2_cache_tensor import CSA2CacheTensor
from hyper_parallel.core.activation_memory.api import checkpoint_exclude_wrapper
from hyper_parallel.core.activation_memory.recompute_state import is_recomputing
from hyper_parallel.core.utils.communication import differentiable_all_to_all_single
from hyper_parallel.distributed.context_parallel.compressed_document import (
    document_compression_plan, launch_compressed_bank,
)
from hyper_parallel.distributed.context_parallel.csa2_cache_transport import (
    launch_packed_bank_gather, launch_packed_sequence_dispatch,
)
from hyper_parallel.distributed.context_parallel.indexer_balance import (
    launch_indexer_inputs, resolve_indexer_balance_block_size, validate_indexer_hybrid_threshold,
)
from hyper_parallel.distributed.context_parallel.sequence_dispatch import (
    async_sequence_dispatch, document_prefix_route, sliding_window_route,
)
from .compressed_sparse_attention2 import (
    CSA2AttentionInputs, CSA2DocumentInputs,
    SharedCompressedAttentionState, _apply_v41_rope,
)
from .compressor import CSA2Compressor
from .document_layout import SharedCompressedPackedSequence
from .indexer import CSA2Indexer, CSA2IndexerOutput
from .quantize_compressed_sparse_attention2 import QuantizeCompressedSparseAttention2Module


def _exchange_boundary(tensor: torch.Tensor, route: Any, context: Any) -> torch.Tensor:
    """Complete projected boundary rows, including reverse participation for empty receives."""
    if not route.needs_exchange:
        return tensor
    local = tensor.movedim(1, 0).contiguous()
    parts = [local.narrow(0, offset, count)
             for offset, count in zip(route.send_offsets, route.input_splits) if count]
    send = torch.cat(parts, dim=0) if parts else local[:0]
    received = differentiable_all_to_all_single(
        send, list(route.input_splits), list(route.output_splits), group=context.mesh.get_group(),
    )
    return torch.cat((received, local), dim=0).movedim(0, 1).contiguous()


class _IndexGradientInput(torch.autograd.Function):
    """Wait at the source K projection, after independent ready branches may run."""

    @staticmethod
    def forward(ctx: Any, state: Any, key: torch.Tensor) -> torch.Tensor:
        """Attach the consumer edge before independent owner Q/weights projections."""
        ctx.state = state
        return key.new_empty(0)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, _token: torch.Tensor) -> tuple:
        """Consume the completed SUM through the explicit empty dependency edge."""
        return None, ctx.state.finish_backward()


class _IndexGradientOutput(torch.autograd.Function):
    """Submit one reduction after all shared Index K consumers contribute."""

    @staticmethod
    def forward(ctx: Any, state: Any, _token: torch.Tensor, gathered: torch.Tensor) -> torch.Tensor:
        """Publish a single bank edge to the source and all Reindex consumers."""
        ctx.state = state
        return gathered.view_as(gathered)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_bank: torch.Tensor) -> tuple:
        """Launch before letting autograd visit independent local projection nodes."""
        ctx.state.launch_backward(grad_bank)
        # Only a dependency token traverses the graph; the state owns the pending SUM.
        return None, grad_bank.new_empty(0), None


class _IndexGradientGather:
    """Floating Index K AG with a separate RS consumer wait, per forward invocation.

    Complete first-order backward is required. This preserves the baseline
    SUM dtype and rank order; it never reduces an incomplete shared-bank gradient.
    """

    def __init__(self, key: torch.Tensor, counts: tuple[int, ...], context: Any, launch: Callable) -> None:
        self.group, self.rank = context.mesh.get_group(), context.rank
        self.counts, self.capacity = counts, max(counts)
        self.pending = None
        self.local_edge = _IndexGradientInput.apply(self, key)
        self.forward_handle = launch_compressed_bank(key, counts, launch)

    def wait(self) -> torch.Tensor:
        """Finish the original forward AG and replace only its backward schedule."""
        handle, self.forward_handle = self.forward_handle, None
        if handle is None:
            raise RuntimeError("Index K forward receipt was already consumed")
        with torch.no_grad():
            bank = handle.wait()
        local_edge, self.local_edge = self.local_edge, None
        return _IndexGradientOutput.apply(self, local_edge, bank)

    def drain(self) -> None:
        """Complete a receipt left by checkpoint early-stop without attaching a graph."""
        handle, self.forward_handle = self.forward_handle, None
        if handle is not None:
            with torch.no_grad():
                handle.wait()
        self.local_edge = None

    def launch_backward(self, gradient: torch.Tensor) -> None:
        """Submit the baseline SUM RS, restoring only actual owner padding."""
        if self.pending is not None:
            raise RuntimeError("Index K backward reduction was submitted twice")
        rows = gradient.movedim(1, 0).contiguous()
        if all(count == self.capacity for count in self.counts):
            send = rows
        else:
            send = rows.new_zeros((len(self.counts) * self.capacity, *rows.shape[1:]))
            cursor = 0
            for rank, count in enumerate(self.counts):
                send.narrow(0, rank * self.capacity, count).copy_(rows.narrow(0, cursor, count))
                cursor += count
        output = rows.new_empty((self.capacity, *rows.shape[1:]))
        with torch.profiler.record_function("csa2.index_k.backward.launch"):
            work = dist.reduce_scatter_tensor(output, send, op=dist.ReduceOp.SUM,
                                               group=self.group, async_op=True)
        self.pending = send, output, work

    def finish_backward(self) -> torch.Tensor:
        """Wait immediately before Index K RoPE/norm/WK consume the owner gradient."""
        if self.pending is None:
            raise RuntimeError("Index K gradient reached its consumer before submission")
        _send, output, work = self.pending
        with torch.profiler.record_function("csa2.index_k.backward.wait"):
            work.wait()
        local = output[:self.counts[self.rank]].movedim(0, 1).contiguous()
        self.pending = None
        return local


class _MainGradientInput(torch.autograd.Function):
    """Delay the owned bank gradient until main-Q and student KL VJPs finish."""

    @staticmethod
    def forward(ctx: Any, session: Any, bank: torch.Tensor, qr: torch.Tensor) -> tuple:
        """Route the query dependency while retaining the owned-bank input edge.

        Args:
            ctx: Autograd invocation context.
            session: Per-forward communication state.
            bank: Locally owned bank with its Compressor gradient edge.
            qr: Query input whose backward can run during the exchange.
        """
        ctx.session = session
        return qr, bank.new_empty(0)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_qr: torch.Tensor, _token: torch.Tensor) -> tuple:
        """Deliver the owned bank gradient only after the inverse exchange completes.

        Args:
            ctx: Context carrying the matching communication state.
            grad_qr: Completed low-rank query gradient.
            _token: Empty dependency gradient after the student branch completes.
        """
        return None, ctx.session.finish_backward(), grad_qr


class _StudentGradientDependency(torch.autograd.Function):
    """Connect the detached student branch to the main bank's wait boundary."""

    @staticmethod
    def forward(ctx: Any, query: torch.Tensor, weights: torch.Tensor, token: torch.Tensor) -> tuple:
        """Attach student projections to the main-bank completion dependency.

        Args:
            ctx: Autograd invocation context.
            query: Detached-input Index Q projection output.
            weights: Owner Indexer head weights.
            token: Empty dependency attached to the bank wait boundary.
        """
        ctx.token_device, ctx.token_dtype = token.device, token.dtype
        return query, weights

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_query: torch.Tensor, grad_weights: torch.Tensor) -> tuple:
        """Release the dependency after KLGrad produces the student input gradients.

        This edge does not wait for the separate student parameter VJPs.

        Args:
            ctx: Context retaining the dependency tensor metadata.
            grad_query: Index Q gradient.
            grad_weights: Indexer head-weight gradient.
        """
        return grad_query, grad_weights, torch.empty(0, device=ctx.token_device, dtype=ctx.token_dtype)


class _MainGradientOutput(torch.autograd.Function):
    """Submit the sum of all bank consumers before releasing the source VJPs."""

    @staticmethod
    def forward(ctx: Any, session: Any, token: torch.Tensor, query: torch.Tensor,
                loss: torch.Tensor, bank: torch.Tensor) -> tuple:
        """Expose one bank edge shared by all downstream attention consumers.

        Args:
            ctx: Autograd invocation context.
            session: Per-forward communication state.
            token: Empty dependency attached to the bank wait boundary.
            query: Expanded source main query.
            loss: Source scalar auxiliary edge for the original teacher.
            bank: Communicated main bank shared by downstream layers.
        """
        ctx.session = session
        ctx.token_device, ctx.token_dtype = token.device, token.dtype
        return query, loss, bank

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_query: torch.Tensor, grad_loss: torch.Tensor, grad_bank: torch.Tensor) -> tuple:
        """Submit the accumulated bank gradient before releasing source computation.

        Args:
            ctx: Context retaining this forward's communication state.
            grad_query: Main query gradient.
            grad_loss: Auxiliary seed for the source student.
            grad_bank: Accumulated main bank gradient from all consumers.
        """
        ctx.session.launch_backward(grad_bank)
        token = torch.empty(0, device=ctx.token_device, dtype=ctx.token_dtype)
        return None, token, grad_query, grad_loss, None


class _MainGradientSchedule:
    """Per-forward main-bank lifetime; only complete first-order backward is supported.

    All shared consumers use the same output edge. The token also gates the
    source main-query VJP and the detached student KL VJP, so the owner bank cannot be
    consumed before the inverse exchange completes. No global engine state or
    source-layer mutable slot is used.
    """

    def __init__(self, route: Any, group: Any) -> None:
        self.route, self.group = route, group
        self.forward_handle = None
        self.token = None
        self.pending = None

    def attach(self, bank: torch.Tensor, qr: torch.Tensor) -> torch.Tensor:
        """Keep the gradient edge before main query expansion.

        Args:
            bank: Locally owned compressed KV before communication.
            qr: Source low-rank query before head expansion.
        """
        qr, self.token = _MainGradientInput.apply(self, bank, qr)
        return qr

    def attach_student(self, indexed: CSA2IndexerOutput) -> None:
        """Preserve the real Indexer detach while gating the later KL gradient.

        Args:
            indexed: Owner student projections and discrete selection.
        """
        indexed.index_query, indexed.merge_weight = _StudentGradientDependency.apply(
            indexed.index_query, indexed.merge_weight, self.token,
        )

    def wait_forward(self) -> torch.Tensor:
        """Complete the forward transfer; the paired nodes own its derivative."""
        handle, self.forward_handle = self.forward_handle, None
        if handle is None:
            raise RuntimeError("Main backward schedule has no forward receipt")
        with torch.no_grad():
            return handle.wait()

    def drain_forward(self) -> None:
        """Release an outstanding forward receipt when checkpoint replay stops early."""
        if self.forward_handle is not None:
            self.wait_forward()

    def expose(self, query: torch.Tensor, loss: torch.Tensor, bank: torch.Tensor) -> tuple:
        """Use this exact bank and loss for every downstream shared consumer.

        Args:
            query: Source main query after expansion and RoPE.
            loss: Source auxiliary loss carrier; its metric is published separately.
            bank: Forward communication result consumed by shared attention.
        """
        outputs = _MainGradientOutput.apply(self, self.token, query, loss, bank)
        self.token = None
        return outputs

    def launch_backward(self, grad: torch.Tensor) -> None:
        """Submit the inverse exchange without changing baseline SUM precision/order.

        Args:
            grad: Bank gradient accumulated from all shared consumers.
        """
        if self.pending is not None:
            raise RuntimeError("Main bank gradient exchange was submitted twice")
        grad = grad.movedim(1, 0)
        route = self.route
        first, last = route.local_output_start, route.local_output_start + route.local_length
        send = torch.cat((grad[:first], grad[last:]), dim=0)
        received = grad.new_empty((sum(route.input_splits), *grad.shape[1:]))
        with torch.profiler.record_function("csa2.main_kv.backward.launch"):
            work = dist.all_to_all_single(
                received, send, output_split_sizes=list(route.input_splits),
                input_split_sizes=list(route.output_splits), group=self.group, async_op=True,
            )
        local = grad[first:last].clone(memory_format=torch.contiguous_format)
        self.pending = local, send, received, work

    def finish_backward(self) -> torch.Tensor:
        """Wait at the first compressor-gradient consumer and release all buffers."""
        if self.pending is None:
            raise RuntimeError("Main bank gradient reached its consumer before submission")
        local, _send, received, work = self.pending
        with torch.profiler.record_function("csa2.main_kv.backward.wait"):
            work.wait()
        cursor = 0
        for offset, count in self.route.owner_ranges():
            if count:
                local.narrow(0, offset, count).add_(received.narrow(0, cursor, count))
                cursor += count
        self.pending = None
        return local.movedim(0, 1).contiguous()


class _CPCompressor(CSA2Compressor):
    """Keep projection and boundary exchange inside the managed compressor call."""

    cp_context = None

    @classmethod
    def from_module(cls, module: CSA2Compressor) -> _CPCompressor:
        """Adopt children by identity without initializing another parameter tree."""
        result = object.__new__(cls)
        torch.nn.Module.__init__(result)  # pylint: disable=unnecessary-dunder-call
        for name, child in module.named_children():
            result.add_module(name, child)
        for name, parameter in module._parameters.items():  # pylint: disable=protected-access
            result.register_parameter(name, parameter)
        # PyTorch has no public getter for buffer persistence, including None buffers.
        non_persistent_buffers = module._non_persistent_buffers_set  # pylint: disable=protected-access
        for name, buffer in module._buffers.items():  # pylint: disable=protected-access
            result.register_buffer(name, buffer, persistent=name not in non_persistent_buffers)
        result.compress_ratio = module.compress_ratio
        result.apply_rope = module.apply_rope
        result.training = module.training
        return result

    def exchange_blocks(self, projected: torch.Tensor, block_plan: Any) -> torch.Tensor:
        """Exchange only the missing projected rows for locally owned compression blocks."""
        return _exchange_boundary(projected, block_plan.route, self.cp_context)


@dataclass
class _MainAttentionWork:
    """Main KV submission and query work executed after the Index K submission."""

    query_residual: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    launch_main_bank: Callable[[], Any] | None
    compressed_handle: Any = None
    query: torch.Tensor | None = None
    backward_schedule: Any = None


@dataclass
class _PendingAttention:
    """Per-call communication receipts, never stored in cross-layer shared state."""

    query: torch.Tensor
    raw_handle: Any
    compressed_handle: Any
    indexer_output: Any
    raw_offset: int
    main_offset: int
    backward_schedule: Any = None


class _CPIndexer(CSA2Indexer):
    """Schedule shared keys and no-grad qr/TopK while Indexer weights remain resident."""

    cp_context = None
    balance_mode = "none"
    overlap_backward = False
    balance_block_size = None
    zigzag_min_length = None
    _input_region = None
    _result_region = None
    _wait_region = None

    def prepare_key(self, latent: torch.Tensor | None, cos: torch.Tensor, sin: torch.Tensor,
                    index_key: torch.Tensor | None, block_plan: Any, key_position_embeddings: tuple | None) -> Any:
        """Submit Full-layer K; Reindex reuses the already differentiable shared bank."""
        key = self._project_index_key(latent, cos, sin, index_key, key_position_embeddings)
        if not self.owns_key:
            return key
        if self.overlap_backward and self.training and torch.is_grad_enabled() and key.requires_grad:
            if self._qk_policy is not None or isinstance(key, CSA2CacheTensor):
                raise NotImplementedError("Index K backward overlap currently requires a floating bank")
            counts = ((key.shape[1],) * self.cp_context.size if block_plan is None else block_plan.counts)
            if max(counts):
                return _IndexGradientGather(key, counts, self.cp_context, self._launch_bank)
        if self._qk_policy is not None:
            key = CSA2CacheQuantizer("indexer_k").quantize(key)
        if isinstance(key, CSA2CacheTensor):
            group = self.cp_context.mesh.get_group()
            counts = None if block_plan is None else block_plan.counts
            return launch_packed_bank_gather(key, counts, group, self.cp_context.size)
        launch = self._launch_bank
        return launch(key, 1) if block_plan is None else launch_compressed_bank(key, block_plan.counts, launch)

    def _launch_bank(self, tensor: torch.Tensor, dim: int) -> Any:
        """Borrow the framework's differentiable asynchronous sequence gather."""
        return self.cp_context.launch_gather_sequence(tensor, dim=dim).collective

    def exchange_key(self, prepared: Any) -> torch.Tensor:
        """Wait only when the local/worker selection consumes Index K."""
        return prepared if isinstance(prepared, torch.Tensor) else prepared.wait()

    def forward(
            self, hidden_states: torch.Tensor, query_residual: torch.Tensor, latent: torch.Tensor | None,
            compress_position_embeddings: tuple[torch.Tensor, torch.Tensor], *,
            index_key: torch.Tensor | None = None, candidate_blocks: torch.Tensor | None = None,
            reduce_sum: Callable | None = None, query_offset: int = 0,
            minimum_key_indices: torch.Tensor | None = None, query_segments: tuple | None = None,
            document_lengths: tuple[int, ...] = (), prepare_attention: Callable | None = None,
            block_plan: Any = None, key_position_embeddings: tuple | None = None,
            causal_upper: torch.Tensor | None = None, return_scores: bool = False,
    ) -> CSA2IndexerOutput:
        """Reuse local math or dispatch only the discrete selection workload."""
        if self.balance_mode == "none":
            return super().forward(
                hidden_states, query_residual, latent, compress_position_embeddings,
                index_key=index_key, candidate_blocks=candidate_blocks, reduce_sum=reduce_sum,
                query_offset=query_offset, minimum_key_indices=minimum_key_indices,
                query_segments=query_segments, document_lengths=document_lengths,
                prepare_attention=prepare_attention, block_plan=block_plan,
                key_position_embeddings=key_position_embeddings, causal_upper=causal_upper,
                return_scores=return_scores,
            )
        if reduce_sum is not None or self.is_candidate_source or self.uses_candidates:
            raise NotImplementedError("Indexer overlap requires ordinary causal selection and TP=1")
        cos, sin = compress_position_embeddings
        weights = self.weights_proj(hidden_states.detach())
        weights = weights * (self.head_dim**-0.5 * self.global_num_heads**-0.5)
        launch = self._launch_selection if self._input_region is None else self._input_region
        wave = launch(query_residual, weights, (cos, sin), document_lengths)
        prepared_key = self.prepare_key(latent, cos, sin, index_key, block_plan, key_position_embeddings)
        try:
            if prepare_attention is not None:
                prepare_attention()
            prepared = self._prepare_dispatched(wave)
            key = self.exchange_key(prepared_key)
        except BaseException:
            if isinstance(prepared_key, _IndexGradientGather):
                prepared_key.drain()
            raise
        # Recompute must preserve the first-pass cache for later consumers.
        index_key_cache = None
        if isinstance(key, CSA2CacheTensor):
            index_key_cache = key
            key = CSA2CacheQuantizer.dequantize(key)
        select = self._select_dispatched if self._result_region is None else self._result_region
        result = select(prepared, key, return_scores)
        del prepared
        query = self._project_index_query(query_residual, cos, sin)
        if weights.shape[-1] != query.shape[2]:
            raise ValueError("Indexer query and merge weights must have matching head counts")
        finish = self._finish_selection if self._wait_region is None else self._wait_region
        selection = finish(result, return_scores)
        return CSA2IndexerOutput(
            selection[0] if return_scores else selection, key, None, query, weights,
            index_key_cache=index_key_cache, selected_scores=selection[1] if return_scores else None,
        )

    def enable_selection_exclude(self) -> None:
        """Reuse input/selection/result transfers instead of waiting on consumed handles."""
        super().enable_selection_exclude()
        object.__setattr__(self, "_input_region", checkpoint_exclude_wrapper(self._launch_selection))
        object.__setattr__(self, "_result_region", checkpoint_exclude_wrapper(self._select_dispatched))
        object.__setattr__(self, "_wait_region", checkpoint_exclude_wrapper(self._finish_selection))

    @torch.no_grad()
    def _launch_selection(self, qr: torch.Tensor, weights: torch.Tensor, embeddings: tuple, lengths: tuple) -> Any:
        """Use the existing task planner and dtype-preserving input transport."""
        return launch_indexer_inputs(qr, weights, embeddings, lengths, self.compress_ratio, self.balance_mode,
                                     self.cp_context.mesh.get_group(), self.balance_block_size, self.zigzag_min_length)

    @torch.no_grad()
    def _prepare_dispatched(self, wave: Any) -> tuple | None:
        """Expand received qr once; cached selection needs no worker Q during replay."""
        if is_recomputing() and self._result_region is not None:
            # The result and final IDs are checkpoint exclusions. Do not retain expanded
            # worker Q or consume an already finished input receipt during recomputation.
            return None
        qr, weights, cos, sin = wave.wait()
        query = self._project_worker_index_query(qr, cos, sin, wave.owner_queries)
        return query, weights, wave

    @torch.no_grad()
    def _select_dispatched(self, prepared: tuple, key: torch.Tensor, return_scores: bool = False) -> Any:
        """Consume worker Q once and launch the inverse ID transfer."""
        query, weights, wave = prepared
        selection = self._select_indices(query, key, weights, None, 0, None, None, wave.route.segments,
                                         return_scores=return_scores)
        return wave.launch_result(selection[0][0], selection[2][0] if return_scores else None)

    @staticmethod
    @torch.no_grad()
    def _finish_selection(result: Any, return_scores: bool = False) -> torch.Tensor | tuple:
        """Cache completed IDs; replay never consumes an already finished handle."""
        output = result.wait().unsqueeze(0)
        if not return_scores:
            return output
        indices, score_bits = output.chunk(2, dim=-1)
        return indices.contiguous(), score_bits.contiguous().view(torch.float32)


def sum_head_scores(tensor: torch.Tensor, *, group: Any) -> torch.Tensor:
    """Sum TP head contributions before Top-K selection and KL normalization."""
    return funcol.all_reduce(tensor.contiguous(), "sum", group)


class _TPCompressedSparseAttention2(QuantizeCompressedSparseAttention2Module):
    """Only internal head SUM; framework boundaries own input/output TP and SP."""

    _parallel_bound = False
    _head_sum = None
    _indexer_gradient_divisor = 1

    def bind_parallel(self, binding: Any) -> None:
        """Borrow the existing TP group without installing another TP executor."""
        if self._parallel_bound:
            raise ValueError("CSA2 parallel resources are already bound")
        if getattr(binding.mesh_binding.mesh_context, "tp_size", 1) > 1:
            mesh = binding.mesh_binding.axis_mesh("tp")
            self._head_sum = partial(sum_head_scores, group=mesh.get_group())
            context = binding.mesh_binding.mesh_context
            self._indexer_gradient_divisor = context.tp_size if getattr(context, "loss_parallel", True) else 1
        self._parallel_bound = True

    def head_reducer(self) -> Callable | None:
        """Provide head SUM before TopK and KL normalization."""
        return self._head_sum

    def indexer_head_reducer(self) -> Callable | None:
        """Native LI receives complete Indexer heads; reference heads retain SUM."""
        return None if self.use_fused_ops else self._head_sum

    def indexer_gradient_scale(self) -> float:
        """Match source-layout SUM, which averages TP replicas when loss_parallel is off."""
        return 1.0 / self._indexer_gradient_divisor if self.use_fused_ops else 1.0

    def query_partition(self, sequence_length: int, position_ids: torch.Tensor) -> tuple[int, int]:
        """Require binding for a selected parallel member before any model computation."""
        if not self._parallel_bound:
            raise RuntimeError("parallel CSA2 must be bound through the family mesh before forward")
        return super().query_partition(sequence_length, position_ids)


class CPCompressedSparseAttention2(_TPCompressedSparseAttention2):
    """Own CP preparation/exchange stages while inheriting the complete local forward."""

    cp_context = None

    def __init__(self, module: torch.nn.Module | None = None, *, config: Any = None, layer_idx: int = 0,
                 replace_indexer: bool = True, use_fused_ops: bool = False,
                 indexer_kl_backward: bool = False, overlap_main_kv_backward: bool = False,
                 overlap_index_k_backward: bool = False,
                 indexer_load_balance: str = "none", main_kv_comm: str = "all_gather",
                 indexer_balance_block_size: int | None = None, indexer_zigzag_min_length: int | None = None,
                 low_precision: Any = None) -> None:
        """Adopt mathematical children and choose CP stages without creating parameters."""
        indexer_balance_block_size = resolve_indexer_balance_block_size(
            indexer_load_balance, indexer_balance_block_size,
        )
        validate_indexer_hybrid_threshold(indexer_load_balance, indexer_zigzag_min_length)
        if main_kv_comm not in ("all_gather", "all_to_all_v"):
            raise ValueError("main_kv_comm must be 'all_gather' or 'all_to_all_v'")
        super().__init__(module, config=config, layer_idx=layer_idx,
                         replace_indexer=replace_indexer, use_fused_ops=use_fused_ops,
                         low_precision=low_precision, indexer_kl_backward=indexer_kl_backward)
        if not isinstance(overlap_main_kv_backward, bool):
            raise ValueError("overlap_main_kv_backward must be a bool")
        if overlap_main_kv_backward and (not indexer_kl_backward or main_kv_comm != "all_to_all_v"):
            raise ValueError("Main KV backward overlap requires deferred KL and main_kv_comm=all_to_all_v")
        self.overlap_main_kv_backward = overlap_main_kv_backward
        if not isinstance(overlap_index_k_backward, bool):
            raise ValueError("overlap_index_k_backward must be a bool")
        if overlap_index_k_backward and not indexer_kl_backward:
            raise ValueError("Index K backward overlap requires indexer_kl_backward=True")
        self.indexer_load_balance = indexer_load_balance
        self.main_kv_comm = main_kv_comm
        self.indexer_balance_block_size = indexer_balance_block_size
        self.indexer_zigzag_min_length = indexer_zigzag_min_length
        if self.is_index_source:
            self.indexer = _CPIndexer(self.indexer, apply_rope=_apply_v41_rope)
            self.indexer.balance_mode = indexer_load_balance
            self.indexer.overlap_backward = overlap_index_k_backward
            self.indexer.balance_block_size = indexer_balance_block_size
            self.indexer.zigzag_min_length = indexer_zigzag_min_length
        if self.is_kv_source and isinstance(getattr(self, "compressor", None), CSA2Compressor):
            self.compressor = _CPCompressor.from_module(self.compressor)

    def bind_parallel(self, binding: Any) -> None:
        """Bind all stages to the framework-owned CP context and optional TP group."""
        if (binding.cp_context is None or binding.cp_context.size <= 1
                or not 0 <= binding.cp_context.rank < binding.cp_context.size):
            raise ValueError("CP CSA2 requires an existing CP context with size > 1 and 0 <= rank < size")
        super().bind_parallel(binding)
        self.cp_context = binding.cp_context
        if self.is_index_source:
            self.indexer.cp_context = self.cp_context
        if isinstance(getattr(self, "compressor", None), _CPCompressor):
            self.compressor.cp_context = self.cp_context

    def query_partition(self, sequence_length: int, position_ids: torch.Tensor) -> tuple[int, int]:
        """Derive packed row addresses independently of RoPE position IDs."""
        del position_ids  # Position values are already encoded in the supplied RoPE embeddings.
        if self.cp_context is None:
            raise RuntimeError("CP CSA2 must be bound through the family mesh before forward")
        offset = self.cp_context.rank * sequence_length
        return offset, sequence_length * self.cp_context.size

    def prepare_compression(self, document: CSA2DocumentInputs, embeddings: dict,
                            device: torch.device) -> tuple:
        """Plan owner blocks and explicitly complete block-start position metadata."""
        if not self.is_kv_source or self.compress_ratio <= 1:
            return None, None
        size, rank = self.cp_context.size, self.cp_context.rank
        local_length = document.global_length // size
        packed = document.packed
        boundaries = (0, document.global_length) if packed is None else packed.document_boundaries()
        if local_length % self.compress_ratio == 0 and all(value % self.compress_ratio == 0 for value in boundaries):
            return None, None
        if packed is None:
            packed = SharedCompressedPackedSequence(torch.tensor(boundaries), rank * local_length,
                                                     local_length, document.global_length)
        packed = packed.prepare(device, (self.compress_ratio,))
        plan = document_compression_plan(boundaries, self.compress_ratio, local_length, size, rank)
        source_positions = embeddings["compress"]
        positions = packed.cached_compressed_positions(plan.ratio, source_positions)
        if positions is None:
            exchanged = _exchange_boundary(torch.cat(source_positions, dim=-1), plan.route, self.cp_context)
            rows = plan.indices(device)[1]
            positions = exchanged.index_select(1, rows).chunk(2, dim=-1)
            packed.cache_compressed_positions(plan.ratio, source_positions, positions)
        return plan, positions

    def launch_bank(self, tensor: torch.Tensor, sequence_dim: int) -> Any:
        """Launch a differentiable rank-ordered gather through CPContext."""
        return self.cp_context.launch_gather_sequence(tensor, dim=sequence_dim).collective

    def exchange_raw(self, tensor: torch.Tensor, sequence_dim: int, route: Any) -> Any:
        """Launch the same-document raw SWA halo."""
        if isinstance(tensor, CSA2CacheTensor):
            return launch_packed_sequence_dispatch(tensor, sequence_dim, route,
                                                   self.cp_context.mesh.get_group())
        return async_sequence_dispatch(tensor, sequence_dim, route, self.cp_context.mesh.get_group())

    def exchange_main(self, tensor: torch.Tensor, sequence_dim: int, route: Any) -> Any:
        """Launch the main compressed document prefix."""
        if isinstance(tensor, CSA2CacheTensor):
            return launch_packed_sequence_dispatch(tensor, sequence_dim, route,
                                                   self.cp_context.mesh.get_group())
        return async_sequence_dispatch(tensor, sequence_dim, route, self.cp_context.mesh.get_group())

    def _launch_compressed_bank(self, compressed: torch.Tensor, route: Any, plan: Any) -> Any:
        """Respect the compressed bank's actual owner counts and physical layout."""
        if isinstance(compressed, CSA2CacheTensor):
            group = self.cp_context.mesh.get_group()
            if route is not None:
                return self.exchange_main(compressed, 1, route)
            counts = None if plan is None else plan.counts
            return launch_packed_bank_gather(compressed, counts, group, self.cp_context.size)
        if route is not None:
            return self.exchange_main(compressed, 1, route)
        if plan is not None:
            return launch_compressed_bank(compressed, plan.counts, self.launch_bank)
        return self.launch_bank(compressed, 1)

    def _prepare_backward_schedule(self, compressed: torch.Tensor | None, route: Any,
                                   qr: torch.Tensor) -> tuple:
        """Create a source-owned schedule only for a live auxiliary training graph."""
        if (self.overlap_main_kv_backward and compressed is not None and route is not None and route.needs_exchange
                and self.is_index_source and self.training and torch.is_grad_enabled() and self.indexer.loss_coeff):
            if isinstance(compressed, CSA2CacheTensor):
                raise NotImplementedError("Deferred main KV backward currently requires a floating bank")
            schedule = _MainGradientSchedule(route, self.cp_context.mesh.get_group())
            return schedule.attach(compressed, qr), schedule
        return qr, None

    def _run_scheduled_indexer(self, schedule: Any, *args: Any, **kwargs: Any) -> CSA2IndexerOutput:
        """Drain a submitted main receipt if Indexer checkpoint replay stops early."""
        try:
            indexed = self._run_indexer(*args, **kwargs)
        except BaseException:
            if schedule is not None:
                schedule.drain_forward()
            raise
        if schedule is not None:
            schedule.attach_student(indexed)
        return indexed

    def prepare_attention(self, work: _MainAttentionWork) -> None:
        """Submit delayed main KV behind Index K, then compute the main query."""
        if work.launch_main_bank is not None:
            work.compressed_handle = work.launch_main_bank()
            if work.backward_schedule is not None:
                work.backward_schedule.forward_handle = work.compressed_handle
            work.launch_main_bank = None
        work.query = self._expand_query(work.query_residual, work.cos, work.sin)

    def prepare_attention_inputs(self, hidden_states: torch.Tensor, embeddings: dict,
                                 shared_state: SharedCompressedAttentionState,
                                 document: CSA2DocumentInputs) -> _PendingAttention:
        """Retain the original Full/Reindex launch order and owner/worker projection windows."""
        plan, key_positions = self.prepare_compression(document, embeddings, hidden_states.device)
        length = hidden_states.shape[1]
        context = self.cp_context
        boundaries = ((0, document.global_length) if document.packed is None
                      else document.packed.document_boundaries())
        raw_route = sliding_window_route(boundaries, length, context.size, context.rank, self.sliding_window)
        main_route = (document_prefix_route(boundaries, length, context.size, context.rank, self.compress_ratio)
                      if self.compress_ratio and self.main_kv_comm == "all_to_all_v" else None)
        lengths = tuple(end - start for start, end in zip(boundaries, boundaries[1:]))
        cos, sin = embeddings["compress" if self.compress_ratio else "main"]
        raw = self._project_raw_kv(hidden_states, cos, sin)
        raw_handle = self.exchange_raw(raw, 2, raw_route)
        if self.is_index_source:
            qr = self.q_a_norm(self.q_a_proj(hidden_states))
            query = None
        else:
            qr, query = self._project_query(hidden_states, cos, sin)
        latent, compressed = self.compress_key_value(hidden_states, embeddings, plan, key_positions)
        if compressed is not None:
            compressed = self._apply_main_kv_qat(compressed)
        launch_main = (None if compressed is None
                       else partial(self._launch_compressed_bank, compressed, main_route, plan))
        qr, schedule = self._prepare_backward_schedule(compressed, main_route, qr)
        work = (_MainAttentionWork(qr, cos, sin, launch_main, backward_schedule=schedule)
                if self.is_index_source else None)
        compressed_handle = launch_main() if work is None and launch_main is not None else None
        indexed = self._run_scheduled_indexer(
            schedule, hidden_states, qr, latent, embeddings, shared_state, document, lengths,
            block_plan=plan, key_position_embeddings=key_positions,
            prepare_attention=partial(self.prepare_attention, work) if work is not None else None,
        )
        if work is not None:
            query, compressed_handle = work.query, work.compressed_handle
        return _PendingAttention(query, raw_handle, compressed_handle, indexed, raw_route.global_start,
                                  0 if main_route is None else main_route.global_start, schedule)

    def exchange_attention(self, prepared: _PendingAttention,
                           shared_state: SharedCompressedAttentionState) -> CSA2AttentionInputs:
        """Resolve banks only when the owner teacher and sparse attention can consume them."""
        raw = prepared.raw_handle.wait()
        if prepared.compressed_handle is not None:
            compressed = (prepared.compressed_handle.wait() if prepared.backward_schedule is None
                          else prepared.backward_schedule.wait_forward())
            self._publish_compressed_kv(shared_state, compressed, prepared.main_offset)
        return CSA2AttentionInputs(prepared.query, raw, prepared.indexer_output, prepared.raw_offset,
                                   prepared.backward_schedule)

    def finalize_attention_inputs(self, inputs: CSA2AttentionInputs, compressed: torch.Tensor | None,
                                  loss: torch.Tensor | None, shared: SharedCompressedAttentionState) -> tuple:
        """Publish the same post-launch bank edge to Full and every Reuse/Reindex consumer."""
        if inputs.backward_schedule is None:
            return inputs.query, compressed, loss
        query, loss, compressed = inputs.backward_schedule.expose(inputs.query, loss, compressed)
        if not is_recomputing():
            shared.compressed_kv_by_source[self.layer_idx] = compressed
        return query, compressed, loss
