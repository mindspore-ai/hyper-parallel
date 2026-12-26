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
"""GQA Ulysses/KV-AllGather and Ring execution over the shared CP family."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from typing import Any

import torch

from hyper_parallel.components.attention_layout import (
    PACKED_SEQUENCE_ARGUMENTS, resolve_packed_sequence_lengths,
)
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.distributed.context_parallel.ring_attention import ring_attention
from hyper_parallel.distributed.context_parallel.window_attention import (
    WINDOW_EXCHANGES, NeighborGroup, WindowExchange, WindowInputs, launch_window, plan_window_inputs,
)
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from .grouped_query_attention import GQAInputs, GroupedQueryAttentionModule, _prepare_attention_mask
from .grouped_query_attention_family import _gqa_cp_options, _gqa_member_config, validate_gqa_layout


# Ordinary CP document and mask helpers.
@lru_cache(maxsize=128)
def _query_documents(lengths: tuple[int, ...], batch: int, global_length: int,
                     query_length: int, query_rank: int, causal: bool) -> tuple:
    """Map each batch-local query interval to its documents and visible KV prefixes.

    Lengths describe the global, batch-major TND sequence. A document may cross
    rank or batch boundaries: each local query fragment gets the correct KV
    prefix (or whole document for noncausal attention), not other documents.
    The returned ranges address a flattened global KV tensor. No device reads
    or S-by-S document mask are needed.
    """
    ranges, query_counts, key_counts = [], [], []
    starts = (0, *lengths[:-1])
    for batch_index in range(batch):
        query_begin = batch_index * global_length + query_rank * query_length
        query_end = query_begin + query_length
        for start, end in zip(starts, lengths):
            begin, stop = max(start, query_begin), min(end, query_end)
            if begin < stop:
                key_end = stop if causal else end
                ranges.append((start, key_end))
                query_counts.append(stop - begin)
                key_counts.append(key_end - start)
    return tuple(ranges), tuple(accumulate(query_counts)), tuple(accumulate(key_counts))


def _select_document_keys(tensor: torch.Tensor, ranges: tuple) -> torch.Tensor:
    """Select batch-major KV document fragments while autograd sums reused prefixes."""
    flat = tensor.flatten(0, 1)
    # Preserve document boundaries in FA metadata without copying a complete
    # contiguous KV span. Keep partial multi-document spans compact: a view
    # would otherwise retain the entire gathered storage until FA backward.
    if (ranges[0][0] == 0 and ranges[-1][1] == flat.shape[0]
            and all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))):
        return flat.unsqueeze(0)
    pieces = [flat.narrow(0, begin, end - begin) for begin, end in ranges]
    return (pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)).unsqueeze(0)


def _global_gqa_mask(attention_mask, batch, global_length, mask_kind):
    """Normalize a broadcast padding mask before computing valid query rows."""
    if (mask_kind == "padding" and attention_mask is not None and attention_mask.dtype == torch.bool
            and attention_mask.shape == (batch, 1, 1, global_length)):
        attention_mask = attention_mask[:, 0, 0, :]
    return _prepare_attention_mask(attention_mask, global_length, global_length, mask_kind)


def _local_mask(mask: torch.Tensor, global_length: int, query_length: int,
                query_begin: int, key_end: int) -> torch.Tensor:
    """Slice normalized masks: two dimensions mean padding, higher dimensions mean Q/K."""
    if mask.shape[-1] != global_length:
        raise ValueError("GQA CP mask must cover the global key sequence")
    if mask.ndim >= 3 and mask.shape[-2] not in (1, query_length):
        if mask.shape[-2] != global_length:
            raise ValueError("GQA CP query mask must cover the local or global query interval")
        mask = mask[..., query_begin:query_begin + query_length, :]
    return mask[..., :key_end]


def _valid_query_rows(mask: torch.Tensor | None, batch: int, global_length: int,
                      query_length: int, query_rank: int) -> torch.Tensor | None:
    """Restore query padding after CP makes the Q and KV lengths unequal.

    The common FA can infer padded queries from a self-attention mask only
    when Q/K cover the same tokens. Here the CP rank owns a query interval
    inside global KV; slice its rows explicitly after FA.
    """
    if mask is None or mask.ndim != 2:
        return None
    if mask.shape != (batch, global_length):
        raise ValueError("GQA CP padding mask must have shape [batch, global_sequence]")
    begin = query_rank * query_length
    return mask[:, begin:begin + query_length].to(torch.bool)


# Per-call state records for the concrete CP algorithms.
@dataclass(frozen=True)
class CPGQAPreparedInputs:
    """Ordinary CP prepared state; Ring CP never consumes this type.

    Pending transfers are consumed only by ordinary CP's exchange stage.

    Q/K/V use BSND order. A non-None pending field owns an unfinished transfer;
    the corresponding tensor has not yet changed to its destination layout.
    This state stays local to forward and is released before FA execution.
    """

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    query_pending: Any
    key_pending: Any
    value_pending: Any
    attention_mask: torch.Tensor | None
    lengths: tuple[int, ...] | None
    options: dict[str, Any]
    output_state: Any


@dataclass(frozen=True)
class _PreparedWindow:
    query: torch.Tensor
    exchange: WindowExchange
    output_state: Any


@dataclass(frozen=True)
class CPGQAOutputState:
    """Output-only invocation state; it must not retain the exchanged Q/K/V."""

    query_shape: tuple[int, int]
    valid_queries: torch.Tensor | None
    projection_state: Any


@dataclass(frozen=True)
class RingGQAPreparedInputs:
    """Ring-only projected operands and global packed-document metadata."""

    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    input_layout: str
    document_lengths: tuple[int, ...] | None
    causal: bool
    cp_mesh: Any
    load_balance: str
    prune_documents: bool
    output_state: CPGQAOutputState


def _prepare_cp_attention_metadata(module: torch.nn.Module, hidden_states: torch.Tensor,
                                   attention_mask: torch.Tensor | None, past_key_values: Any,
                                   actual_seq_len: Any, kwargs: dict[str, Any]) -> tuple:
    """Validate common CP metadata and remove packed-sequence aliases from options."""
    if past_key_values is not None:
        raise ValueError("GQA CP training does not support a KV cache")
    batch, local_length = hidden_states.shape[:2]
    global_length = local_length * module.cp_context.size
    options = dict(kwargs, actual_seq_len=actual_seq_len)
    q_lengths, k_lengths = resolve_packed_sequence_lengths(
        options, query_tokens=batch * global_length, key_tokens=batch * global_length)
    if q_lengths != k_lengths:
        raise ValueError("GQA CP self-attention requires matching global query/KV document lengths")
    if q_lengths is not None and attention_mask is not None:
        raise ValueError("GQA CP packed lengths cannot be combined with an explicit mask")
    options = {name: value for name, value in kwargs.items() if name not in PACKED_SEQUENCE_ARGUMENTS}
    return q_lengths, options


# Ring-only document planning helpers.
def _lengths_from_cumulative(values: Any) -> tuple[int, ...]:
    """Convert model-facing cumulative endpoints to Ring planner document lengths."""
    previous = 0
    lengths = []
    for endpoint in values:
        length = int(endpoint) - previous
        if length < 1:
            raise ValueError("Ring GQA packed document endpoints must be strictly increasing")
        lengths.append(length)
        previous = int(endpoint)
    return tuple(lengths)


def _ring_document_lengths(cumulative_lengths: Any, options: dict[str, Any]) -> tuple[int, ...] | None:
    """Resolve packed lengths supplied as cumulative endpoints or explicit document sizes."""
    lengths = None if cumulative_lengths is None else _lengths_from_cumulative(cumulative_lengths)
    explicit_lengths = options.get("document_lengths")
    if explicit_lengths is None:
        return lengths
    explicit_lengths = tuple(explicit_lengths)
    if not explicit_lengths or any(not isinstance(length, int) or isinstance(length, bool) or length < 1
                                   for length in explicit_lengths):
        raise ValueError("Ring GQA document_lengths must contain positive integers")
    if lengths is not None and lengths != explicit_lengths:
        raise ValueError("document_lengths conflicts with packed sequence metadata")
    return explicit_lengths


def _validate_ring_inputs(module, attention_mask):
    """Validate the mask and fixed scaling expected by Ring GQA."""
    if attention_mask is not None:
        raise ValueError("Ring GQA does not support an explicit attention mask")
    if module.training and module.attention_dropout != 0:
        raise ValueError("Ring GQA requires attention dropout=0")
    if module.sliding_window is not None:
        raise ValueError("Ring GQA does not support sliding_window")
    if (not isinstance(module.scaling, (int, float)) or isinstance(module.scaling, bool)
            or not math.isclose(module.scaling, module.qk_head_dim ** -0.5, rel_tol=1e-12)):
        raise ValueError("Ring GQA requires the default inverse-square-root attention scaling")


def _validate_ring_options(module: torch.nn.Module, attention_mask: torch.Tensor | None,
                           options: dict[str, Any]) -> bool:
    """Validate Ring's supported GQA options and return the causal setting."""
    _validate_ring_inputs(module, attention_mask)
    for name in ("sliding_window", "window_size", "softcap", "alibi_slopes", "attention_bias"):
        if options.get(name) is not None:
            raise ValueError(f"Ring GQA does not support {name}")
    if options.get("use_cache", False):
        raise ValueError("Ring GQA does not support a KV cache")
    if options.get("output_attentions", False):
        raise ValueError("Ring GQA does not return attention weights")
    # HF forwards model/loss metadata through decoder kwargs. Attention does not
    # consume it; leave shift_labels intact for the outer model's causal LM loss.
    ignored = {"position_ids", "output_router_logits", "shift_labels"}
    supported = {"is_causal", "use_cache", "output_attentions", "document_lengths"}
    unknown = sorted(name for name, value in options.items()
                     if name not in supported and name not in ignored and value is not None)
    if unknown:
        raise ValueError(f"Ring GQA does not support attention options {unknown}")
    causal = options.get("is_causal", module.is_causal)
    if not isinstance(causal, bool):
        raise ValueError("Ring GQA is_causal must be bool")
    return causal


def _ring_layout(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                 batch: int, local_length: int, ring_size: int,
                 lengths: tuple[int, ...] | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Validate packed metadata and return Ring operands in BSND or TND layout."""
    if lengths is None:
        return query, key, value, "BSND"
    if batch != 1:
        raise ValueError("Ring GQA packed attention requires batch size one")
    if sum(lengths) != local_length * ring_size:
        raise ValueError("Ring GQA document lengths must sum to the global token count")
    query, key, value = (tensor.squeeze(0).contiguous() for tensor in (query, key, value))
    return query, key, value, "TND"


class _CPGroupedQueryAttentionBase(GroupedQueryAttentionModule):
    """Shared CP runtime for ordinary and Ring GQA members.

    This base owns CP configuration, mesh binding, position slicing and output
    restoration. Concrete subclasses own their prepared state, communication
    schedule and attention evaluation.
    """

    def __init__(self, *, module: torch.nn.Module | None = None, config: Any = None,
                 module_fqn: str = "", context: Any = None, fuse_qkv: bool = True) -> None:
        """Read CP scheduling options from the attention config, outside local GQA math."""
        del module_fqn, context
        super().__init__(config=config, module=module, fuse_qkv=fuse_qkv)
        options = _gqa_cp_options(self.config)
        self.ulysses_cp_size = options["ulysses_cp_size"]
        self.ulysses_cp_strategy = options["ulysses_cp_strategy"]
        self.kv_cp_size = options["kv_cp_size"]
        self.kv_cp_strategy = options["kv_cp_strategy"]
        self.ring_cp_size = options["ring_cp_size"]
        self.ring_cp_strategy = options["ring_cp_strategy"]
        self.cp_comm_overlap = options["cp_comm_overlap"]
        self.swa_align_kv = getattr(self.config, "swa_align_kv", False)
        if not isinstance(self.swa_align_kv, bool):
            raise TypeError("swa_align_kv must be boolean")
        self.kv_head_repeats = 1
        self.neighbors = None

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Request borrowed CP resources in addition to the shared TP boundary."""
        return ParallelModuleSpec("attention.gqa.cp", "cp",
                                  {"prepare_attention_inputs": ("hidden_states", "positions"),
                                   "exchange_attention": ("prepared",),
                                   "restore_attention": ("output", "output_state")},
                                  validate=validate_gqa_layout)

    def bind_parallel(self, binding: Any) -> None:
        """Bind CP axes and derive the minimum uniform KV replication after TP.

        Args:
            binding: Final module layout and the existing job's TP/CP resources.
        """
        if binding.cp_context is None:
            raise ValueError("GQA CP requires a bound CPContext")
        self.cp_context = binding.cp_context
        configured_cp_size = self.ulysses_cp_size * self.kv_cp_size * self.ring_cp_size
        if configured_cp_size != self.cp_context.size:
            raise ValueError(
                "GQA CP factors must multiply to accelerator.cp_size: "
                f"{self.ulysses_cp_size} × {self.kv_cp_size} × {self.ring_cp_size} "
                f"!= {self.cp_context.size}"
            )
        if self.kv_cp_strategy in WINDOW_EXCHANGES:
            self.neighbors = NeighborGroup(self.cp_context.mesh,
                                           native_a2av=getattr(self.config, "swa_a2av_native", False))
            self.kv_context = self.cp_context
            return
        # The row-major rank order is [ring, kv, ulysses]. Ring and KV are
        # mutually exclusive domains; when present, Ulysses ranks own adjacent
        # source chunks within their Ring or KV group.
        factors = (self.ring_cp_size, self.kv_cp_size, self.ulysses_cp_size)
        names = ("ring", "kv", "ulysses")
        mesh = self.cp_context.mesh
        if mesh.size() > 1:
            mesh = mesh._unflatten("cp", factors, names)  # pylint: disable=protected-access
        self.ring_context, self.kv_context, self.ulysses_context = (
            CPContext(mesh[name]) for name in names
        )
        if self.num_heads % self.ulysses_cp_size:
            raise ValueError("GQA ulysses_cp_size must divide TP-local Q heads")
        self.kv_head_repeats = self.ulysses_cp_size // math.gcd(self.ulysses_cp_size, self.num_key_value_heads)

    def _repeat_kv_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        """Preserve contiguous query groups while expanding only to lcm(KV heads, U)."""
        # Expand activations before Ulysses, including its KV AllGather and Ring hybrids.
        # Autograd sums replica gradients into the original KV head and parameters.
        if self.kv_head_repeats > 1:
            return tensor.repeat_interleave(self.kv_head_repeats, dim=2)
        return tensor

    def prepare_positions(self, query_shape: tuple[int, int], positions: Any) -> Any:
        """Map global position tables into this rank's original local token interval."""
        if not hasattr(self, "cp_context"):
            raise RuntimeError("Bind GQA CP execution before forward")
        if positions is None:
            return None
        local_length = query_shape[1]
        global_length = local_length * self.cp_context.size
        parts = []
        for part in positions:
            if part.shape[-2] == global_length:
                part = part.narrow(-2, self.cp_context.rank * local_length, local_length)
            elif part.shape[-2] != local_length:
                raise ValueError("GQA CP positions must cover the local or global token sequence")
            parts.append(part)
        return tuple(parts)

    def restore_attention(self, output: torch.Tensor,
                          output_state: CPGQAOutputState) -> tuple[torch.Tensor, Any]:
        """Restore token and head ownership before the output projection."""
        output = output.reshape(*output_state.query_shape, output.shape[-2], output.shape[-1])
        if output_state.valid_queries is not None:
            output = output.masked_fill(~output_state.valid_queries[:, :, None, None], 0)
        if self.ulysses_cp_size > 1:
            output = self.ulysses_context.head_to_sequence(output)
        return output, output_state.projection_state


class CPGroupedQueryAttentionModule(_CPGroupedQueryAttentionBase):
    """GQA CP member for Ulysses, KV AllGather and contiguous neighbor SWA."""

    def bind_parallel(self, binding: Any) -> None:
        """Bind ordinary CP and identify the KV rank that owns local queries."""
        super().bind_parallel(binding)
        self.query_context = self.kv_context

    def _window_plan(self, hidden_states, mask, lengths, options):
        """Validate model options and resolve all neighbors before the first transfer."""
        window = options.pop("sliding_window", self.sliding_window)
        if options.pop("is_causal", self.is_causal) is not True or (self.training and self.attention_dropout):
            raise ValueError("Neighbor SWA requires causal attention and zero dropout")
        plan = plan_window_inputs(self.cp_context, hidden_states.shape[:2], lengths, window, mask, options)
        if self.swa_align_kv and hidden_states.device.type == "npu":
            plan = plan.align_full_window()
        if options.pop("output_attentions", False) or options.pop("use_cache", False):
            raise ValueError("Neighbor SWA does not support attention weights or a KV cache")
        ignored = {"position_ids", "cache_position", "output_router_logits", "shift_labels"}
        unknown = sorted(name for name, value in options.items() if value is not None and name not in ignored)
        if unknown:
            raise ValueError(f"Unsupported neighbor SWA options: {unknown}")
        return plan

    def _prepare_window(self, hidden_states, positions, mask, lengths, options):
        plan = self._window_plan(hidden_states, mask, lengths, options)
        original = tuple(hidden_states.shape[:2])
        # Compact before the projection to avoid computing padded rows. Keep a
        # physical input on empty ranks for kernels that reject zero-length QKV.
        compact = not plan.full and bool(plan.query_ends)
        if compact:
            hidden_states = plan.compact(hidden_states)
            if positions is not None:
                positions = tuple(plan.compact(table.expand(*original, -1)) for table in positions)
        if self.fuse_qkv:
            query, key, value, projection = self.split_projection(hidden_states)
            key = self.normalize_position(key, self.k_norm, positions)
        else:
            key = self.project_key(hidden_states, positions)
            value = self.project_value(hidden_states)
            projection = None
        banks = (key, value)
        pending = None
        if self.cp_comm_overlap:
            pending = launch_window(plan, banks, self.neighbors, self.kv_cp_strategy, compact=compact)
        query = (self.normalize_position(query, self.q_norm, positions) if self.fuse_qkv
                 else self.project_query(hidden_states, positions))
        if pending is None:
            pending = launch_window(plan, banks, self.neighbors, self.kv_cp_strategy, compact=compact)
        if compact and projection is not None:
            projection = plan.restore(projection.unsqueeze(2)).squeeze(2)
        output = CPGQAOutputState(original, None, projection)
        return _PreparedWindow(query if compact else plan.compact(query), pending, output)

    def run_attention(self, inputs: GQAInputs | WindowInputs) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run compact causal FA and restore padded rows before the normal gate/output stages.

        Args:
            inputs: Local attention operands or compact SWA operands and their restoration plan.
        """
        if isinstance(inputs, WindowInputs):
            return inputs.run(super().run_attention)
        return super().run_attention(inputs)

    def _transfer_input(self, tensor: torch.Tensor, *, is_query: bool) -> tuple[torch.Tensor, Any]:
        """Keep Q local for KV AllGather; exchange operands for Ulysses."""
        if self.ulysses_cp_size > 1:
            if not is_query:
                tensor = self._repeat_kv_heads(tensor)
            if self.cp_comm_overlap:
                return tensor, self.ulysses_context.launch_sequence_to_head(tensor)
            return self.ulysses_context.sequence_to_head(tensor), None
        if self.cp_comm_overlap and self.kv_cp_size > 1 and not is_query:
            return tensor, self.query_context.launch_gather_sequence(tensor).collective
        return tensor, None

    def _finish_input_transfers(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                                query_pending: Any, key_pending: Any, value_pending: Any) -> tuple:
        """Complete ordinary CP's Ulysses and KV AllGather transfers."""
        if self.cp_comm_overlap:
            if self.ulysses_cp_size > 1:
                if self.kv_cp_size > 1:
                    key_gather = self.query_context.launch_gather_sequence(key_pending.wait())
                    value_gather = self.query_context.launch_gather_sequence(value_pending.wait())
                    return query_pending.wait(), key_gather.wait()[0], value_gather.wait()[0]
                return query_pending.wait(), key_pending.wait(), value_pending.wait()
            if self.kv_cp_size > 1:
                return query, key_pending.wait(), value_pending.wait()
        elif self.kv_cp_size > 1:
            key = self.query_context.gather_sequence(key)[0]
            value = self.query_context.gather_sequence(value)[0]
        return query, key, value

    def _attention_operands(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                            attention_mask: torch.Tensor | None, lengths: Any, options: dict,
                            output_state: Any) -> GQAInputs:
        """Convert global packed metadata into the actual FA query/KV document fragments."""
        batch, query_length = query.shape[:2]
        global_length = key.shape[1]
        query_rank = self.query_context.rank if self.kv_cp_size > 1 else 0
        causal = options.pop("is_causal", self.is_causal)
        window = options.pop("sliding_window", self.sliding_window)
        packed_options = {}
        mask_kind = options.pop("attention_mask_kind", "auto")
        attention_mask = _global_gqa_mask(attention_mask, batch, global_length, mask_kind)
        valid_queries = _valid_query_rows(attention_mask, batch, global_length, query_length, query_rank)
        if lengths is not None and self.kv_cp_size == 1:
            # Pure Ulysses already owns the complete sequence. Do not repack KV
            # by document: FA can consume the original batch-major TND directly.
            packed_options = {"actual_seq_len": lengths}
        elif lengths is not None or (self.kv_cp_size > 1 and attention_mask is None):
            if attention_mask is not None:
                raise ValueError("GQA CP packed attention requires document lengths without an explicit mask")
            documents = tuple(lengths or range(global_length, (batch + 1) * global_length, global_length))
            ranges, q_lengths, kv_lengths = _query_documents(
                documents, batch, global_length, query_length, query_rank, causal)
            query = query.flatten(0, 1).unsqueeze(0)
            key, value = (_select_document_keys(tensor, ranges) for tensor in (key, value))
            packed_options = {"actual_seq_qlen": q_lengths, "actual_seq_kvlen": kv_lengths}
        elif attention_mask is not None:
            query_begin = query_rank * query_length
            # Prefix truncation lets the common FA use its ordinary right-aligned causal contract.
            key_end = query_begin + query_length if causal else global_length
            key, value = key[:, :key_end], value[:, :key_end]
            attention_mask = _local_mask(attention_mask, global_length, query_length, query_begin, key_end)
            if query_length != key_end:
                # The explicit mask already includes the global query offset.
                # Kernel-local next_tokens=0 can incorrectly clip unequal-Q/K backward.
                options.setdefault("next_tokens", 2147483647)
        options.update(is_causal=causal, sliding_window=window, **packed_options)
        output_state = CPGQAOutputState((batch, query_length), valid_queries, output_state)
        return GQAInputs(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
            attention_mask, options, output_state)

    def prepare_attention_inputs(self, hidden_states: torch.Tensor, positions: Any,
                                 attention_mask: torch.Tensor | None = None, past_key_values: Any = None,
                                 actual_seq_len: Any = None, **kwargs: Any) -> CPGQAPreparedInputs | _PreparedWindow:
        """Project inputs and submit ready transfers without completing the exchange.

        The same algorithm methods serve local and CP members. Early submission
        here keeps projection/communication overlap; waits and FA layout mapping
        belong to exchange_attention.

        Args:
            hidden_states: Original local input tokens in BSH layout.
            positions: Local cosine/sine tables, or None.
            attention_mask: Optional global padding or visibility mask.
            past_key_values: Must be None for CP training.
            actual_seq_len: Global cumulative document endpoints.
            **kwargs: Attention options and supported packed-length aliases.

        Returns:
            Invocation-local BSND projections, transfer handles and global metadata.
            Overlap handles are not waited here; exchange_attention consumes them.
        """
        q_lengths, options = _prepare_cp_attention_metadata(
            self, hidden_states, attention_mask, past_key_values, actual_seq_len, kwargs,
        )
        if self.kv_cp_strategy in WINDOW_EXCHANGES:
            return self._prepare_window(hidden_states, positions, attention_mask, q_lengths, options)
        if self.fuse_qkv:
            query, key, value, output_state = self.split_projection(hidden_states)
            query = self.normalize_position(query, self.q_norm, positions)
            query, query_pending = self._transfer_input(query, is_query=True)
            key = self.normalize_position(key, self.k_norm, positions)
            key, key_pending = self._transfer_input(key, is_query=False)
            value, value_pending = self._transfer_input(value, is_query=False)
        else:
            query = self.project_query(hidden_states, positions)
            query, query_pending = self._transfer_input(query, is_query=True)
            key = self.project_key(hidden_states, positions)
            key, key_pending = self._transfer_input(key, is_query=False)
            value = self.project_value(hidden_states)
            value, value_pending = self._transfer_input(value, is_query=False)
            output_state = None
        return CPGQAPreparedInputs(
            query, key, value, query_pending, key_pending, value_pending,
            attention_mask, q_lengths, options, output_state)

    def exchange_attention(self, prepared: CPGQAPreparedInputs | _PreparedWindow) -> GQAInputs | WindowInputs:
        """Complete this invocation's transfers and produce ready FA operands.

        Args:
            prepared: BSND projections, optional pending transfers, global mask
                and document metadata returned by prepare_attention_inputs.

        Returns:
            Ready BNSD inputs with local document coordinates and output state.
        """
        if isinstance(prepared, _PreparedWindow):
            key, value = prepared.exchange.wait()
            return WindowInputs(prepared.query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
                                prepared.exchange.plan, prepared.output_state)
        query, key, value = self._finish_input_transfers(
            prepared.query, prepared.key, prepared.value,
            prepared.query_pending, prepared.key_pending, prepared.value_pending)
        return self._attention_operands(
            query, key, value, prepared.attention_mask, prepared.lengths,
            prepared.options, prepared.output_state)


class RingCPGroupedQueryAttentionModule(_CPGroupedQueryAttentionBase):
    """GQA CP member that replaces KV AllGather execution with Ring Attention."""

    def __init__(self, *, module: torch.nn.Module | None = None, config: Any = None,
                 module_fqn: str = "", context: Any = None, fuse_qkv: bool = True) -> None:
        """Read Ring-only execution controls after initializing shared CP state."""
        super().__init__(module=module, config=config, module_fqn=module_fqn,
                         context=context, fuse_qkv=fuse_qkv)
        options = _gqa_cp_options(self.config)
        self.ring_cp_load_balance = options["ring_cp_load_balance"]
        self.prune_documents = options["prune_documents"]

    def prepare_attention_inputs(self, hidden_states: torch.Tensor, positions: Any,
                                 attention_mask: torch.Tensor | None = None,
                                 past_key_values: Any = None, actual_seq_len: Any = None,
                                 **kwargs: Any) -> RingGQAPreparedInputs:
        """Project local Q/K/V and prepare the Ring-specific packed layout."""
        q_lengths, options = _prepare_cp_attention_metadata(
            self, hidden_states, attention_mask, past_key_values, actual_seq_len, kwargs,
        )
        return self._prepare_ring_inputs(
            hidden_states, positions, attention_mask, q_lengths, options,
        )

    def _prepare_ring_inputs(self, hidden_states: torch.Tensor, positions: Any,
                             attention_mask: torch.Tensor | None, cumulative_lengths: Any,
                             options: dict[str, Any]) -> RingGQAPreparedInputs:
        """Project rank-local inputs while leaving sequence communication to Ring."""
        causal = _validate_ring_options(self, attention_mask, options)
        lengths = _ring_document_lengths(cumulative_lengths, options)
        query, key, value, projection_state = self.project_qkv(hidden_states, positions)
        if self.ulysses_cp_size > 1:
            key, value = (self._repeat_kv_heads(tensor) for tensor in (key, value))
            if self.cp_comm_overlap:
                pending = tuple(self.ulysses_context.launch_sequence_to_head(tensor)
                                for tensor in (query, key, value))
                query, key, value = (transfer.wait() for transfer in pending)
            else:
                query, key, value = (self.ulysses_context.sequence_to_head(tensor)
                                     for tensor in (query, key, value))
        batch, local_length = query.shape[:2]
        ring_context = self.ring_context
        query, key, value, input_layout = _ring_layout(
            query, key, value, batch, local_length, ring_context.size, lengths,
        )
        output_state = CPGQAOutputState((batch, local_length), None, projection_state)
        return RingGQAPreparedInputs(
            query, key, value, input_layout, lengths, causal, ring_context.mesh,
            self.ring_cp_load_balance, self.prune_documents, output_state,
        )

    def exchange_attention(self, prepared: RingGQAPreparedInputs) -> RingGQAPreparedInputs:
        """Return Ring operands without applying ordinary CP transfers."""
        return prepared

    def run_attention(self, inputs: RingGQAPreparedInputs) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run Ring Attention for the Ring-specific prepared operands."""
        output = ring_attention(
            inputs.query, inputs.key, inputs.value, inputs.cp_mesh,
            causal=inputs.causal, input_layout=inputs.input_layout, overlap=self.cp_comm_overlap,
            load_balance=inputs.load_balance, prune_documents=inputs.prune_documents,
            document_lengths=inputs.document_lengths,
        )
        if inputs.input_layout == "TND":
            output = output.unsqueeze(0)
        return output, None


def build_cp_grouped_query_attention(*, module: torch.nn.Module | None = None,
                                     config: Any = None, module_fqn: str = "",
                                     context: Any = None, fuse_qkv: bool = True,
                                     ulysses_cp_size: int | None = None, ulysses_cp_strategy: str | None = None,
                                     kv_cp_size: int | None = None, kv_cp_strategy: str | None = None,
                                     ring_cp_size: int | None = None, ring_cp_strategy: str | None = None,
                                     ring_cp_load_balance: bool | str | None = None,
                                     cp_comm_overlap: bool | None = None,
                                     prune_documents: bool | None = None) -> torch.nn.Module:
    """Construct the ordinary or Ring GQA CP member from configured CP factors."""
    config = _gqa_member_config(
        config, module, ulysses_cp_size=ulysses_cp_size, ulysses_cp_strategy=ulysses_cp_strategy,
        kv_cp_size=kv_cp_size, kv_cp_strategy=kv_cp_strategy,
        ring_cp_size=ring_cp_size, ring_cp_strategy=ring_cp_strategy,
        ring_cp_load_balance=ring_cp_load_balance, cp_comm_overlap=cp_comm_overlap,
        prune_documents=prune_documents,
    )
    options = _gqa_cp_options(config)
    member = (RingCPGroupedQueryAttentionModule
              if options["ring_cp_size"] > 1 else CPGroupedQueryAttentionModule)
    return member(config=config, module=module, module_fqn=module_fqn,
                  context=context, fuse_qkv=fuse_qkv)
