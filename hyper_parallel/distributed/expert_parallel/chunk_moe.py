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
"""Pair-scheduled token chunks with asynchronous expert-parallel communication."""

from dataclasses import dataclass, replace
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from hyper_parallel.distributed.expert_parallel._tracing import expert_parallel_region
from hyper_parallel.distributed.expert_parallel.collectives import (
    _ep_all_to_all_async_start,
    _ep_all_to_all_async_wait,
    ep_all_to_all,
)
from hyper_parallel.distributed.expert_parallel.experts import (
    _EPDispatch,
    _aggregate_ep_outputs,
    _expert_token_counts,
    _prepare_ep_dispatch,
    _resolve_capacity_factor,
)
from hyper_parallel.distributed.expert_parallel.routing import apply_capacity_limit


def _validate_chunk_options(num_chunks: int, chunk_size: int) -> None:
    """Reject ambiguous or non-positive chunk configuration values."""
    for name, value in (("moe_num_chunks", num_chunks), ("moe_chunk_size", chunk_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    if num_chunks > 0 and chunk_size > 0:
        raise ValueError("moe_num_chunks and moe_chunk_size are mutually exclusive")


def _chunk_ranges(token_count: int, num_chunks: int, chunk_size: int) -> list[tuple[int, int]]:
    """Create local token ranges, including empty fixed-count chunks."""
    if num_chunks > 0:
        chunk_length = (token_count + num_chunks - 1) // num_chunks
        return [
            (min(index * chunk_length, token_count), min((index + 1) * chunk_length, token_count))
            for index in range(num_chunks)
        ]
    if chunk_size > 0:
        return [(start, min(start + chunk_size, token_count)) for start in range(0, token_count, chunk_size)]
    return [(0, token_count)]


def _align_chunk_ranges(
        ranges: list[tuple[int, int]], token_count: int, chunk_size: int,
        device: torch.device, ep_group: Any,
) -> list[tuple[int, int]]:
    """Give every EP rank the same number of collective calls for sized chunks."""
    if chunk_size <= 0:
        return ranges
    count = torch.tensor([len(ranges)], dtype=torch.int64, device=device)
    dist.all_reduce(count, op=dist.ReduceOp.MAX, group=ep_group)
    aligned_count = int(count.item())
    ranges.extend([(token_count, token_count)] * (aligned_count - len(ranges)))
    return ranges


def _exchange_batched_expert_counts(expert_counts: torch.Tensor, ep_group: Any) -> torch.Tensor:
    """Gather per-expert counts for every chunk and restore chunk-major order."""
    ep_size = ep_group.size()
    flat_counts = expert_counts.reshape(-1)
    gathered = torch.empty(ep_size * flat_counts.numel(), dtype=flat_counts.dtype, device=flat_counts.device)
    dist.all_gather_into_tensor(gathered, flat_counts, group=ep_group)
    return gathered.reshape(ep_size, *expert_counts.shape).permute(1, 0, 2)


@dataclass(frozen=True)
class _ChunkMetadata:
    """Communication splits and received expert IDs for one token range."""

    send_counts: list[int]
    receive_counts: list[int]
    received_expert_indices: torch.Tensor


def _local_expert_counts(
        flat_indices: torch.Tensor,
        flat_keep: Optional[torch.Tensor],
        ranges: list[tuple[int, int]],
        experts_per_token: int,
        global_expert_count: int,
) -> torch.Tensor:
    """Count each chunk's routes without constructing its hidden-state payload."""
    counts = []
    for start, end in ranges:
        chunk_indices = flat_indices[start:end].reshape(-1)
        if flat_keep is not None:
            chunk_keep = flat_keep[start * experts_per_token:end * experts_per_token]
            chunk_indices = chunk_indices[chunk_keep]
        counts.append(_expert_token_counts(chunk_indices, global_expert_count))
    return torch.stack(counts)


def _split_counts_host(
        local_counts: torch.Tensor,
        received_expert_counts: torch.Tensor,
        local_expert_count: int,
        expert_offset: int,
) -> list[int]:
    """Combine local/remote peer splits into one host transfer."""
    ep_size = received_expert_counts.shape[1]
    send_counts = local_counts.reshape(local_counts.shape[0], ep_size, local_expert_count).sum(dim=-1)
    local_received = received_expert_counts[..., expert_offset:expert_offset + local_expert_count]
    receive_counts = local_received.sum(dim=-1)
    return torch.cat((send_counts.reshape(-1), receive_counts.reshape(-1))).tolist()


def _reconstruct_expert_indices(
        received_expert_counts: torch.Tensor,
        chunk_index: int,
        receive_splits: list[int],
        expert_offset: int,
        local_expert_ids: torch.Tensor,
) -> torch.Tensor:
    """Rebuild peer-major, expert-major IDs for the local expert shard."""
    local_count = local_expert_ids.numel()
    peer_expert_ids = local_expert_ids.repeat(received_expert_counts.shape[1])
    local_counts = received_expert_counts[chunk_index, :, expert_offset:expert_offset + local_count]
    return torch.repeat_interleave(
        peer_expert_ids, local_counts.reshape(-1), output_size=sum(receive_splits),
    )


def _prepare_chunk_metadata(
        topk_indices: torch.Tensor,
        keep: Optional[torch.Tensor],
        ranges: list[tuple[int, int]],
        local_expert_count: int,
        ep_group: Any,
) -> list[_ChunkMetadata]:
    """Batch all count exchanges without materializing any routed hidden states."""
    ep_size = ep_group.size()
    expert_offset = dist.get_rank(group=ep_group) * local_expert_count
    flat_indices = topk_indices.reshape(-1, topk_indices.shape[-1])
    flat_keep = None if keep is None else keep.reshape(-1)
    local_counts = _local_expert_counts(
        flat_indices, flat_keep, ranges, topk_indices.shape[-1], local_expert_count * ep_size,
    )
    received_expert_counts = _exchange_batched_expert_counts(local_counts, ep_group)
    counts_host = _split_counts_host(local_counts, received_expert_counts, local_expert_count, expert_offset)
    receive_offset = len(ranges) * ep_size
    local_expert_ids = torch.arange(
        expert_offset, expert_offset + local_expert_count, dtype=flat_indices.dtype, device=flat_indices.device,
    )
    metadata = []
    for index in range(len(ranges)):
        receive_splits = counts_host[receive_offset + index * ep_size:receive_offset + (index + 1) * ep_size]
        received_indices = _reconstruct_expert_indices(
            received_expert_counts, index, receive_splits, expert_offset, local_expert_ids,
        )
        metadata.append(_ChunkMetadata(
            send_counts=counts_host[index * ep_size:(index + 1) * ep_size],
            receive_counts=receive_splits,
            received_expert_indices=received_indices,
        ))
    return metadata


@dataclass(frozen=True)
class _ChunkInputs:
    """Whole-batch routing state shared by all lazily materialized chunks."""

    hidden_states: torch.Tensor
    topk_indices: torch.Tensor
    topk_weights: torch.Tensor
    keep: Optional[torch.Tensor]
    ranges: list[tuple[int, int]]
    metadata: list[_ChunkMetadata]
    fused_permute: bool


def _materialize_chunk_dispatch(module: Any, inputs: _ChunkInputs, index: int, ep_group: Any) -> _EPDispatch:
    """Materialize one chunk's routed payload immediately before it runs."""
    start, end = inputs.ranges[index]
    flat_states = inputs.hidden_states.reshape(-1, inputs.hidden_states.shape[-1])
    experts_per_token = inputs.topk_indices.shape[-1]
    flat_indices = inputs.topk_indices.reshape(-1, experts_per_token)
    flat_weights = inputs.topk_weights.reshape(-1, experts_per_token)
    flat_keep = None if inputs.keep is None else inputs.keep.reshape(-1, experts_per_token)
    dispatch = _prepare_ep_dispatch(
        flat_states[start:end], flat_indices[start:end], flat_weights[start:end],
        local_expert_count=module.experts.local_expert_count, ep_size=ep_group.size(), ep_group=ep_group,
        keep=None if flat_keep is None else flat_keep[start:end],
        use_fused_moe_token_permute_and_unpermute=inputs.fused_permute, exchange_counts=False,
    )
    metadata = inputs.metadata[index]
    return replace(
        dispatch,
        send_counts=metadata.send_counts,
        receive_counts=metadata.receive_counts,
        received_expert_indices=metadata.received_expert_indices,
    )


@dataclass
class _PendingExchange:
    """One in-flight exchange and the state needed by its matching consumer."""

    inputs: torch.Tensor
    output: torch.Tensor
    send_counts: list[int]
    receive_counts: list[int]
    send_buffer: Optional[torch.Tensor] = None
    work: Any = None


def _launch_exchange(
        inputs: torch.Tensor, output_splits: list[int], input_splits: list[int], ep_group: Any,
) -> _PendingExchange:
    """Launch a ragged exchange on backends with asynchronous EP support."""
    if dist.get_backend(ep_group) in ("nccl", "hccl"):
        work, output, send_buffer = _ep_all_to_all_async_start(inputs, input_splits, output_splits, ep_group)
    else:
        work = None
        send_buffer = None
        output = ep_all_to_all(inputs, input_splits, output_splits, ep_group)
    return _PendingExchange(inputs, output, input_splits, output_splits, send_buffer, work)


def _wait_exchange(exchange: _PendingExchange, ep_group: Any) -> torch.Tensor:
    """Wait at the consumer and attach the inverse exchange to autograd."""
    if exchange.work is None:
        return exchange.output
    output = _ep_all_to_all_async_wait(
        exchange.work, exchange.inputs, exchange.output,
        exchange.send_counts, exchange.receive_counts, ep_group,
    )
    exchange.work = None
    exchange.send_buffer = None
    return output


def _launch_dispatch(dispatch: _EPDispatch, ep_group: Any) -> _PendingExchange:
    """Start the hidden-state dispatch; expert IDs are rebuilt from metadata."""
    return _launch_exchange(dispatch.states, dispatch.receive_counts, dispatch.send_counts, ep_group)


def _run_experts_and_launch_combine(
        module: Any,
        states_exchange: _PendingExchange,
        dispatch: _EPDispatch,
        expert_offset: int,
        ep_group: Any,
) -> _PendingExchange:
    """Consume a pending dispatch and start its inverse combine exchange."""
    received_states = _wait_exchange(states_exchange, ep_group)
    if dispatch.received_expert_indices is None:
        raise RuntimeError("Chunk dispatch preparation did not reconstruct expert indices")
    received_indices = dispatch.received_expert_indices - expert_offset
    local_outputs = module.experts(received_states, received_indices)
    return _launch_exchange(
        local_outputs.contiguous(), dispatch.send_counts, dispatch.receive_counts, ep_group,
    )


def _aggregate_chunk(
        combined_exchange: _PendingExchange,
        dispatch: _EPDispatch,
        token_count: int,
        hidden_size: int,
        ep_group: Any,
) -> torch.Tensor:
    """Restore token order and sum the weighted top-k routes for one chunk."""
    combined_outputs = _wait_exchange(combined_exchange, ep_group)
    return _aggregate_ep_outputs(
        combined_outputs,
        dispatch.expert_weights,
        dispatch.source_indices,
        dispatch.dispatch_order,
        (1, token_count, hidden_size),
        unpermute_indices=dispatch.unpermute_indices,
        routing_weights=dispatch.routing_weights,
    )


def _forward_pair(
    module: Any, inputs: _ChunkInputs, index: int, ep_group: Any, expert_offset: int,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Overlap adjacent dispatches and combines with expert computation."""
    has_next = index + 1 < len(inputs.metadata)
    current = _materialize_chunk_dispatch(module, inputs, index, ep_group)
    current_states = _launch_dispatch(current, ep_group)
    following = None
    next_states = None
    if has_next:
        following = _materialize_chunk_dispatch(module, inputs, index + 1, ep_group)
        next_states = _launch_dispatch(following, ep_group)

    current_combined = _run_experts_and_launch_combine(
        module, current_states, current, expert_offset, ep_group,
    )
    next_combined = None
    if has_next:
        next_combined = _run_experts_and_launch_combine(
            module, next_states, following, expert_offset, ep_group,
        )

    start, end = inputs.ranges[index]
    current_output = _aggregate_chunk(
        current_combined, current, end - start, inputs.hidden_states.shape[-1], ep_group,
    )
    next_output = None
    if has_next:
        start, end = inputs.ranges[index + 1]
        next_output = _aggregate_chunk(
            next_combined, following, end - start, inputs.hidden_states.shape[-1], ep_group,
        )
    return current_output, next_output


def _forward_pipeline(
    module: Any, inputs: _ChunkInputs, ep_group: Any, expert_offset: int,
) -> torch.Tensor:
    """Keep one chunk of communication lookahead across pair boundaries."""
    chunk_count = len(inputs.metadata)
    dispatches = [None] * chunk_count
    states = [None] * chunk_count
    combined = [None] * chunk_count

    def prefetch(index: int) -> None:
        """Materialize and launch one chunk immediately before its compute window.

        Args:
            index: Position of the chunk in the continuous schedule.
        """
        dispatches[index] = _materialize_chunk_dispatch(module, inputs, index, ep_group)
        states[index] = _launch_dispatch(dispatches[index], ep_group)

    prefetch(0)
    if chunk_count > 1:
        prefetch(1)
    outputs = []
    for index in range(chunk_count):
        combined[index] = _run_experts_and_launch_combine(
            module, states[index], dispatches[index], expert_offset, ep_group,
        )
        if index + 2 < chunk_count:
            prefetch(index + 2)
        if index > 0:
            previous = index - 1
            start, end = inputs.ranges[previous]
            outputs.append(_aggregate_chunk(
                combined[previous], dispatches[previous], end - start,
                inputs.hidden_states.shape[-1], ep_group,
            ))
            combined[previous] = None
            states[previous] = None
            dispatches[previous] = None
    start, end = inputs.ranges[-1]
    outputs.append(_aggregate_chunk(
        combined[-1], dispatches[-1], end - start, inputs.hidden_states.shape[-1], ep_group,
    ))
    return torch.cat(outputs, dim=1).view_as(inputs.hidden_states)


def _forward_chunks(
    module: Any, inputs: _ChunkInputs, ep_group: Any, expert_offset: int, recompute: bool,
) -> torch.Tensor:
    """Run a continuous pipeline, or independent pairs when recompute is enabled."""
    if not recompute:
        return _forward_pipeline(module, inputs, ep_group, expert_offset)
    outputs = []
    for index in range(0, len(inputs.metadata), 2):
        current, following = checkpoint(
            _forward_pair, module, inputs, index, ep_group, expert_offset, use_reentrant=False,
        )
        outputs.append(current)
        if following is not None:
            outputs.append(following)
    return torch.cat(outputs, dim=1).view_as(inputs.hidden_states)


def ep_chunked_routed_forward(
        module: Any,
        hidden_states: torch.Tensor,
        *,
        router_fn: Callable,
        ep_group: Any,
        num_chunks: int = 0,
        chunk_size: int = 0,
        use_fused_moe_token_permute_and_unpermute: bool = True,
        recompute: bool = False,
) -> torch.Tensor:
    """Route once, then execute token chunks with bounded EP workspaces.

    Two dispatches are issued before the first expert computation. Each expert
    step prefetches the chunk two positions ahead, while the previous combine
    waits until the current expert step has finished. This keeps dispatch and
    combine overlap continuous across pair boundaries. Backends without ragged
    asynchronous exchanges retain synchronous execution. Optional pair-level
    recompute uses independent pairs to avoid replaying prefetched collectives.
    Routing and capacity selection remain whole-batch operations, so chunking
    cannot change router statistics or the set of selected expert slots.

    Args:
        module: MoE block exposing bound local ``experts``.
        hidden_states: Local token states, shape ``[B, S, H]``.
        router_fn: Adapter returning whole-batch top-k indices and weights.
        ep_group: Expert-parallel process group.
        num_chunks: Fixed number of chunks. Zero disables fixed-count chunking.
        chunk_size: Maximum tokens per chunk. Mutually exclusive with ``num_chunks``.
        use_fused_moe_token_permute_and_unpermute: Enable fused NPU permutation
            when the existing generic EP path supports it.
        recompute: Recompute each pair during backward to reduce activation residency.

    Returns:
        Routed expert output with the same shape as ``hidden_states``.
    """
    _validate_chunk_options(num_chunks, chunk_size)
    if not isinstance(recompute, bool):
        raise ValueError(f"recompute must be a boolean, got {recompute!r}")
    topk_indices, topk_weights = router_fn(module, hidden_states)
    local_expert_count = module.experts.local_expert_count
    global_expert_count = local_expert_count * ep_group.size()
    with expert_parallel_region():
        capacity_factor = _resolve_capacity_factor(module)
        keep = None
        if capacity_factor is not None:
            keep, _ = apply_capacity_limit(
                topk_indices, capacity_factor, global_expert_count, topk_weights,
            )
        token_count = hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0]
        ranges = _chunk_ranges(token_count, num_chunks, chunk_size)
        ranges = _align_chunk_ranges(
            ranges, token_count, chunk_size, hidden_states.device, ep_group,
        )
        metadata = _prepare_chunk_metadata(topk_indices, keep, ranges, local_expert_count, ep_group)
        inputs = _ChunkInputs(
            hidden_states, topk_indices, topk_weights, keep, ranges, metadata,
            use_fused_moe_token_permute_and_unpermute,
        )
        expert_offset = dist.get_rank(group=ep_group) * local_expert_count
        return _forward_chunks(module, inputs, ep_group, expert_offset, recompute)


__all__ = ["ep_chunked_routed_forward"]
