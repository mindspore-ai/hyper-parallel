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
"""Double-buffer token dispatch/compute/return; no expert lifecycle decisions."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.distributed as dist

from hyper_parallel.distributed.expert_parallel.moonep.backends.collective.expert_execution_plan import ExecutionPlan
from hyper_parallel.distributed.expert_parallel.moonep.ep_communication_stream import communication_stream
from hyper_parallel.distributed.expert_parallel.moonep.schedules.chunked_execution_plan import (
    ChunkLayout,
    DeviceChunk,
    compile_chunks,
)
from hyper_parallel.distributed.expert_parallel.moonep.expert_binding import CollectiveExpertBinding


class _ChunkIOPool:
    """Reuse the token communication stream; all tensor computation stays on the caller."""

    def __init__(self, device: torch.device, group: Any = None) -> None:
        """Bind bounded I/O resources without adding an NPU application stream."""
        self.device = device
        self.module = None if device.type == 'cpu' else torch.get_device_module(device)
        self.token = None
        if device.type == 'npu':
            self.token = communication_stream(group, device)
        elif self.module is not None and group is not None:
            self.token = self.module.Stream(device=device)
        self._io: dict[tuple, list[torch.Tensor]] = {}
        self.last_use = None
        self._source_indices: torch.Tensor | None = None

    def io_pair(self, template: torch.Tensor, role: str, rows: int) -> list[torch.Tensor]:
        """Retain two I/O slots across ordered phases; growth leaves in-flight views intact."""
        key = role, template.dtype, template.shape[-1]
        pair = self._io.get(key)
        if pair is None or pair[0].shape[0] < rows:
            pair = [template.new_empty((rows, template.shape[-1])) for _ in range(2)]
            self._io[key] = pair
        return pair

    def source_indices(self, rows: int) -> torch.Tensor:
        """Reuse the identity prefix needed by per-entry native reverse combine.

        Args:
            rows: Complete source-entry extent, known from tensor metadata.

        Returns:
            An INT32 identity permutation whose storage is shared by successive layers.
        """
        if self._source_indices is None or self._source_indices.numel() < rows:
            self._source_indices = torch.arange(rows, dtype=torch.int32, device=self.device)
        return self._source_indices[:rows]

    def context(self) -> Any:
        """Select the token communication domain; CPU execution stays sequential."""
        return nullcontext() if self.token is None else self.module.stream(self.token)

    def record(self) -> Any:
        """Record completion of the current stream's submitted work."""
        if self.module is None:
            return None
        event = self.module.Event()
        event.record(self.module.current_stream(self.device))
        return event

    def wait(self, event: Any) -> None:
        """Order subsequent current-stream work after the supplied event."""
        if event is not None:
            self.module.current_stream(self.device).wait_event(event)

    def protect(self, *values: torch.Tensor | None) -> None:
        """Retain storage until the current stream has finished using it."""
        if self.module is not None:
            for value in values:
                if value is not None:
                    value.record_stream(self.module.current_stream(self.device))


@dataclass
class _ChunkPhaseBuffers:
    """Two IO slots owned by the pool, plus this phase's source accumulators.

    Cached training F/replay keeps source_output and no return slots; uncached
    F and B use return slots and FP32 output accumulation. Backward alone may
    fill score_gradient. direct_receive entries are canonical views or None
    for rounds needing permutation; the list never owns another buffer pool.
    """

    receive: list[torch.Tensor]
    returned: list[torch.Tensor]
    output: torch.Tensor
    score_gradient: torch.Tensor | None
    source_output: torch.Tensor
    cache_return: bool
    direct_receive: list[torch.Tensor | None] = field(default_factory=list)
    source_indices: torch.Tensor | None = None


def allocate_chunk_phase_buffers(
    hidden: torch.Tensor,
    scores: torch.Tensor,
    chunks: ChunkLayout,
    *,
    save_source: bool,
    pool: _ChunkIOPool,
    source_cache: torch.Tensor | None = None,
) -> _ChunkPhaseBuffers:
    """Allocate chunk phase buffers."""
    width = hidden.shape[-1]
    sent = max((sum(chunk.spec.send_counts) for chunk in chunks), default=0)
    received = max((sum(chunk.spec.receive_counts) for chunk in chunks), default=0)
    identity = pool.source_indices(scores.numel()) if hidden.device.type == 'npu' else None
    return _ChunkPhaseBuffers(
        receive=pool.io_pair(hidden, 'receive', received),
        returned=[] if save_source else pool.io_pair(hidden, 'returned', sent),
        output=hidden.new_zeros(hidden.shape, dtype=hidden.dtype if save_source else torch.float32),
        score_gradient=None,
        source_output=(
            source_cache
            if source_cache is not None
            else hidden.new_empty((scores.numel() if save_source else 0, width))
        ),
        cache_return=save_source,
        source_indices=identity,
    )


def exchange_chunk_rows(
    output: torch.Tensor, value: torch.Tensor, receive: tuple[int, ...], send: tuple[int, ...], group: Any
) -> None:
    """Exchange chunk rows."""
    if len(send) == 1:
        output.copy_(value)
        return
    work = dist.all_to_all_single(
        output, value, output_split_sizes=list(receive), input_split_sizes=list(send), group=group, async_op=True
    )
    # On accelerator backends this orders T after the collective; no output is read before wait.
    work.wait()


def restore_chunk_return_order(value: torch.Tensor, chunk: DeviceChunk, scratch: torch.Tensor) -> torch.Tensor:
    """Gather through the cached inverse; an identity layout can send the result directly."""
    if chunk.restore_order is None:
        return value
    torch.index_select(value, 0, chunk.restore_order, out=scratch)
    return scratch


def combine_chunk_source_outputs(value: torch.Tensor, inverse: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Use the standard semantic unpermute kernel for one FP32-score source combine."""
    if value.device.type == 'npu':
        # Optional standard TorchNPU operator, independent of MoonEP native payloads.
        import torch_npu  # pylint: disable=import-outside-toplevel

        return torch_npu.npu_moe_token_unpermute(value, inverse, scores)
    restored = value.index_select(0, inverse).reshape(*scores.shape, value.shape[-1])
    return (restored.float() * scores.float().unsqueeze(-1)).sum(-2).to(value.dtype)


def select_chunk_receive_buffer(buffers: _ChunkPhaseBuffers, ordinal: int, rows: int) -> torch.Tensor:
    """Use an admitted full-arena view or the existing two-slot receive buffer."""
    direct = buffers.direct_receive[ordinal] if buffers.direct_receive else None
    return buffers.receive[ordinal % 2][:rows] if direct is None else direct


def run_chunk_dispatch_compute_return(
    chunks: ChunkLayout,
    streams: _ChunkIOPool,
    buffers: _ChunkPhaseBuffers,
    group: Any,
    pack: Callable,
    compute: Callable,
    combine: Callable,
    submitted: Callable,
    phase: str,
) -> None:
    """Prepack once on C and overlap its chunk computations with the existing token stream."""
    ready = [None] * len(chunks)
    merged = [None, None]
    streams.wait(streams.last_use)
    with torch.profiler.record_function(f'moonep_chunked::{phase}::pack_all'):
        packed = pack()
    inputs_ready = streams.record()
    with streams.context():
        streams.wait(inputs_ready)
        streams.protect(packed, buffers.source_output)

    def dispatch(ordinal: int) -> None:
        """Publish one arrival event without depending on the previous source merge."""
        chunk = chunks[ordinal]
        with streams.context(), torch.profiler.record_function(f'moonep_chunked::{phase}::D{ordinal}'):
            received = sum(chunk.spec.receive_counts)
            payload = packed[chunk.source_begin : chunk.source_end]
            destination = select_chunk_receive_buffer(buffers, ordinal, received)
            streams.protect(destination)
            exchange_chunk_rows(destination, payload, chunk.spec.receive_counts, chunk.spec.send_counts, group)
            ready[ordinal] = streams.record()

    def calculate(ordinal: int) -> tuple[torch.Tensor, Any]:
        """Enqueue Cq and its completion event before an independent return uses T."""
        chunk = chunks[ordinal]
        streams.wait(ready[ordinal])
        received = select_chunk_receive_buffer(buffers, ordinal, sum(chunk.spec.receive_counts))
        streams.protect(received, chunk.receive_order, chunk.boundaries)
        with torch.profiler.record_function(f'moonep_chunked::{phase}::C{ordinal}'):
            value = compute(ordinal, chunk, received)
            scratch = buffers.receive[ordinal % 2][: sum(chunk.spec.receive_counts)]
            value = restore_chunk_return_order(value, chunk, scratch)
        return value, streams.record()

    if chunks:
        dispatch(0)
        if len(chunks) > 1:
            dispatch(1)
        current = calculate(0)
    for ordinal, chunk in enumerate(chunks):
        # The last backward block submits complete dW and owner hooks. The preceding dX return is already independent.
        defer_last = phase == 'B' and ordinal + 2 == len(chunks)
        following = calculate(ordinal + 1) if ordinal + 1 < len(chunks) and not defer_last else None
        value, computed = current
        with streams.context(), torch.profiler.record_function(f'moonep_chunked::{phase}::R{ordinal}'):
            streams.wait(computed)
            streams.protect(value)
            if buffers.cache_return:
                returned = buffers.source_output[chunk.source_begin : chunk.source_end]
            else:
                returned = buffers.returned[ordinal % 2][: sum(chunk.spec.send_counts)]
                if returned.shape[0]:
                    streams.wait(merged[ordinal % 2])
            exchange_chunk_rows(returned, value, chunk.spec.send_counts, chunk.spec.receive_counts, group)
            returned_ready = streams.record()
        if defer_last:
            following = calculate(ordinal + 1)
        if ordinal + 2 < len(chunks):
            dispatch(ordinal + 2)
        if not buffers.cache_return:
            with torch.profiler.record_function(f'moonep_chunked::{phase}::M{ordinal}'):
                streams.wait(returned_ready)
                streams.protect(returned)
                if returned.shape[0]:
                    combine(chunk, returned)
                merged[ordinal % 2] = streams.record()
        current = following
    submitted()
    with streams.context():
        completed = streams.record()
    streams.wait(completed)
    if buffers.cache_return and chunks and packed.shape[0]:
        with torch.profiler.record_function(f'moonep_chunked::{phase}::source_combine'):
            combine(chunks[-1], buffers.source_output)
    streams.last_use = streams.record()
    streams.protect(buffers.output)
    if buffers.score_gradient is not None:
        streams.protect(buffers.score_gradient)


class ChunkedTokenPipeline:
    """Optional Python transport backend shared by sequential MoonEP expert layers.

    This implementation uses ordinary all_to_all_single and grouped GEMM. The
    token group also carries replica weights and gradients in submission order.
    """

    def __init__(self, token_group: Any, chunk_rows: int) -> None:
        """Bind the shared EP payload group and the per-round receive-row limit.

        Args:
            token_group: Shared payload group with the EP members in their original order.
            chunk_rows: Positive maximum received entries in a compute round.
        """
        if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
            raise ValueError('chunk_rows must be a positive integer')
        self.group, self.chunk_rows = token_group, chunk_rows
        self._plans: dict[int, ChunkLayout] = {}
        self._streams: dict[torch.device, _ChunkIOPool] = {}

    def forget(self, plan: ExecutionPlan) -> None:
        """Release only this completed execution's immutable chunk metadata.

        Args:
            plan: Placement retired by the existing MoonEP lifecycle.
        """
        self._plans.pop(id(plan), None)

    def prepare_chunk_layout(self, plan: ExecutionPlan, executor: Any, *, backward_maps: bool = True) -> ChunkLayout:
        """Prepare chunk layout."""
        chunks = self._plans.get(id(plan))
        if chunks is None:
            chunks = compile_chunks(plan, self.chunk_rows, executor.top_k, backward_maps=backward_maps)
            self._plans[id(plan)] = chunks
        elif chunks.plan is not plan:
            raise RuntimeError('chunk cache identity differs from the retained execution')
        return chunks


def prepare_chunk_phase_resources(
    backend: ChunkedTokenPipeline,
    plan: ExecutionPlan,
    executor: Any,
    hidden: torch.Tensor,
    scores: torch.Tensor,
    save_source: bool,
    source_cache: torch.Tensor | None = None,
) -> tuple[_ChunkIOPool, ChunkLayout, _ChunkPhaseBuffers]:
    """Prepare chunk phase resources."""
    streams = backend._streams.get(hidden.device)
    if streams is None:
        streams = _ChunkIOPool(hidden.device, backend.group)
        backend._streams[hidden.device] = streams
    if hidden.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError('chunk input must use FP32, BF16 or FP16')
    chunks = backend.prepare_chunk_layout(plan, executor, backward_maps=save_source)
    buffers = allocate_chunk_phase_buffers(
        hidden, scores, chunks, save_source=save_source, pool=streams, source_cache=source_cache
    )
    return streams, chunks, buffers
