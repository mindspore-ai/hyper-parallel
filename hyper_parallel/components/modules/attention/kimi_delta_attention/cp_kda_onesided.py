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
"""Explicit experimental KDA head-packet producer and one-sided state transport."""

from __future__ import annotations

# Context parallel is Torch-only; this optional component specifically targets NPU.

import importlib
from typing import Any

import torch

from hyper_parallel.core.context_parallel.onesided import StatePullArena
from hyper_parallel.components.modules.attention.linear_attention_utils.cp_state_exchange import NativeStateExchange


class KDAOneSidedP2P:
    """Own KDA's optional SHMEM state transport; construction and close are collective.

    This experimental adapter uses group-local peers without a power-of-two
    restriction. It targets A2, B1/K=V128 and BT64 with configurable heads.
    It preserves full-head prepare and local h/dhu.
    With H96 and four packets, two groups each publish two H24 packets.
    Other head counts use balanced nonempty ranges. Setting producer_groups=1
    supplies the full-summary control. No global interception
    or implicit transport fallback is used.

    Args:
        group: Chronological HCCL group with independently reachable SDK peers.
        bootstrap_uri: SHMEM bootstrap endpoint, distinct from HCCL.
        num_heads: Number of equal query/key/value heads.
        packets: Maximum number of head packets, capped at num_heads.
        producer_groups: Requested producer groups, capped at the packet count.
        reserved_workers: Zero, or 16 programs for the second group's S/G only.
        heap_bytes: SDK heap shared by compatible instances in this process.
        batch_submission: Submit one host task per producer group with arena-owned
            FP32 apply plans. Does not change producer or consumer scheduling.
    """

    def __init__(self, group: Any, *, bootstrap_uri: str, num_heads: int = 96, packets: int = 4,
                 producer_groups: int = 2,
                 reserved_workers: int = 0, heap_bytes: int = 192 * 2**20,
                 batch_submission: bool = False) -> None:
        """Create a qualified producer configuration and its explicitly owned arena."""
        if num_heads < 1 or packets < 1 or producer_groups < 1:
            raise ValueError("Heads, packets and producer groups must be positive.")
        packets = min(packets, num_heads)
        producer_groups = min(producer_groups, packets)
        if producer_groups not in (1, 2) or reserved_workers not in (0, 16):
            raise ValueError("Qualified producer groups are 1/2 and worker limits are 0/16.")
        if reserved_workers and producer_groups != 2:
            raise ValueError("The worker limit applies only to a second producer group.")
        self.num_heads = num_heads
        self.producer_groups = producer_groups
        self.group_packets = tuple(index * packets // producer_groups for index in range(producer_groups + 1))
        self.reserved_workers = reserved_workers
        self.arena = StatePullArena(group, (1, num_heads, 128, 128), packets=packets,
                                    bootstrap_uri=bootstrap_uri, heap_bytes=heap_bytes,
                                    batch_submission=batch_submission)

    def validate(self, group: Any, query: torch.Tensor, value: torch.Tensor, chunk_size: int) -> None:
        """Reject unsupported layouts before reserving an invocation or communicating.

        Args:
            group: Existing state CP process group.
            query: Projected query tensor in BSHK layout.
            value: Projected value tensor in BSHV layout.
            chunk_size: Local recurrence chunk length.
        """
        self.arena.check_stream()
        if group is not self.arena.group:
            raise ValueError("KDA transport must use the same precreated state process group.")
        if (query.device != self.arena.device or value.device != self.arena.device
                or query.dtype != torch.bfloat16 or value.dtype != torch.bfloat16
                or query.shape[0] != 1 or query.shape[2:] != (self.num_heads, 128)
                or value.shape[0] != 1 or value.shape[2:] != (self.num_heads, 128) or chunk_size != 64):
            raise ValueError("KDA state pull requires NPU BF16 B1/K=V128 with the configured head count and BT64.")

    def prepare_forward(self, key: torch.Tensor, weight: torch.Tensor, value: torch.Tensor,
                        gate: torch.Tensor, sequence_info: Any, chunk_size: int,
                        exchange: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Publish each group's S/M before producing the next group's summaries.

        Args:
            key: Prepared keys.
            weight: WY weights.
            value: Prepared values.
            gate: Cumulative chunk gates.
            sequence_info: Packed document metadata, or None for dense input.
            chunk_size: Local recurrence chunk length.
            exchange: Invocation owning packet publication and receive state.

        Returns:
            Local S and optional M, or two None values when there is no consumer.
        """
        if not exchange.sends:
            return None, None
        # Keep optional Triton producers out of the Ascend C transport import path.
        kernels = importlib.import_module(
            "hyper_parallel.components.functional._triton.kimi_delta_attention.state_summary")
        tail = slice(None) if sequence_info is None else sequence_info.tail
        key, weight, value, gate = (tensor[:, tail].contiguous() for tensor in (key, weight, value, gate))
        length = key.shape[1]
        state = torch.empty(self.arena.state_shape, device=key.device, dtype=torch.float32)
        needs_matrix = exchange.receives and (sequence_info is None or sequence_info.transfer_active)
        matrix = torch.empty_like(state) if needs_matrix else None
        for group in range(self.producer_groups):
            first = self.group_packets[group]
            count = self.group_packets[group + 1] - first
            start = self.arena.packet_offsets[first]
            width = self.arena.packet_offsets[first + count] - start
            part = state[:, start:start + width]
            transfer = None if matrix is None else matrix[:, start:start + width]
            workers = min(self.reserved_workers, width) if group else 0
            kernel = (kernels.kda_bounded_state_summary_kernel if workers
                      else kernels.kda_split_state_summary_kernel)
            options = {"NUM_WORKERS": workers} if workers else {}
            kernel[(workers,) if workers else (1, width)](
                key, weight, value, gate, part, transfer if transfer is not None else part, length,
                H=width, H_TOTAL=self.num_heads, HEAD_OFFSET=start, K=128, V=128, BT=chunk_size, BV=128,
                OUTPUT_MODE=1, num_warps=2, **options)
            if transfer is not None:
                kernels.kda_state_transition_kernel[(4, width)](
                    key, weight, gate, transfer, length, H=width, H_TOTAL=self.num_heads, HEAD_OFFSET=start,
                    K=128, BT=chunk_size, BV=32, num_warps=4, num_stages=1)
            exchange.publish_group(part, transfer, first, count)
        return state, matrix

    def prepare_backward(self, query: torch.Tensor, key: torch.Tensor, weight: torch.Tensor,
                         gate: torch.Tensor, grad_output: torch.Tensor, grad_value: torch.Tensor,
                         scale: float, chunk_size: int, sequence_info: Any,
                         matrix: torch.Tensor | None, exchange: Any) -> torch.Tensor | None:
        """Publish reverse G packets using the saved local M, transposed once.

        Args:
            query: Prepared queries.
            key: Prepared keys.
            weight: WY weights.
            gate: Cumulative chunk gates.
            grad_output: Gradient of attention output.
            grad_value: Intra-chunk value gradient.
            scale: Attention scale applied by the summary kernel.
            chunk_size: Local recurrence chunk length.
            sequence_info: Packed document metadata, or None for dense input.
            matrix: Saved forward transition, absent after an independent reset.
            exchange: Invocation owning reverse packet publication.

        Returns:
            Local G, or None when there is no consumer.
        """
        if not exchange.sends:
            return None
        kernels = importlib.import_module(
            "hyper_parallel.components.functional._triton.kimi_delta_attention.state_summary")
        head = slice(None) if sequence_info is None else sequence_info.head
        query, key, weight, gate, grad_output, grad_value = (
            tensor[:, head].contiguous() for tensor in (query, key, weight, gate, grad_output, grad_value))
        length = query.shape[1]
        state = torch.empty(self.arena.state_shape, device=query.device, dtype=torch.float32)
        transposed = matrix.transpose(-2, -1).contiguous() if matrix is not None else None
        for group in range(self.producer_groups):
            first = self.group_packets[group]
            count = self.group_packets[group + 1] - first
            start = self.arena.packet_offsets[first]
            width = self.arena.packet_offsets[first + count] - start
            part = state[:, start:start + width]
            transfer = None if transposed is None else transposed[:, start:start + width]
            workers = min(self.reserved_workers, width) if group else 0
            kernel = (kernels.kda_bounded_state_gradient_kernel if workers
                      else kernels.kda_state_grad_ext_kernel)
            options = {"NUM_WORKERS": workers} if workers else {}
            kernel[(workers,) if workers else (1, width)](
                query, key, weight, gate, grad_output, grad_value, part, float(scale), length,
                H=width, H_TOTAL=self.num_heads, HEAD_OFFSET=start, K=128, V=128, BT=chunk_size, BV=128,
                num_warps=2, **options)
            exchange.publish_group(part, transfer, first, count)
        return state

    def close(self) -> None:
        """Close collectively after all first backward calls or discarded graphs."""
        self.arena.close()

    def native_exchange(self, mesh: Any, sequence_info: Any, length: int, *,
                        reuse_cp_state_on_recompute: bool, cache_key: object) -> NativeStateExchange:
        """Bind the public Ascend C summaries to this transport for one invocation."""
        if self.reserved_workers:
            raise ValueError("reserved_workers applies only to the Triton summary producers.")
        return _KDAOneSidedNativeExchange(
            mesh, sequence_info, length, self,
            reuse_cp_state_on_recompute=reuse_cp_state_on_recompute, cache_key=cache_key)


class _KDAOneSidedNativeExchange(NativeStateExchange):
    """Retain the native local stages and replace only their P2P state exchange.

    Native Prepare returns head-major storage. B1 head slices are contiguous,
    so grouped S/M and G/N production needs no token-sized input packing.
    The reverse producer supplies native N directly; it is not replaced by M.T.
    """

    def __init__(self, mesh: Any, info: Any, length: int, transport: KDAOneSidedP2P,
                 **options: Any) -> None:
        super().__init__(mesh, None, info, length, transport.num_heads,
                         algorithm="kda_onesided", **{**options, "cache_key": (options["cache_key"], transport)})
        self.transport = transport
        self.lease = None

    def receive(self, reference: torch.Tensor, forward: bool) -> tuple:
        """Reserve a directional epoch, except during cached forward replay."""
        self._state_device = reference.device
        if forward:
            self.lease = self.transport.arena.retain_autograd()
            if self._bind_checkpoint_entry(reference):
                return None, None
        else:
            self.lease.check()
        return self.transport.arena.begin(
            int(not forward), self.peer(forward, True) is not None,
            self.peer(forward, False) is not None), None

    def _publish(self, produce: Any, reception: tuple) -> None:
        """Publish each completed native head group while the next group runs."""
        exchange, _ = reception
        if exchange is None or not exchange.sends:
            return
        transport = self.transport
        dependent = exchange.receives and (self.info is None or self.info.transfer_active)
        for first, last in zip(transport.group_packets, transport.group_packets[1:]):
            begin, end = (transport.arena.packet_offsets[index] for index in (first, last))
            maps = produce(begin, end).reshape(1, end - begin, 128, 256)
            # The native ABI interleaves S/M (G/N) columns. Materialize only the
            # small FP32 summaries; the prepared token tensors remain views.
            state = maps[..., :128].contiguous()
            matrix = maps[..., 128:].contiguous() if dependent else None
            exchange.publish_group(state, matrix, first, last - first)

    def prepare_forward(self, ops: Any, prepared: Any, window: Any, reception: tuple) -> None:
        """Use the unmodified native S/M primitive for each contiguous head group."""
        def produce(begin, end):
            return ops.pre_process_fwd_kernel_merged(
                prepared.kg[:, begin:end], prepared.w[:, begin:end], prepared.u[:, begin:end],
                gk=prepared.gk[:, begin:end], cu_seqlens=window)
        self._publish(produce, reception)

    def prepare_backward(self, ops: Any, prepared: tuple, window: Any,
                         scale: float, reception: tuple) -> None:
        """Preserve native G/N generation and its documented BF16 gate input."""
        exchange, _ = reception
        if not exchange.sends:
            return
        gate, query, key, weight, grad, local_grad = prepared
        gate = gate.to(query.dtype)
        def produce(begin, end):
            return ops.pre_process_bwd_kernel_merged(
                query[:, begin:end], key[:, begin:end], weight[:, begin:end],
                grad[:, begin:end], local_grad[:, begin:end], scale, 64,
                gk=gate[:, begin:end], cu_seqlens=window)
        self._publish(produce, reception)

    def _exchange_uncached(self, ops, packed, reception, forward, count):
        """Join the input before local h/dhu and release host submission ownership."""
        del ops, packed, forward, count
        exchange, _ = reception
        incoming = exchange.wait_input()
        exchange.finish()
        if incoming is None:
            # Match NativeStateExchange's explicit zero entry on chain endpoints.
            incoming = torch.zeros(self.transport.arena.state_shape,
                                   device=self._state_device, dtype=torch.float32)
        return incoming, None, None

    def finish_backward(self) -> None:
        """Permit collective close once this invocation's local backward finishes."""
        self.lease.complete()
