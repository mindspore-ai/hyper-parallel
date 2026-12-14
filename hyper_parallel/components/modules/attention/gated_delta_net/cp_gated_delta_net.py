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
"""GDN Ulysses and state-CP scheduling over the complete local algorithm."""
from __future__ import annotations
import math
from typing import Any, Optional

import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable

from hyper_parallel.components.functional.gated_delta_net import (
    chunk_gated_delta_rule, is_triton_gdn_available,
)
from hyper_parallel.components.functional.gated_delta_net_triton import (
    get_fla_gdn_ops, prepare_gdn_fla, finish_gdn_fla_backward,
)
from hyper_parallel.components.functional.gated_delta_net_ascendc import (
    GDNNativePrepared, load_gdn_native_state_ops, prepare_gdn_native, finish_gdn_native_forward,
)
from hyper_parallel.components.functional.linear_attention_convolution import fused_causal_conv1d, packed_causal_conv1d
from hyper_parallel.components.modules.attention.linear_attention_utils.layer_adapter import (
    prepare_linear_attention_input,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.cp_convolution import (
    causal_convolutions_with_halo,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.parallel_layout import (
    validate_linear_attention_layout, split_linear_attention_mesh,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import (
    PackedSequenceInfo, local_chunk_metadata,
)
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh
# Reuse existing transport plans only; GDN supplies its own release S/M and G/N.
from hyper_parallel.components.modules.attention.kimi_delta_attention.cp_kimi_delta_attention import build_kda_state_cp
from hyper_parallel.distributed.context_parallel.collectives import exchange_sequence_heads
from hyper_parallel.distributed.module_binding import ParallelModuleSpec
from hyper_parallel.components.modules.attention.linear_attention_utils.cp_state_exchange import (
    NativeStateExchange, native_state_intervals,
)
from .gated_delta_net import GatedDeltaNetModule


# Convert natural-log decay to the log2 convention of native CP summary kernels.
LOG2_E = 1.0 / math.log(2.0)


class CPGatedDeltaNetModule(GatedDeltaNetModule):
    """GDN Ulysses and state CP execution sharing the complete local layer math."""

    def __init__(self, *, config: Any = None, module: torch.nn.Module | None = None,
                 module_fqn: str = "", context: Any = None, backend: str = "eager",
                 conv_backend: str | None = None, chunk_size: int = 64,
                 input_layout: str = "BSH", ulysses_degree: int | None = 1,
                 state_cp_method: str = "p2p", allgather_group_size: int = 1,
                 p2p_head_chunks: int = 1, reuse_cp_state_on_recompute: bool = False,
                 qk_norm_in_fp32: bool = False) -> None:
        """Retain the explicitly requested algorithm and deferred CP resources."""
        del module_fqn, context
        self.ulysses_degree = ulysses_degree
        self.state_cp_method = state_cp_method
        self.allgather_group_size = allgather_group_size
        self.p2p_head_chunks = p2p_head_chunks
        if reuse_cp_state_on_recompute and backend not in ("triton", "ascendc"):
            raise NotImplementedError("Checkpoint entry caching requires the Triton or Ascend C state backend.")
        self.reuse_cp_state_on_recompute, self._cp_entry_key = reuse_cp_state_on_recompute, object()
        self.state_cp = None
        if conv_backend is None and ulysses_degree == 1:
            conv_backend = "eager"
        super().__init__(config=config, module=module,
                         backend=backend, conv_backend=conv_backend, chunk_size=chunk_size,
                         input_layout=input_layout, qk_norm_in_fp32=qk_norm_in_fp32)
        self.cp_rank, self.cp_size = 0, 1
        self.ulysses_size, self.state_size = 1, 1
        self.ulysses_mesh = self.state_mesh = None
        self.ulysses_rank = 0
        self.cp_context = None
        self.convolve_after_exchange = ulysses_degree is None

    def prepare_input(self, hidden_states: torch.Tensor, options: dict) -> tuple:
        """Resolve real document boundaries against this CP rank's physical shard.

        Args:
            hidden_states: Local dense or flat hidden activations.
            options: Explicit backend options or invocation document metadata.
        """
        return prepare_linear_attention_input(hidden_states, options, self.cp_rank, self.cp_size)

    def parallel_module_spec(self) -> ParallelModuleSpec:
        """Expose the complete pipeline with internal state exchange owned by autograd."""
        return ParallelModuleSpec("attention.gdn.cp", "cp",
                                  {"execute_attention_pipeline": ("operands", "info")},
                                  validate=validate_linear_attention_layout)

    def bind_parallel(self, binding: Any) -> None:
        """Collectively bind CP groups once, preserving GDN's qualified modes.

        Args:
            binding: Resolved parallel binding containing the CP context.
        """
        if binding.cp_context is None:
            raise ValueError("GDN CP requires CPContext")
        self.cp_context = binding.cp_context
        self.cp_rank, self.cp_size = self.cp_context.rank, self.cp_context.size
        degree = self.cp_size if self.ulysses_degree is None else self.ulysses_degree
        if not isinstance(degree, int) or isinstance(degree, bool) or degree < 1 or self.cp_size % degree:
            raise ValueError("GDN Ulysses degree must divide CP size")
        self.ulysses_size, self.state_size = degree, self.cp_size // degree
        self.convolve_after_exchange = self.ulysses_degree is None or (1 < self.cp_size == degree)
        if self.num_k_heads % degree or self.num_v_heads % degree:
            raise ValueError("GDN Ulysses degree must divide query and value heads")
        self._bind_state_groups(degree)

    def _bind_state_groups(self, degree: int) -> None:
        """Create head-shard state groups once, retaining the parent root mapping."""
        self.state_mesh = self.cp_context.mesh
        if 1 < degree < self.cp_size:
            hybrid = split_linear_attention_mesh(self.state_mesh, degree, ("gdn_state", "gdn_ulysses"))
            self.state_mesh, self.ulysses_mesh = hybrid["gdn_state"], hybrid["gdn_ulysses"]
            self.ulysses_rank = self.ulysses_mesh.get_local_rank()
        if not self.convolve_after_exchange and self.cp_size > 1:
            if self.backend not in ("triton", "ascendc"):
                raise NotImplementedError("GDN state CP requires Triton or Ascend C")
            self.state_cp = build_kda_state_cp(self.state_mesh, self.state_cp_method, self.allgather_group_size)
            # Bind is collective; a reset-pruned first forward need not be.
            if self.state_cp_method == "recursive_doubling" and self.state_cp is not None:
                self.state_cp.initialize_group()

    def _exchange_raw_inputs(self, operands: tuple) -> tuple:
        """Exchange packed Q/K/V and gates before pure-Ulysses convolution."""
        mixed, beta, decay = operands
        if self.cp_size == 1:
            return mixed, beta, decay
        widths = (self.conv_dim // self.cp_size, self.num_v_heads // self.cp_size,
                  self.num_v_heads // self.cp_size)
        chunks = [tensor.split(width, dim=-1) for tensor, width in zip((mixed, beta, decay), widths)]
        packed = torch.cat([torch.cat(parts, dim=-1) for parts in zip(*chunks)], dim=-1).contiguous()
        packed = exchange_sequence_heads(packed, self.cp_context.mesh, split_dim=2, concat_dim=1)
        return packed.split(widths, dim=-1)

    def _local_conv_parameter(self, parameter: torch.Tensor | None) -> torch.Tensor | None:
        if parameter is None:
            return None
        width = self.conv_dim // self.cp_size
        return parameter.narrow(0, self.cp_rank * width, width)

    def _convolve_local_heads(self, mixed: torch.Tensor, info: PackedSequenceInfo | None) -> torch.Tensor:
        conv = self.conv1d
        weight, bias = self._local_conv_parameter(conv.weight), self._local_conv_parameter(conv.bias)
        if info is not None:
            return packed_causal_conv1d(mixed, conv, info, weight=weight, bias=bias, backend=self.conv_backend)
        if self.conv_backend != "eager":
            return fused_causal_conv1d(mixed, weight, bias, backend=self.conv_backend, dilation=conv.dilation[0])
        output = torch.conv1d(mixed.transpose(1, 2), weight, bias, stride=conv.stride,
                          padding=conv.padding, dilation=conv.dilation, groups=mixed.shape[-1])
        return F.silu(output[:, :, :mixed.shape[1]]).transpose(1, 2)

    def execute_attention_pipeline(self, operands: tuple, info: PackedSequenceInfo | None) -> torch.Tensor:
        """Exchange tokens before pure-U convolution, or exchange states inside P2P autograd.

        Args:
            operands: Projected inputs consumed by this attention stage.
            info: Immutable packed-sequence metadata, or None for dense input.
        """
        if self.cp_context is None:
            raise RuntimeError("Bind GDN CP resources before forward")
        if self.convolve_after_exchange:
            mixed, beta, decay = self._exchange_raw_inputs(operands)
            info = None if info is None else info.ulysses(self.cp_size, self.cp_rank)
            mixed = self._convolve_local_heads(mixed, info)
            heads = self.num_v_heads // self.cp_size
            a_log = self.A_log.narrow(0, self.cp_rank * heads, heads)
            dt_bias = self.dt_bias.narrow(0, self.cp_rank * heads, heads)
            inputs = self.prepare_core_inputs(mixed, beta, decay, self.cp_size, a_log, dt_bias)
            output = self.run_local_core(inputs, info)
            return (output if self.cp_size == 1 else
                    exchange_sequence_heads(output, self.cp_context.mesh, split_dim=1, concat_dim=2))
        mixed, beta, decay = operands
        mixed, = causal_convolutions_with_halo((mixed,), (self.conv1d,), self.cp_context.mesh,
                                               self.cp_rank, self.cp_size, sequence_info=info,
                                               backend=self.conv_backend)
        inputs = self.prepare_core_inputs(mixed, beta, decay)
        if self.ulysses_mesh is not None:
            # Convolution and raw gates retain their original token ownership.
            # Equal Q/K and V splits preserve each compact GVA group.
            inputs = tuple(exchange_sequence_heads(tensor, self.ulysses_mesh, split_dim=2, concat_dim=1)
                           for tensor in inputs)
            info = None if info is None else info.ulysses(self.ulysses_size, self.ulysses_rank)
        output = self._run_state_core(inputs, info)
        return (output if self.ulysses_mesh is None else
                exchange_sequence_heads(output, self.ulysses_mesh, split_dim=1, concat_dim=2))

    def _run_state_core(self, inputs: tuple, info: PackedSequenceInfo | None) -> torch.Tensor:
        """Execute local phases on this head shard's chronological state group."""
        if self.backend == "triton":
            if not is_triton_gdn_available(*inputs):
                raise RuntimeError("GDN P2P Triton requires the fixed NPU BF16 K=V=128 contract")
            return triton_state_gdn(*inputs, self.state_mesh, self.state_mesh.get_local_rank(), self.state_size,
                                   sequence_info=info, state_cp=self.state_cp,
                                   p2p_head_chunks=self.p2p_head_chunks,
                                   reuse_cp_state_on_recompute=self.reuse_cp_state_on_recompute,
                                   cache_key=self._cp_entry_key)
        if self.backend == "ascendc" and self.state_size > 1:
            return ascendc_state_gdn(
                *inputs, cp_mesh=self.state_mesh, state_cp=self.state_cp, sequence_info=info,
                p2p_head_chunks=self.p2p_head_chunks,
                reuse_cp_state_on_recompute=self.reuse_cp_state_on_recompute, cache_key=self._cp_entry_key)
        return self.run_local_core(inputs, info)


class _GDNStateFunction(torch.autograd.Function):
    """Run FLA local stages while Hyper owns state exchange and checkpoint replay.

    Dense batches become independent token windows, never extra heads. The
    released backward-summary kernel handles one window per invocation.
    """

    @staticmethod
    def forward(ctx: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                gate: torch.Tensor, beta: torch.Tensor, metadata: dict,
                exchange: NativeStateExchange) -> torch.Tensor:
        """Prepare local maps, exchange entry states, then evaluate local outputs."""
        ops = get_fla_gdn_ops()
        reception = exchange.receive(query, True)
        query, key, q_rstd, k_rstd, gate, matrix, weights, updates = prepare_gdn_fla(
            (query, key, value, gate, beta), metadata)
        tail, head, prefix, suffix = native_state_intervals(
            exchange.info, exchange.local_length, exchange.rank, exchange.size)
        if exchange.batch_size > 1:
            tail = head = metadata["cu_seqlens"]
        elif exchange.info is not None:
            tail, head = metadata["cu_seqlens"][-2:], metadata["cu_seqlens"][:2]
        else:
            tail = torch.tensor(tail, device=query.device, dtype=torch.int64)
            head = torch.tensor(head, device=query.device, dtype=torch.int64)
        maps = None
        if exchange.needs_summary(True):
            maps = query.new_empty((exchange.batch_size, value.shape[2], 128, 256), dtype=torch.float32)
            ops.summary_fwd(k=key, w=weights, u=updates, g=gate, hm=maps, cu_seqlens=tail, multi_seqs=True)
            same_window = exchange.info is None or exchange.info.num_sequences == 1
            if same_window and prefix > 0 and suffix > 0:
                exchange.local_transition = maps[..., 128:].contiguous()
        initial, send_handle, send_payloads = exchange.exchange(ops, maps, reception, True, prefix)
        del maps, reception
        # Only the first local fragment may inherit a state. Do not retain the
        # zero slots for documents which reset locally across forward/backward.
        entry = initial if exchange.info is None or exchange.info.continues_previous else None
        if exchange.info is not None:
            initial = exchange.info.first_state(entry)
        hidden, values, _ = ops.local.chunk_gated_delta_rule_fwd_h(
            k=key, w=weights, u=updates, g=gate, initial_state=initial,
            output_final_state=False, chunk_size=64, **metadata)
        output = ops.local.chunk_fwd_o(q=query, k=key, v=values, h=hidden, g=gate,
                                       scale=key.shape[-1] ** -0.5, chunk_size=64, **metadata)
        local_transition = exchange.local_transition
        exchange.local_transition = None
        ctx.save_for_backward(query, key, value, gate, beta, matrix, q_rstd, k_rstd, entry, local_transition)
        ctx.exchange, ctx.local_metadata, ctx.head, ctx.suffix = exchange, metadata, head, suffix
        if send_handle is not None:
            send_handle.wait()
        del send_payloads  # Keep asynchronous send storage alive through completion.
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Recompute local intermediates and exchange only boundary gradients."""
        ops = get_fla_gdn_ops()
        saved = ctx.saved_tensors
        query, key, value, gate, beta, matrix, _, _, initial, local_transition = saved
        exchange, metadata = ctx.exchange, ctx.local_metadata
        if exchange.info is not None:
            initial = exchange.info.first_state(initial)
        grad_output = grad_output.contiguous()
        reception = exchange.receive(query, False)
        weights, updates = ops.local.recompute_w_u_fwd(k=key, v=value, beta=beta, A=matrix, g=gate, **metadata)
        hidden, values, _ = ops.local.chunk_gated_delta_rule_fwd_h(
            k=key, w=weights, u=updates, g=gate, initial_state=initial,
            output_final_state=False, chunk_size=64, **metadata)
        del updates, initial
        dv_local = ops.local.chunk_bwd_dv_local(q=query, k=key, g=gate, do=grad_output,
                                               scale=key.shape[-1] ** -0.5, chunk_size=64, **metadata)
        maps = None
        if exchange.needs_summary(False):
            maps = query.new_empty((exchange.batch_size, value.shape[2], 128, 256), dtype=torch.float32)
            same_window = exchange.info is None or exchange.info.num_sequences == 1
            compute_transition = local_transition is None and same_window and ctx.suffix > 0 and (
                exchange.info.continues_previous if exchange.info is not None else exchange.rank > 0)
            if local_transition is not None:
                maps[..., 128:].copy_(local_transition.transpose(-1, -2))
            elif not compute_transition:
                maps[..., 128:].zero_()
            for sample in range(exchange.batch_size):
                ops.summary_bwd(q=query, k=key, w=weights, do=grad_output, dv=dv_local, g=gate,
                                dhm=maps[sample], scale=key.shape[-1] ** -0.5,
                                cu_seqlens=ctx.head[sample:sample + 2], compute_transition=compute_transition)
        terminal, send_handle, send_payloads = exchange.exchange(ops, maps, reception, False, ctx.suffix)
        del maps, reception
        if exchange.info is not None:
            terminal = exchange.info.last_state(terminal)
        work = [weights, hidden, values, dv_local]
        del weights, hidden, values, dv_local
        # G/N already supplies the CP entry gradient; local dh0 has no consumer.
        gradients = finish_gdn_fla_backward(saved[:8], work,
                                            grad_output, terminal, None, metadata)
        if send_handle is not None:
            send_handle.wait()
        del send_payloads
        return (*gradients[:5], None, None)


def triton_state_gdn(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
    cp_mesh: DeviceMesh, cp_rank: int, cp_size: int, sequence_info: Optional[PackedSequenceInfo] = None,
    *, state_cp: Any = None, p2p_head_chunks: int = 1,
    reuse_cp_state_on_recompute: bool = False, cache_key: object = None,
) -> torch.Tensor:
    """Execute FLA GDN over Hyper's chronological state transport."""
    del cp_rank
    if not is_triton_gdn_available(query, key, value, g, beta):
        raise ValueError("FLA GDN state CP requires BF16 NPU Q/K/V/beta, FP32 gates and K=V=128.")
    if sequence_info is not None and query.shape[0] != 1:
        raise ValueError("Packed GDN CP requires physical batch size one.")
    if cp_size == 1:
        return chunk_gated_delta_rule(
            query, key, value, g, beta, backend="triton", use_qk_l2norm_in_kernel=True,
            cu_seqlens=None if sequence_info is None else sequence_info.materialize(query.device, 64).cu_seqlens)[0]
    batch, tokens = query.shape[:2]
    if sequence_info is not None:
        metadata = sequence_info.materialize(query.device, 64).kwargs()
    else:
        offsets = tuple(index * tokens for index in range(batch + 1)) if batch > 1 else None
        descriptor = local_chunk_metadata(offsets, batch * tokens)
        metadata = {name: torch.tensor(values, dtype=torch.int64, device=query.device)
                    for name, values in descriptor.items()}
        if "chunk_indices" in metadata:
            metadata["chunk_indices"] = metadata["chunk_indices"].reshape(-1, 2)
    exchange = NativeStateExchange(cp_mesh, state_cp, sequence_info, tokens, value.shape[2],
                                   p2p_head_chunks, reuse_cp_state_on_recompute=reuse_cp_state_on_recompute,
                                   cache_key=cache_key, algorithm="gdn_fla", batch_size=batch)
    inputs = tuple(tensor.reshape(1, batch * tokens, *tensor.shape[2:]).contiguous()
                   for tensor in (query, key, value, g, beta))
    return _GDNStateFunction.apply(*inputs, metadata, exchange).reshape_as(value)


class _AscendCGDNState(torch.autograd.Function):
    """Keep local activations and asynchronous send storage owned by one invocation."""

    @staticmethod
    def forward(ctx: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                gate: torch.Tensor, beta: torch.Tensor, metadata: dict,
                exchange: NativeStateExchange) -> torch.Tensor:
        """Exchange the entry state, then run and save the local native forward."""
        ops = load_gdn_native_state_ops()
        reception = exchange.receive(query, True)
        prepared = prepare_gdn_native((query, key, value, gate, beta), metadata)
        tail, head, prefix, suffix = native_state_intervals(
            exchange.info, exchange.local_length, exchange.rank, exchange.size)
        if exchange.batch_size > 1:
            tail = head = metadata["cu_seqlens"]
        maps = None
        if exchange.needs_summary(True):
            # GDN local phases use natural log. Native summary kernels use log2.
            maps = ops.pre_process_fwd_kernel_merged(
                prepared.key, prepared.weights, prepared.updates,
                g=prepared.gate * LOG2_E, cu_seqlens=tail, chunk_size=64)
        initial, send_handle, payloads = exchange.exchange(ops, maps, reception, True, prefix)
        del maps, reception
        if exchange.info is not None:
            initial = exchange.info.first_state(initial)
        output, hidden, values = finish_gdn_native_forward(prepared, initial, metadata)
        prepared = prepared._replace(updates=None)
        ctx.save_for_backward(*prepared, hidden, values)
        ctx.exchange, ctx.native_metadata, ctx.head, ctx.suffix = exchange, metadata, head, suffix
        if send_handle is not None:
            send_handle.wait()
        del payloads
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple:
        """Exchange the exit-state gradient before completing local native gradients."""
        ops = load_gdn_native_state_ops()
        # Unpack once: non-reentrant checkpoint consumes each saved-tensor handle.
        saved = ctx.saved_tensors
        prepared = GDNNativePrepared(*saved[:11])
        hidden, values = saved[11:]
        exchange, metadata = ctx.exchange, ctx.native_metadata
        reception = exchange.receive(prepared.query, False)
        grad = grad_output.transpose(1, 2).contiguous()
        scale = prepared.key.shape[-1] ** -0.5
        dv_local = ops.chunk_bwd_dv_local(
            prepared.query, prepared.key, grad, prepared.gate, scale, 64,
            A=prepared.matrix_a, **metadata)
        maps = None
        if exchange.needs_summary(False):
            summary_gate = prepared.gate * LOG2_E
            # Each backward call summarizes one packed sample without copying tokens.
            summaries = [ops.pre_process_bwd_kernel_merged(
                prepared.query, prepared.key, prepared.weights, grad, dv_local, scale, 64,
                g=summary_gate, cu_seqlens=ctx.head[index:index + 2])
                for index in range(len(ctx.head) - 1)]
            maps = summaries[0] if len(summaries) == 1 else torch.stack(summaries)
            del summaries, summary_gate
        terminal, send_handle, payloads = exchange.exchange(ops, maps, reception, False, ctx.suffix)
        del maps, reception
        if exchange.info is not None:
            terminal = exchange.info.last_state(terminal)
        dh, _, du = ops.chunk_gated_delta_rule_bwd_dhu(
            prepared.query, prepared.key, prepared.weights, grad, dv_local, scale, 64,
            g=prepared.gate, dht=None if terminal is None else terminal.to(prepared.query.dtype),
            use_exp2=False, **metadata)
        del dv_local, terminal
        value = (prepared.value_head if prepared.value_token is None else
                 prepared.value_token.transpose(1, 2).contiguous())
        dq, dk, dv, dbeta, dgate = ops.chunk_gated_delta_rule_bwd_finalize(
            prepared.query, prepared.key, value, values, grad, du,
            prepared.gate, prepared.beta, hidden, dh, prepared.matrix_a,
            q_rstd=prepared.q_rstd, k_rstd=prepared.k_rstd, scale=scale,
            use_qk_l2_norm_in_kernel=True, use_exp2=False, **metadata)
        gradients = tuple(tensor.transpose(1, 2).contiguous() for tensor in (dq, dk, dv, dgate, dbeta))
        if send_handle is not None:
            send_handle.wait()
        del payloads
        return (*gradients, None, None)


def ascendc_state_gdn(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                      gate: torch.Tensor, beta: torch.Tensor, *, cp_mesh: Any,
                      state_cp: Any = None, sequence_info: Any = None,
                      p2p_head_chunks: int = 1, reuse_cp_state_on_recompute: bool = False,
                      cache_key: object = None) -> torch.Tensor:
    """Execute dense/TND GDN P2P or AllGather with compact native GVA.

    Args:
        query: Raw BF16 queries [B,T,Hq,128], normalized inside native Prepare.
        key: Matching compact keys, with Hv a multiple of Hq.
        value: BF16 values [B,T,Hv,128].
        gate: Effective log-decay [B,T,Hv], before chunk cumsum.
        beta: Effective delta coefficients [B,T,Hv].
        cp_mesh: Existing chronological state CP mesh.
        state_cp: Gather executor, or None for ordinary P2P.
        sequence_info: Real packed document metadata for this rank.
        p2p_head_chunks: State packets; local Prepare and summary kernels stay unsplit.
        reuse_cp_state_on_recompute: Reuse this forward entry during a HyperParallel checkpoint replay.
        cache_key: Stable caller identity; direct callers otherwise follow invocation order.

    Returns:
        Token-major output. State communication and apply use FP32; only the
        native Dhu boundary converts the terminal gradient to the input dtype.
    """
    if query.device.type != "npu" or query.dtype != torch.bfloat16:
        raise ValueError("Native GDN state CP requires BF16 NPU inputs.")
    if query.ndim != 4 or query.shape[0] < 1 or query.shape[-1] != 128 or value.shape[-1] != 128:
        raise ValueError("Native GDN state CP requires [B,T,H,128] inputs.")
    if sequence_info is not None and query.shape[0] != 1:
        raise ValueError("Packed native GDN state CP requires physical batch size one.")
    if (key.shape != query.shape or value.shape[:2] != query.shape[:2]
            or value.shape[2] % query.shape[2] or gate.shape != value.shape[:-1] or beta.shape != gate.shape):
        raise ValueError("Native GDN state CP requires matching Q/K and Hv divisible by Hq, with gates [B,T,Hv].")
    load_gdn_native_state_ops()
    batch, tokens = query.shape[:2]
    offsets = None if sequence_info is None else sequence_info.local_offsets
    if batch > 1:
        offsets = tuple(index * tokens for index in range(batch + 1))
    metadata = local_chunk_metadata(offsets, batch * tokens)
    exchange = NativeStateExchange(cp_mesh, state_cp, sequence_info, tokens, value.shape[2],
                                   p2p_head_chunks, reuse_cp_state_on_recompute=reuse_cp_state_on_recompute,
                                   cache_key=cache_key, algorithm="gdn", batch_size=batch)
    inputs = tuple(tensor.reshape(1, batch * tokens, *tensor.shape[2:])
                   for tensor in (query, key, value, gate, beta))
    output = _AscendCGDNState.apply(*inputs, metadata, exchange)
    return output.reshape_as(value)
