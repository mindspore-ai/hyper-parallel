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
# The local and WY orchestration adapts the following MIT-licensed sources
# from flash-linear-attention v0.6.0 (https://github.com/fla-org/flash-linear-attention):
#   fla/ops/gated_delta_rule/chunk.py
#   fla/ops/gated_delta_rule/backends/triton_ascend/wy_fast.py
#
# MIT License
#
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Thin GDN adapters over the released FLA local and CP primitives.

All gates passed between stages are cumulative log2 values. Hyper owns state
communication; FLA's cp_context is deliberately not used by this adapter.
"""
from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace
from typing import Any

import torch
from torch.autograd.function import once_differentiable


@lru_cache(maxsize=1)
def get_fla_gdn_ops() -> Any:
    """Load optional FLA release operations without importing kernels at startup."""
    # OpSelect imports functional adapters while registering implementations.
    from hyper_parallel.components.ops._dependency import import_fla_module  # pylint: disable=import-outside-toplevel
    return SimpleNamespace(
        local=import_fla_module("fla.ops.gated_delta_rule.chunk"),
        summary_fwd=_gdn_summary_forward,
        summary_bwd=_gdn_summary_backward,
        merge_state=import_fla_module("fla.ops.cp.chunk_merge").chunk_cp_merge,
    )


@lru_cache(maxsize=1)
def _get_gdn_state_kernels() -> Any:
    """Load NPU-only launch primitives after the state-CP contract is checked."""
    # A local/GPU FLA core must not import the optional Ascend backend.
    from hyper_parallel.components.ops._dependency import import_fla_module  # pylint: disable=import-outside-toplevel

    def jit_kernel(kernel: Any) -> Any:
        """Unwrap autotuning policy while retaining the release JIT function."""
        # FLA's public summary wrapper fixes BV=64 before autotuning; select the
        # value tile here while reusing its unchanged JIT implementation.
        while hasattr(kernel, "fn") and not hasattr(kernel, "src"):
            kernel = kernel.fn
        return kernel

    forward = import_fla_module("fla.ops.cp.chunk_fwd")
    backward = import_fla_module("fla.ops.cp.chunk_bwd")
    wy = import_fla_module("fla.ops.gated_delta_rule.backends.triton_ascend.wy_fast")
    # FLA has no public per-call WY workspace policy. Pin its launch helpers
    # explicitly; importing them here keeps the Ascend dependency optional.
    from fla.ops.gated_delta_rule.backends.triton_ascend.wy_fast import (  # pylint: disable=import-outside-toplevel
        _MAX_TILE_BWD as max_tile_bwd,
        _MAX_TILE_BWD_KV as max_tile_bwd_kv,
        _PREPARE_BWD_K_MEM_MULT as prepare_bwd_k_mem_mult,
        _PREPARE_BWD_KV_MEM_MULT as prepare_bwd_kv_mem_mult,
        _beta_npu_arg as beta_npu_arg,
        _bwd_col_tile as bwd_col_tile,
        _g_npu_arg as g_npu_arg,
        _launch_wy_core_grid as launch_wy_core_grid,
        _launch_wy_kernel as launch_wy_kernel,
        _t_npu_buf as t_npu_buf,
    )
    return SimpleNamespace(
        forward=jit_kernel(forward.chunk_cp_fwd_kernel_h),
        backward=jit_kernel(backward.chunk_cp_bwd_kernel_dh),
        forward_default=forward.chunk_cp_fwd_h,
        backward_default=backward.chunk_cp_bwd_dh,
        num_cores=wy.get_npu_properties()["num_aicore"],
        wy=wy,
        max_tile_bwd=max_tile_bwd,
        max_tile_bwd_kv=max_tile_bwd_kv,
        prepare_bwd_k_mem_mult=prepare_bwd_k_mem_mult,
        prepare_bwd_kv_mem_mult=prepare_bwd_kv_mem_mult,
        beta_npu_arg=beta_npu_arg,
        bwd_col_tile=bwd_col_tile,
        g_npu_arg=g_npu_arg,
        launch_wy_core_grid=launch_wy_core_grid,
        launch_wy_kernel=launch_wy_kernel,
        t_npu_buf=t_npu_buf,
    )


def _gdn_summary_forward(*, k, w, u, g, hm, cu_seqlens, multi_seqs=False):
    """Launch unchanged FLA S/M arithmetic with a full value tile at K=V=128."""
    _, tokens, heads, _ = k.shape
    value_heads = u.shape[2]
    kernels = _get_gdn_state_kernels()
    sequences = hm.shape[0] if multi_seqs else 1
    # Widen only when the original four-column-block grid needs multiple waves;
    # for very few heads, halving its programs can reduce useful parallelism.
    if 4 * value_heads * sequences <= kernels.num_cores:
        kernels.forward_default(k=k, w=w, u=u, g=g, hm=hm, cu_seqlens=cu_seqlens, multi_seqs=multi_seqs)
        return
    grid = (2, value_heads, sequences) if multi_seqs else (2, value_heads)
    kernels.forward[grid](
        k=k, v=u, w=w, g=g, gk=None, bg=None, u=u, hm=hm, cu_seqlens=cu_seqlens,
        T=0 if multi_seqs else tokens, H=heads, HV=value_heads, K=128, V=128, BT=64, BV=128, BK=128,
        USE_G=True, USE_GK=False, USE_BG=False, IS_VARLEN=cu_seqlens is not None, MULTI_SEQS=multi_seqs,
        num_warps=4, num_stages=1, multibuffer=False, set_workspace_multibuffer=1,
    )


def _gdn_summary_backward(*, q, k, w, do, dv, g, dhm, cu_seqlens, scale, compute_transition=True):
    """Launch unchanged FLA G/N arithmetic for one boundary sample window."""
    _, tokens, heads, _ = k.shape
    value_heads = do.shape[2]
    kernels = _get_gdn_state_kernels()
    if compute_transition and 4 * value_heads <= kernels.num_cores:
        kernels.backward_default(q=q, k=k, w=w, do=do, dv=dv, g=g, dhm=dhm, cu_seqlens=cu_seqlens, scale=scale)
        return
    # G and N occupy independent column blocks. Launch only G's blocks when
    # N is cached or its terminal gradient is zero; keep G's arithmetic intact.
    block_v = 64 if 4 * value_heads <= kernels.num_cores else 128
    columns = (256 if compute_transition else 128) // block_v
    kernels.backward[(columns, value_heads)](
        q=q, k=k, w=w, do=do, dv=dv, g=g, gk=None, dhm=dhm, cu_seqlens=cu_seqlens, scale=scale,
        T=tokens, H=heads, HV=value_heads, K=128, V=128, BT=64, BV=block_v, BK=128,
        USE_G=True, USE_GK=False, USE_BG=False, IS_VARLEN=cu_seqlens is not None,
        num_warps=4, num_stages=1, multibuffer=False, set_workspace_multibuffer=1,
    )


@torch.compiler.disable
def chunk_gated_delta_rule(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
    *, initial_state: torch.Tensor | None = None, output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False, chunk_size: int = 64,
    cu_seqlens: torch.Tensor | None = None, use_beta_sigmoid_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run release kernels with per-call NPU workspace and lifetime control."""
    if q.device.type != "npu":
        return get_fla_gdn_ops().local.chunk_gated_delta_rule(
            q, k, v, g, beta, initial_state=initial_state, output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            cu_seqlens=cu_seqlens, chunk_size=chunk_size,
        )
    if q.shape[2] != k.shape[2] or v.shape[2] % q.shape[2]:
        raise ValueError("GDN requires equal Q/K heads and an integer V-to-Q head ratio.")
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError("Packed GDN requires physical batch size one.")
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError("Packed GDN requires one initial state per document.")
    if chunk_size != 64:
        raise ValueError("The GDN Triton-Ascend adapter requires chunk_size=64.")
    return _GDNLocalFunction.apply(
        *(tensor.contiguous() for tensor in (q, k, v, g, beta)),
        None if initial_state is None else initial_state.contiguous(), output_final_state,
        use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel,
        None if cu_seqlens is None else cu_seqlens.contiguous(),
    )


class _GDNLocalFunction(torch.autograd.Function):
    """Own local saved tensors without replacing FLA's global backend registry.

    Forward preparation/state/output and all backward kernels remain in FLA.
    Only the Python lifetime and WY launch policy are shared with state CP.
    """

    @staticmethod
    @torch.amp.custom_fwd(device_type="npu")
    def forward(ctx: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                gate: torch.Tensor, beta: torch.Tensor, initial: torch.Tensor | None,
                output_final: bool, normalize: bool, sigmoid: bool,
                offsets: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Preserve the release's norm/beta and saved-input contract."""
        ops = get_fla_gdn_ops().local
        with torch.npu.device(query.device):
            q_rstd, k_rstd = None, None
            if normalize:
                query, q_rstd = ops.l2norm_fwd(query)
                key, k_rstd = ops.l2norm_fwd(key)
            beta_raw = beta
            if sigmoid:
                beta = ops.fused_beta_sigmoid(beta)
            indices = None if offsets is None else ops.prepare_chunk_indices(offsets, 64)
            metadata = {"cu_seqlens": offsets, "chunk_indices": indices}
            gate, output, matrix, final, initial, _ = ops.chunk_gated_delta_rule_fwd(
                q=query, k=key, v=value, g=gate, beta=beta, scale=key.shape[-1] ** -0.5,
                initial_state=initial, output_final_state=output_final, chunk_size=64, **metadata)
        ctx.save_for_backward(query, key, value, gate, beta, matrix, q_rstd, k_rstd,
                              initial, beta_raw, offsets, indices)
        ctx.sigmoid = sigmoid
        return output.to(query.dtype), final

    @staticmethod
    @once_differentiable
    @torch.amp.custom_bwd(device_type="npu")
    def backward(ctx: Any, grad_output: torch.Tensor, terminal: torch.Tensor | None) -> tuple:
        """Recompute local state and release it before the shared WY stage."""
        saved = ctx.saved_tensors
        query, key, value, gate, beta, matrix, _, _, initial, beta_raw, offsets, indices = saved
        metadata = {"cu_seqlens": offsets, "chunk_indices": indices}
        ops = get_fla_gdn_ops().local
        with torch.npu.device(query.device):
            grad_output = grad_output.contiguous()
            terminal = None if terminal is None else terminal.contiguous()
            weights, updates = ops.recompute_w_u_fwd(k=key, v=value, beta=beta, A=matrix, g=gate, **metadata)
            hidden, values, _ = ops.chunk_gated_delta_rule_fwd_h(
                k=key, w=weights, u=updates, g=gate, initial_state=initial,
                output_final_state=False, chunk_size=64, **metadata)
            del updates
            dv_local = ops.chunk_bwd_dv_local(q=query, k=key, g=gate, do=grad_output,
                                             scale=key.shape[-1] ** -0.5, chunk_size=64, **metadata)
            work = [weights, hidden, values, dv_local]
            del weights, hidden, values, dv_local
            dq, dk, dv, dg, db, dh0 = finish_gdn_fla_backward(
                saved[:8], work, grad_output, terminal, initial, metadata)
            if ctx.sigmoid:
                db = ops.fused_beta_sigmoid_bwd(beta_raw, db)
        return dq.to(query), dk.to(key), dv.to(value), dg.to(gate), db.to(beta_raw), dh0, None, None, None, None


def prepare_gdn_fla(inputs: tuple, metadata: dict) -> tuple:
    """Normalize compact Q/K and prepare the FLA log2-domain WY representation."""
    ops = get_fla_gdn_ops().local
    query, key, value, gate, beta = inputs
    query, q_rstd = ops.l2norm_fwd(query)
    key, k_rstd = ops.l2norm_fwd(key)
    gate = ops.chunk_local_cumsum(gate, chunk_size=64, scale=ops.RCP_LN2, **metadata)
    weights, updates, matrix = ops.chunk_gated_delta_rule_fwd_intra(
        k=key, v=value, g=gate, beta=beta, chunk_size=64, **metadata)
    return query, key, q_rstd, k_rstd, gate, matrix, weights, updates


def finish_gdn_fla_backward(
    inputs: tuple, work: list, grad_output: torch.Tensor, terminal: torch.Tensor | None,
    initial: torch.Tensor | None, metadata: dict,
) -> tuple:
    """Consume private work tensors and complete release backward arithmetic.

    The caller must transfer its only references into ``work``. Clearing this
    list lets h/v_new and their gradients die before WY allocates its workspace;
    saved forward inputs and asynchronous communication payloads are untouched.
    """
    ops = get_fla_gdn_ops().local
    query, key, value, gate, beta, matrix, q_rstd, k_rstd = inputs
    weights, hidden, values, dv_local = work
    work.clear()
    scale = key.shape[-1] ** -0.5
    dh, dh0, du = ops.chunk_gated_delta_rule_bwd_dhu(
        q=query, k=key, w=weights, g=gate, do=grad_output, dv=dv_local,
        h0=initial, dht=terminal, scale=scale, chunk_size=64, **metadata)
    del dv_local
    dq, dk, dw, dg = ops.chunk_bwd_dqkwg(
        q=query, k=key, v=values, w=weights, g=gate, h=hidden, dv=du,
        do=grad_output, dh=dh, scale=scale, chunk_size=64, **metadata)
    del weights, hidden, values, dh
    wy_work = [dw, du]
    del dw, du
    dk_extra, dv, dbeta, dg_extra = _prepare_gdn_wy_backward(
        k=key, v=value, beta=beta, g=gate, matrix=matrix, work=wy_work, **metadata)
    dk.add_(dk_extra)
    dg.add_(dg_extra)
    del dk_extra, dg_extra
    dg = ops.chunk_local_cumsum(dg, chunk_size=64, reverse=True, **metadata)
    if q_rstd is not None:
        dq = ops.l2norm_bwd(query, q_rstd, dq)
        dk = ops.l2norm_bwd(key, k_rstd, dk)
    return dq, dk, dv, dg, dbeta, dh0


def _prepare_gdn_wy_gate_buffers(kernels, k, g, value_heads, is_varlen):
    """Keep gate allocation and optional exponentiation before the KV launch."""
    batch, tokens = k.shape[:2]
    dg, dg_t_contig = None, False
    g_gate, g_t_contig = None, False
    g_k_arg = k
    g_exp_precomp = False
    if g is not None:
        dg, dg_t_contig = kernels.t_npu_buf(batch, tokens, value_heads, dtype=g.dtype, device=k.device)
        g_gate, g_t_contig = kernels.g_npu_arg(g, value_heads)
        g_k_arg = g_gate
        if not is_varlen:
            g_k_arg = torch.exp2(g_gate.float()).to(g_gate.dtype)
            g_exp_precomp = True
    return dg, dg_t_contig, g_gate, g_t_contig, g_k_arg, g_exp_precomp


# FLA's public WY wrapper has no per-call workspace controls; use its release
# launch helpers to retain the dtype/layout contract. The caller transfers
# private dw/du references through work for release after the sole KV consumer.
def _prepare_gdn_wy_backward(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    matrix: torch.Tensor,
    work: list,
    g: torch.Tensor = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run WY backward with bounded workspace and dead dA storage reuse."""
    dw, du = work
    work.clear()
    kernels = _get_gdn_state_kernels()
    wy = kernels.wy
    batch, tokens, heads, key_dim, value_dim, value_heads = *k.shape, v.shape[-1], v.shape[2]
    chunk_size = matrix.shape[-1]
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = wy.prepare_chunk_indices(cu_seqlens, chunk_size)
    num_chunks = (tokens + chunk_size - 1) // chunk_size if cu_seqlens is None else len(chunk_indices)
    key_tile = kernels.bwd_col_tile(
        chunk_size, key_dim, kernels.prepare_bwd_kv_mem_mult, kernels.max_tile_bwd_kv)
    value_tile = kernels.bwd_col_tile(
        chunk_size, value_dim, kernels.prepare_bwd_kv_mem_mult, kernels.max_tile_bwd_kv)
    final_key_tile = kernels.bwd_col_tile(chunk_size, key_dim, kernels.prepare_bwd_k_mem_mult, kernels.max_tile_bwd)
    use_g = g is not None
    is_varlen = cu_seqlens is not None

    dk = k.new_empty(batch, tokens, value_heads, key_dim)
    dv = torch.empty_like(v)
    db, db_t_contig = kernels.t_npu_buf(batch, tokens, value_heads, dtype=beta.dtype, device=k.device)
    beta_arg, beta_t_contig = kernels.beta_npu_arg(beta, value_heads)
    dg, dg_t_contig, g_gate, g_t_contig, g_k_arg, g_exp_precomp = _prepare_gdn_wy_gate_buffers(
        kernels, k, g, value_heads, is_varlen)
    dg_arg = dg if use_g else beta
    da_scratch = torch.empty_like(matrix, dtype=torch.float32)
    da_middle = torch.empty_like(matrix, dtype=torch.float32)
    # The first dot has consumed da_scratch before the second dot overwrites it.
    da_output = da_scratch

    base = {"cu_seqlens": cu_seqlens, "chunk_indices": chunk_indices,
            "T": tokens, "BT": chunk_size, "IS_VARLEN": is_varlen}
    core_base = {"B": batch, **base}
    grid_base = dict(base, **wy.ascend_compile_kwargs())
    task_num = num_chunks * batch * value_heads
    kernels.launch_wy_core_grid(
        wy.prepare_wy_repr_bwd_kv_npu,
        task_num=task_num,
        kernel_kwargs={
            "k": k, "v": v, "beta": beta_arg, "g": g_k_arg, "A": matrix, "dw": dw, "du": du,
            "dk": dk, "dv": dv, "dA_scr": da_scratch, "db": db, "dg": dg_arg,
            "H": heads, "HV": value_heads, "K": key_dim, "V": value_dim,
            "BK": key_tile, "BV": value_tile, "USE_G": use_g,
            "G_T_CONTIG": g_t_contig, "BETA_T_CONTIG": beta_t_contig,
            "DG_T_CONTIG": dg_t_contig, "DB_T_CONTIG": db_t_contig,
            "G_EXP_PRECOMP": g_exp_precomp,
            **core_base,
        },
    )
    # Only KV reads dw/du; same-stream reuse needs no device synchronization.
    del dw, du
    kernels.launch_wy_kernel(
        wy.prepare_wy_repr_bwd_da_mask_dot1_npu, NT=num_chunks, bh_total=batch * value_heads,
        kernel_kwargs={"A": matrix, "dA_scr": da_scratch, "dA_mid": da_middle, "HV": value_heads, **grid_base},
    )
    kernels.launch_wy_kernel(
        wy.prepare_wy_repr_bwd_da_dot2_npu, NT=num_chunks, bh_total=batch * value_heads,
        kernel_kwargs={"A": matrix, "dA_mid": da_middle, "dA_out": da_output, "HV": value_heads, **grid_base},
    )
    # Same-stream allocator reuse is safe after the last enqueued reader.
    del da_middle
    if use_g:
        kernels.launch_wy_kernel(
            wy.prepare_wy_repr_bwd_da_gate_npu, NT=num_chunks, bh_total=batch * value_heads,
            kernel_kwargs={
                "g": g_gate, "dA_out": da_output, "HV": value_heads, "G_T_CONTIG": g_t_contig, **grid_base},
        )
    kernels.launch_wy_core_grid(
        wy.prepare_wy_repr_bwd_finalize_k_npu,
        task_num=task_num,
        kernel_kwargs={
            "k": k, "beta": beta_arg, "dA_out": da_output, "dk": dk, "db": db,
            "H": heads, "HV": value_heads, "K": key_dim, "BK": final_key_tile,
            "BETA_T_CONTIG": beta_t_contig, "DB_T_CONTIG": db_t_contig, **core_base,
        },
    )
    if use_g:
        kernels.launch_wy_kernel(
            wy.prepare_wy_repr_bwd_finalize_a2_dg_npu, NT=num_chunks, bh_total=batch * value_heads,
            kernel_kwargs={
                "k": k, "beta": beta_arg, "dA_out": da_output, "dg": dg_arg,
                "H": heads, "HV": value_heads, "K": key_dim, "BK": final_key_tile,
                "BETA_T_CONTIG": beta_t_contig, "DG_T_CONTIG": dg_t_contig, **grid_base,
            },
        )
    if heads != value_heads:
        dk = dk.view(batch, tokens, heads, value_heads // heads, key_dim).sum(3)
    if db_t_contig:
        db = db.transpose(1, 2).contiguous()
    if use_g and dg_t_contig:
        dg = dg.transpose(1, 2).contiguous()
    return dk, dv, db, dg
