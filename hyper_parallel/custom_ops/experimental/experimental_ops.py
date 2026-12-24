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
"""Experimental custom operator implementations.

Each function is a thin delegation wrapper around ``_platform.custom_ops``,
which routes to the platform-specific Ascend NPU custom C++ kernel.
"""
from typing import Optional, Sequence, Tuple

from hyper_parallel.platform import get_platform

_platform = get_platform()
Tensor = _platform.Tensor

_MAX_INT64 = 9223372036854775807

_Metadata = Optional[Sequence[int]]
_StageOutputs = Tuple[Optional[Tensor], ...]


def npu_dense_lightning_indexer_softmax_lse(
        query_index,
        key_index,
        weights,
        *,
        actual_seq_qlen: Optional[Tensor] = None,
        actual_seq_klen: Optional[Tensor] = None,
        layout: str = 'BSND',
        sparse_mode: int = 3,
        pre_tokens: int = _MAX_INT64,
        next_tokens: int = _MAX_INT64,
) -> Tuple:
    """Compute softmax max/sum indices for Lightning Indexer attention.

    .. warning::
        This is an experimental API that subject to change or deletion.

    Pre-computes the Softmax max and sum values to reduce memory usage.

    The call is routed through the platform ``custom_ops`` layer, which
    delegates to a ``DFunction`` wrapping the Ascend custom C++ kernel.
    DTensor inputs are transparently handled by distributed dispatch.

    Args:
        query_index: Lightning Indexer query input (Q̃). dtype bfloat16/float16.
        key_index: Lightning Indexer key input (K̃). Same dtype as query_index.
        weights: Weight coefficient (W). dtype bfloat16/float16/float32.
        actual_seq_qlen: Cumulative query sequence lengths (int32 Tensor).
        actual_seq_klen: Cumulative key sequence lengths (int32 Tensor).
        layout: Data layout format — 'BSND' (default) or 'TND'.
        sparse_mode: Sparse computation mode; only mode 3 is supported.
        pre_tokens: Preceding token window size for sparse attention (int64).
        next_tokens: Following token window size for sparse attention (int64).

    Returns:
        tuple[Tensor, Tensor]: ``(softmax_max_index, softmax_sum_index)``.
    """
    return _platform.custom_ops.npu_dense_lightning_indexer_softmax_lse(
        query_index, key_index, weights,
        actual_seq_qlen, actual_seq_klen,
        layout, sparse_mode, pre_tokens, next_tokens,
    )


def npu_dense_lightning_indexer_grad_kl_loss(
        query,
        key,
        query_index,
        key_index,
        weights,
        softmax_max,
        softmax_sum,
        softmax_max_index,
        softmax_sum_index,
        scale_value,
        *,
        query_rope=None,
        key_rope=None,
        actual_seq_qlen: Optional[Tensor] = None,
        actual_seq_klen: Optional[Tensor] = None,
        layout: str = 'BSND',
        sparse_mode: int = 3,
        pre_tokens: int = _MAX_INT64,
        next_tokens: int = _MAX_INT64,
) -> Tuple:
    """Compute backward gradients and KL-divergence loss for dense Lightning Indexer.

    .. warning::
        This is an experimental API that subject to change or deletion.

    The call is routed through the platform ``custom_ops`` layer.

    Returns:
        tuple[Tensor, Tensor, Tensor, Tensor]:
            ``(d_query_index, d_key_index, d_weights, loss)``.
    """
    return _platform.custom_ops.npu_dense_lightning_indexer_grad_kl_loss(
        query, key, query_index, key_index, weights,
        softmax_max, softmax_sum, softmax_max_index, softmax_sum_index,
        scale_value,
        query_rope, key_rope,
        actual_seq_qlen, actual_seq_klen,
        layout, sparse_mode,
        pre_tokens, next_tokens,
    )


def npu_sparse_lightning_indexer_grad_kl_loss(
        query,
        key,
        query_index,
        key_index,
        weights,
        sparse_indices,
        softmax_max,
        softmax_sum,
        scale_value,
        *,
        query_rope=None,
        key_rope=None,
        actual_seq_qlen: Optional[Tensor] = None,
        actual_seq_klen: Optional[Tensor] = None,
        layout: str = 'BSND',
        sparse_mode: int = 3,
        pre_tokens: int = _MAX_INT64,
        next_tokens: int = _MAX_INT64,
) -> Tuple:
    """Compute backward gradients and KL-divergence loss for sparse Lightning Indexer.

    .. warning::
        This is an experimental API that subject to change or deletion.

    Returns:
        tuple[Tensor, Tensor, Tensor, Tensor]:
            ``(d_query_index, d_key_index, d_weights, loss)``.
    """
    return _platform.custom_ops.npu_sparse_lightning_indexer_grad_kl_loss(
        query, key, query_index, key_index, weights,
        sparse_indices, softmax_max, softmax_sum, scale_value,
        query_rope, key_rope,
        actual_seq_qlen, actual_seq_klen,
        layout, sparse_mode,
        pre_tokens, next_tokens,
    )


def npu_flash_attention_varlen_v4(
        query,
        key,
        value,
        *,
        atten_mask=None,
        actual_seq_qlen=None,
        actual_seq_kvlen=None,
        scale_value: float = 1.0,
        head_num: int = 1,
        sparse_mode: int = 3,
        pre_tokens: int = _MAX_INT64,
        next_tokens: int = 0,
        inner_precise: int = 0,
        tnd_softmax_out: bool = True,
) -> Tuple:
    """TND varlen FlashAttention through aclnn V4, with TND-ordered softmax statistics.

    .. warning::
        This is an experimental API that subject to change or deletion.

    The one thing V4 adds over the stock varlen FA is ``softmaxOutLayout``. With
    ``tnd_softmax_out=True`` the softmax statistics come out in **TND** order instead of the
    v1 **NTD** order (per document, head-major), so a consumer that wants ``(N, T)`` only has
    to transpose them. That removes the consumer's need to know where its chunk sits in the
    global sequence -- which is what made the statistics silently wrong under any per-block
    wrapper (CP head-tail fold / load balance).

    Set ``tnd_softmax_out=False`` to keep v1's NTD order, e.g. on hardware where V4's
    ``softmaxInLayout`` is unavailable on some Ascend platforms and the caller must keep its
    re-packing path.

    Returns:
        tuple[Tensor, Tensor, Tensor]: ``(softmax_max, softmax_sum, attention_out)``.
    """
    return _platform.custom_ops.npu_flash_attention_varlen_v4(
        query, key, value, atten_mask, actual_seq_qlen, actual_seq_kvlen,
        scale_value, head_num, sparse_mode, pre_tokens, next_tokens, inner_precise,
        tnd_softmax_out,
    )


def npu_mhc_post(x, h_res, h_out, h_post) -> Tuple:
    """MHC post-processing with residual connection.

    .. warning::
        This is an experimental API that subject to change or deletion.

    Returns:
        Tensor: Output tensor with same shape and dtype as x.
    """
    return _platform.custom_ops.npu_mhc_post(x, h_res, h_out, h_post)


def npu_mhc_pre_sinkhorn(
        x,
        phi,
        alpha,
        bias,
        *,
        hc_mult: int = 4,
        num_iters: int = 20,
        hc_eps: float = 1e-6,
        norm_eps: float = 1e-6,
        out_flag: bool = True,
) -> Tuple:
    """MHC pre-processing with Sinkhorn normalization.

    .. warning::
        This is an experimental API that subject to change or deletion.

    Returns:
        tuple: 8 output tensors.
    """
    return _platform.custom_ops.npu_mhc_pre_sinkhorn(
        x, phi, alpha, bias,
        hc_mult, num_iters,
        hc_eps, norm_eps, out_flag,
    )


def npu_mhc_pre_clamp_sinkhorn(
        x,
        phi,
        alpha,
        bias,
        *,
        hc_mult: int = 4,
        num_iters: int = 20,
        hc_eps: float = 1e-6,
        norm_eps: float = 1e-6,
        out_flag: bool = True,
        clamp_min: float = 0.0,
        clamp_max: float = 0.0,
) -> Tuple:
    """MHC pre-processing with clamp and Sinkhorn normalization.

    .. warning::
        This is an experimental API that subject to change or deletion.

    Returns:
        tuple: 9 output tensors.
    """
    return _platform.custom_ops.npu_mhc_pre_clamp_sinkhorn(
        x, phi, alpha, bias,
        hc_mult, num_iters,
        hc_eps, norm_eps, out_flag,
        clamp_min, clamp_max,
    )


def npu_mhc_pre_cmhc(
        x: Tensor,
        phi: Tensor,
        alpha: Tensor,
        bias: Tensor,
        perm_mats: Tensor,
        *,
        gamma: Optional[Tensor] = None,
        hc_eps: float = 1e-6,
        norm_eps: float = 1e-6,
) -> Tuple[Tensor, ...]:
    """MHC pre-processing with CMHC permutation-softmax blend (fused).

    Uses the fused aclnnMhcPreCmhc kernel: softmax over n! permutations plus
    einsum with gamma-blended permutation matrices yields a doubly-stochastic
    h_res. ``gamma`` is optional: None passes through as nullptr to aclnn
    (gammaOptional); the kernel applies ``(void)gamma`` (equivalent to gamma=1).

    .. warning::
        This is an experimental API that subject to change or deletion.

    Returns:
        tuple: 7 output tensors (hin, h_post, h_res, inv_rms, h_mix, h_pre, coeff).
    """
    return _platform.custom_ops.npu_mhc_pre_cmhc(
        x, phi, alpha, bias, perm_mats, gamma, hc_eps, norm_eps)


def npu_situ_glu(
        x: Tensor,
        *,
        dim: int = -1,
        beta: float = 4.0,
        linear_beta: float = 25.0,
) -> Tensor:
    """SiTU-GLU fused activation (Kimi K3 default beta/linear_beta).

    Splits x into gate (front) and up (back) halves along ``dim``, then
    computes ``beta * tanh(g/beta) * sigmoid(g)`` on the gate and
    ``linear_beta * tanh(u/linear_beta)`` on the up (skipped when
    ``linear_beta <= 0``), and multiplies them. The kernel casts to float32
    internally and casts back to ``x``'s dtype. ``activate_left`` is pinned
    to True to match the mindformers SiTUGLU Cell's ``chunk(x, 2, dim)``
    gate=front semantics and is not exposed.

    .. warning::
        This is an experimental API that subject to change or deletion.

    Args:
        x (Tensor): Input tensor. dtype float32/float16/bfloat16. Must be
            contiguous; the ``dim`` axis must be even.
        dim (int): Axis to split gate/up halves. Range
            ``[-x.dim(), x.dim()-1]``. Default: ``-1``.
        beta (float): Gate-branch soft-cap. Default: ``4.0`` (Kimi K3).
        linear_beta (float): Up-branch soft-cap. Default: ``25.0`` (Kimi K3).

    Returns:
        Tensor: ``y``, same dtype as ``x``; the ``dim`` axis is halved.
    """
    return _platform.custom_ops.npu_situ_glu(x, dim, beta, linear_beta, True)


def npu_lightning_indexer(
        query,
        key,
        weights,
        sparse_count: int,
        *,
        cu_seq_lens_q: Optional[Tensor] = None,
        cu_seq_lens_k: Optional[Tensor] = None,
        cmp_residual_k: Optional[Tensor] = None,
        block_table: Optional[Tensor] = None,
        layout: str = 'BSND',
        sparse_mode: int = 0,
        cmp_ratio: int = 1,
        return_value: bool = False,
) -> Tuple:
    """Sparse attention preprocessing — select top-K key tokens per query token.

    .. warning::
        This is an experimental API that subject to change or deletion.

    Aligned with the ``lightning_indexer`` benchmark signature: positional
    ``(query, key, weights, sparse_count)`` (``sparse_count`` is benchmark
    ``topk``); the two ``layout_q`` / ``layout_k`` parameters are merged into a
    single ``layout``. The underlying kernel handles all ``cmp_ratio`` values
    (1 / 4 / 128) directly.

    The remaining benchmark kwargs (``seqused_q`` / ``seqused_k`` /
    ``output_idx_offset`` / ``metadata`` / ``max_seqlen_q``) are not yet exposed
    by this external API and are pinned to ``None`` / ``-1`` inside the DFunction.

    Args:
        query: Lightning Indexer query input (Q_index). Must be contiguous.
            layout='BSND': shape ``(B, S1, N1, D)``; layout='TND': ``(T1, N1, D)``.
            dtype bfloat16/float16.
        key: Lightning Indexer key input (K_index). Must be contiguous.
            Same dtype as query.
        weights: Weight coefficient (W). shape ``(B, S1, N1)``. Same dtype as query.
        sparse_count: Number of top-K key tokens to retain (benchmark ``topk``).
        cu_seq_lens_q: Cumulative query sequence lengths (int32); None for BSND.
        cu_seq_lens_k: Cumulative key sequence lengths (int32); None for BSND.
        cmp_residual_k: Per-batch compression residual (original_k_len % cmp_ratio),
            int32. Affects the valid compressed-key range when ``cmp_ratio != 1``.
        block_table: Block table for PageAttention (optional).
        layout: Data layout — 'BSND' (default) or 'TND'. Used for both Q and K.
        sparse_mode: Sparse mask mode (benchmark ``mask_mode``); 0 = defaultMask.
        cmp_ratio: Key compression ratio (1 / 4 / 128).
        return_value: Whether to also output sparse_values (benchmark ``return_value``).

    Returns:
        tuple[Tensor, Tensor]: ``(sparse_indices, sparse_values)``.
    """
    return _platform.custom_ops.npu_lightning_indexer(
        query, key, weights, sparse_count,
        cu_seq_lens_q, cu_seq_lens_k, cmp_residual_k, block_table,
        layout, sparse_mode, cmp_ratio, return_value,
    )


def npu_lightning_indexer_enhance(
        query,
        key,
        weights,
        *,
        actual_seq_lengths_query: Optional[Tensor] = None,
        actual_seq_lengths_key: Optional[Tensor] = None,
        block_table: Optional[Tensor] = None,
        layout_query: str = 'BSND',
        layout_key: str = 'BSND',
        sparse_count: int = 2048,
        sparse_mode: int = 3,
        pre_tokens: int = _MAX_INT64,
        next_tokens: int = _MAX_INT64,
        return_value: bool = False,
        sparse_block_size: int = 1,
        sparse_block_mode: int = 0,
) -> Tuple:
    """Sparse attention preprocessing via the enhanced top-K kernel.

    .. warning::
        This is an experimental API that subject to change or deletion.

    Mirrors the MindSpore built-in ``ops.lightning_indexer`` call convention (so the CP fold
    wrapper can drive it block by block) and adds the two attributes of the enhanced kernel.
    The DSA training path keeps ``return_value=False``: the Cube-fills-Vector fast template
    requires it, and the kernel then casts ``weights`` to fp32 on its own.

    Args:
        query: Indexer query, ``(B, S1, N1, D)`` for BSND or ``(T1, N1, D)`` for TND.
            bfloat16/float16, contiguous.
        key: Indexer key, ``(B, S2, N2, D)`` / ``(T2, N2, D)`` / PA ``(blocks, block, N2, D)``.
        weights: Weight coefficient, ``(B, S1, N1)`` or ``(T, N1)``.
        actual_seq_lengths_query: Cumulative query lengths (int32); None for BSND.
        actual_seq_lengths_key: Cumulative key lengths (int32); None for BSND.
        block_table: PageAttention block table (int32); None outside PA.
        layout_query: 'BSND' or 'TND'.
        layout_key: 'BSND', 'TND' or 'PA_BSND'. Must be passed explicitly: unlike the old
            op, the kernel's own default is 'PA_BSND'.
        sparse_count: Number of top-K tokens to retain.
        sparse_mode: 0 (defaultMask) or 3 (rightDownCausal); 3 is required by the fast template.
        pre_tokens: Sparse window left bound; only INT64_MAX is supported.
        next_tokens: Sparse window right bound; only INT64_MAX is supported.
        return_value: Whether to also produce ``sparse_values``. Must stay False to hit the
            Cube-fills-Vector template.
        sparse_block_size: Token-wise sparsity when 1 (the only value the old backward op accepts).
        sparse_block_mode: Importance-score rule; only 0 is supported.

    Returns:
        tuple[Tensor, Tensor]: ``(sparse_indices, sparse_values)``. ``sparse_values`` is not
        written when ``return_value`` is false and must not be consumed.
    """
    return _platform.custom_ops.npu_lightning_indexer_enhance(
        query, key, weights,
        actual_seq_lengths_query, actual_seq_lengths_key, block_table,
        layout_query, layout_key,
        sparse_count, sparse_mode, pre_tokens, next_tokens,
        return_value,
        sparse_block_size=sparse_block_size,
        sparse_block_mode=sparse_block_mode,
    )


def npu_sparse_flash_mla(
        query,
        *,
        ori_kv: Optional[Tensor] = None,
        cmp_kv: Optional[Tensor] = None,
        cmp_sparse_indices: Optional[Tensor] = None,
        cu_seq_lens_q: Optional[Tensor] = None,
        cu_seq_lens_ori_kv: Optional[Tensor] = None,
        cu_seq_lens_cmp_kv: Optional[Tensor] = None,
        seqused_q: Optional[Tensor] = None,
        seqused_ori_kv: Optional[Tensor] = None,
        seqused_cmp_kv: Optional[Tensor] = None,
        cmp_residual_kv: Optional[Tensor] = None,
        sinks: Optional[Tensor] = None,
        softmax_scale: float = 1.0,
        cmp_ratio: int = 1,
        ori_mask_mode: int = 4,
        cmp_mask_mode: int = 3,
        ori_win_left: int = 127,
        ori_win_right: int = 0,
        layout: str = 'BSND',
        return_softmax_lse: bool = False,
):
    """MLA sparse attention (SparseFlashMla).

    .. warning::
        This is an experimental API that subject to change or deletion.

    Computes:  O = softmax(Q @ K̃^T · scale) @ Ṽ  where K̃ = Ṽ is derived from
    ``ori_kv``, ``cmp_kv`` and associated sparse indices.

    The single ``layout`` argument applies to both Q and KV (the DFunction
    splits it into ``layout_q`` / ``layout_kv`` when calling the kernel).  Only
    ``query`` is positional.

    Args:
        query: Query tensor.  shape ``(B, S1, N1, D)``, layout BSND.
            Must be contiguous.  dtype bfloat16/float16.
        ori_kv: Original KV tensor.  shape ``(B, S2, 1, D)``.  None when absent (band mode).
        cmp_kv: Compressed KV tensor.  shape ``(B, S_cmp, 1, D)``,
            where ``S_cmp = ceil(S2 / cmp_ratio)``.  None when absent.
        cmp_sparse_indices: Sparse indices for cmp_kv.
            shape ``(B, S1, 1, K)``, dtype int32.  None when cmp_ratio != 4.
        cu_seq_lens_q: Cumulative query sequence lengths (int32); required for TND.
        cu_seq_lens_ori_kv: Cumulative ori_kv sequence lengths (int32); for TND.
        cu_seq_lens_cmp_kv: Cumulative cmp_kv sequence lengths (int32); for TND.
        seqused_q: Used query sequence lengths (int32); None when absent. For BSND it
            marks the valid query rows per batch (truncation participates); for TND the
            query range is governed by cu_seq_lens_q so this is inert.
        seqused_ori_kv: Used ori_kv sequence lengths (int32); None when absent.
        seqused_cmp_kv: Used cmp_kv sequence lengths (int32); None when absent.
        cmp_residual_kv: Per-batch ori_kv-vs-cmp_ratio residual
            (``ori_len % cmp_ratio``), int32.
        sinks: Attention-sink tensor.  shape ``(N1,)``, dtype float32.
        softmax_scale: Softmax scaling factor (benchmark default 1.0).
        cmp_ratio: KV compression ratio (benchmark default 1).
        ori_mask_mode: Mask mode for q×ori_kv (benchmark default 4 = band).
        cmp_mask_mode: Mask mode for q×cmp_kv (benchmark default 3 = rightDownCausal).
        ori_win_left: Band-mask left window (benchmark default 127).
        ori_win_right: Band-mask right window (benchmark default 0).
        layout: Data layout for Q and KV — 'BSND' (default) or 'TND'.
        return_softmax_lse: Whether to also return softmax LSE.

    Returns:
        If ``return_softmax_lse=False``: Tensor ``attention_out``,
            shape ``(B, S1, N1, D)``.
        If ``return_softmax_lse=True``:
            tuple[Tensor, Tensor] ``(attention_out, softmax_lse)``.
    """
    result = _platform.custom_ops.npu_sparse_flash_mla(
        query, ori_kv, cmp_kv,
        cu_seq_lens_q, cu_seq_lens_ori_kv, cu_seq_lens_cmp_kv,
        None, cmp_sparse_indices, sinks,
        softmax_scale, cmp_ratio,
        ori_mask_mode, cmp_mask_mode,
        ori_win_left, ori_win_right,
        layout, layout,
        cmp_residual_kv, seqused_ori_kv, seqused_cmp_kv, seqused_q,
    )
    return result if return_softmax_lse else result[0]


def npu_sparse_flash_mla_grad(
        query,
        dout,
        attn_out,
        softmax_lse,
        *,
        ori_kv: Optional[Tensor] = None,
        cmp_kv: Optional[Tensor] = None,
        ori_sparse_indices: Optional[Tensor] = None,
        cmp_sparse_indices: Optional[Tensor] = None,
        cu_seq_lens_q: Optional[Tensor] = None,
        cu_seq_lens_ori_kv: Optional[Tensor] = None,
        cu_seq_lens_cmp_kv: Optional[Tensor] = None,
        seqused_q: Optional[Tensor] = None,
        seqused_ori_kv: Optional[Tensor] = None,
        seqused_cmp_kv: Optional[Tensor] = None,
        cmp_residual_kv: Optional[Tensor] = None,
        ori_topk_length: Optional[Tensor] = None,
        cmp_topk_length: Optional[Tensor] = None,
        sinks: Optional[Tensor] = None,
        softmax_scale: float = 1.0,
        cmp_ratio: int = 1,
        ori_mask_mode: int = 4,
        cmp_mask_mode: int = 3,
        ori_win_left: int = 127,
        ori_win_right: int = 0,
        layout: str = 'BSND',
) -> Tuple:
    """MLA sparse-attention backward (SparseFlashMlaGrad), full 6-output form.

    .. warning::
        This is an experimental API that subject to change or deletion.

    Exposes the raw grad kernel so a network-defined custom backward can obtain
    the ``softmax_l1_norm`` outputs (the main-attention target distribution
    ``p``) alongside the input gradients, then feed ``p`` straight into
    :func:`npu_sparse_lightning_indexer_kl_loss_grad` within the same backward.
    Call this from inside your own autograd function's ``backward`` — it does not
    build an autograd graph itself.

    ``metadata`` is not exposed: the grad kernel asserts it is nullptr and
    re-derives its own tiling internally.

    Args:
        query: Query tensor used in the forward.  dtype bfloat16/float16.
        dout: Gradient of the attention output (``grad_attention_out``).
        attn_out: Attention output from the forward.
        softmax_lse: Softmax log-sum-exp from the forward.
        ori_kv: Original KV tensor; None when absent (band mode).
        cmp_kv: Compressed KV tensor; None when absent.
        ori_sparse_indices: Sparse indices for ori_kv; None = band mode.  Its
            shape drives ``ori_softmax_l1_norm``.
        cmp_sparse_indices: Sparse indices for cmp_kv (int32); None when
            cmp_ratio != 4.  Its shape drives ``cmp_softmax_l1_norm``.
        cu_seq_lens_q: Cumulative query seq lengths (int32); None for BSND.
        cu_seq_lens_ori_kv: Cumulative ori_kv seq lengths (int32); for TND.
        cu_seq_lens_cmp_kv: Cumulative cmp_kv seq lengths (int32); for TND.
        seqused_q: Used query seq lengths (int32); None when absent.
        seqused_ori_kv: Used ori_kv seq lengths (int32); None when absent.
        seqused_cmp_kv: Used cmp_kv seq lengths (int32); None when absent.
        cmp_residual_kv: Per-batch ori_kv-vs-cmp_ratio residual (int32);
            required for CFA/SCFA (cmp_ratio != 1) with cmp_mask_mode=3.
        ori_topk_length: Optional ori top-k length; None when absent.
        cmp_topk_length: Optional cmp top-k length; None when absent.
        sinks: Attention-sink tensor (float32); None when absent.
        softmax_scale: Softmax scaling factor (must match the forward).
        cmp_ratio: KV compression ratio (must match the forward).
        ori_mask_mode: Mask mode for q×ori_kv (default 4 = band).
        cmp_mask_mode: Mask mode for q×cmp_kv (default 3 = rightDownCausal).
        ori_win_left: Band-mask left window (default 127).
        ori_win_right: Band-mask right window (default 0).
        layout: Data layout for Q and KV — 'BSND' (default) or 'TND'.

    Returns:
        tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
            ``(d_query, d_ori_kv, d_cmp_kv, d_sinks, ori_softmax_l1_norm,
            cmp_softmax_l1_norm)``.  ``ori/cmp_softmax_l1_norm`` are float32 and
            share the shape of ``ori/cmp_sparse_indices``; each is the
            ``reduceG(softmax)/G`` main-attention distribution over the selected
            tokens.  Absent branches yield empty tensors.
    """
    return _platform.custom_ops.npu_sparse_flash_mla_grad(
        query, dout, attn_out, softmax_lse,
        ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
        cu_seq_lens_q, cu_seq_lens_ori_kv, cu_seq_lens_cmp_kv,
        seqused_q, seqused_ori_kv, seqused_cmp_kv,
        cmp_residual_kv, ori_topk_length, cmp_topk_length,
        sinks, None,  # metadata=None → grad kernel self-derives its own tiling
        softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode,
        ori_win_left, ori_win_right, layout, layout,
    )


def npu_index_pool_dense_kl_loss_grad(
    query: Tensor, key: Tensor, weights: Tensor, teacher_query: Tensor, teacher_key: Tensor,
    softmax_max: Tensor, softmax_sum: Tensor, *, pool_size: int, scale: float,
    documents: Sequence[int] = (), query_block: int = 16, pool_block: int = 512,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute the sum of pooled KL and its three Indexer gradients on a local rank.

    Args:
        query: Local Indexer queries in BSND or packed TND layout, with 8 to 64 heads aligned to 8.
        key: Complete pooled Indexer keys in the corresponding layout, with one key head.
        weights: Scaled per-head Indexer score weights, shaped as query without the last axis.
        teacher_query: Local main-Attention queries in the corresponding layout.
        teacher_key: Main-Attention key prefix before pooling, with one head or the same head count as teacher_query.
        softmax_max: Main-Attention maxima in [B, H, Q, 1] or [H, Q, 1] order.
        softmax_sum: Main-Attention shifted exponential sums in the same order.
        pool_size: Number of raw tokens per complete pool.
        scale: Main-Attention softmax scale.
        documents: Flattened (raw key start, raw key end, local query end) spans for TND.
            The local queries are the suffix of the raw key prefix. BSND uses an empty sequence.
        query_block: Maximum local query rows per block.
        pool_block: Maximum candidate pools per block, up to 2048.

    Returns:
        FP32 (loss sum, d_query, d_pooled_key, d_weights).
    """
    return _platform.custom_ops.npu_index_pool_dense_kl_loss_grad(
        query, key, weights, teacher_query, teacher_key, softmax_max, softmax_sum,
        documents, pool_size, scale, query_block, pool_block,
    )


def npu_pool_key_indexer(query: Tensor, key: Tensor, weights: Tensor, tail_count: int,
                         topk: int, pool_size: int) -> Tensor:
    """Run local BF16/FP16 BSND PoolKeyIndexer V2 with a uniform per-batch tail count."""
    return _platform.custom_ops.npu_pool_key_indexer(query, key, weights, tail_count, topk, pool_size)


def npu_sparse_lightning_indexer_kl_loss_grad(
        query,
        key,
        weights,
        sparse_indices,
        attn_softmax_l1_norm,
        *,
        cu_seq_lens_q: Optional[Tensor] = None,
        cu_seq_lens_k: Optional[Tensor] = None,
        seqused_q: Optional[Tensor] = None,
        seqused_k: Optional[Tensor] = None,
        cmp_residual_k: Optional[Tensor] = None,
        layout: str = 'BSND',
        mask_mode: int = 3,
        cmp_ratio: int = 1,
) -> Tuple:
    """Compute backward gradients for sparse Lightning Indexer KL loss.

    .. warning::
        This is an experimental API that subject to change or deletion.

    The main-attention target distribution is supplied directly via
    ``attn_softmax_l1_norm`` (e.g. the ``softmax_l1_norm`` output of
    :func:`npu_sparse_flash_mla_grad`); the kernel neither recomputes the main
    attention nor outputs a loss, and returns the indexer-branch softmax as
    ``softmax_out``.

    Args:
        query: Lightning Indexer query input (q̃). Must be contiguous.
            layout='BSND': shape ``(B, S1, N_qi, D_qi)``;
            layout='TND': shape ``(T1, N_qi, D_qi)``. dtype bfloat16/float16.
        key: Lightning Indexer key input (k̃). Must be contiguous.
            layout='BSND': shape ``(B, S2, N_ki, D_ki)``;
            layout='TND': shape ``(T2, N_ki, D_ki)``. dtype bfloat16/float16.
        weights: Weight coefficient (W). Same dtype as query.
        sparse_indices: Sorted token indices. shape ``(B, S1, 1, K)``, dtype int32.
        attn_softmax_l1_norm: Main-attention target distribution p (float32),
            pre-computed by the main-attention branch (e.g. the
            ``softmax_l1_norm`` output of ``npu_sparse_flash_mla`` backward).
        cu_seq_lens_q: Cumulative query sequence lengths. shape ``(B+1,)``,
            dtype int32; None for BSND layout.
        cu_seq_lens_k: Cumulative key sequence lengths. shape ``(B+1,)``,
            dtype int32; None for BSND layout.
        seqused_q: Used query sequence lengths; None when absent.
        seqused_k: Used key sequence lengths; None when absent.
        cmp_residual_k: Optional compressed-KV residual.
        layout: Data layout format — 'TND' (default) or 'BSND'.
        mask_mode: Sparse mask mode (only 3 supported).
        cmp_ratio: KV compression ratio.

    Returns:
        tuple[Tensor, Tensor, Tensor, Tensor]:
            ``(d_query, d_key, d_weights, softmax_out)``.
    """
    return _platform.custom_ops.npu_sparse_lightning_indexer_kl_loss_grad(
        query, key, weights, sparse_indices, attn_softmax_l1_norm,
        cu_seq_lens_q, cu_seq_lens_k, seqused_q, seqused_k, cmp_residual_k,
        layout, mask_mode, cmp_ratio,
    )


def npu_chunk_kda(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        scale: float,
        chunk_size: int = 64,
        *,
        layout: str = "BNSD",
        output_final_state: bool = False,
        safe_gate: bool = False,
        lower_bound: float = -5.0,
        use_gate_in_kernel: bool = True,
        a_log: Tensor = None,
        dt_bias: Tensor = None,
        cu_seqlens: _Metadata = None,
        chunk_indices: _Metadata = None,
        initial_state: Tensor = None,
        disable_recompute: bool = True,
        state_v_first: bool = False,
        epsilon: float = 1e-6,
        use_qk_l2norm_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        use_exp2: bool = True,
):
    """Run differentiable dense or packed Chunk KDA.

    ``cu_seqlens`` and ``chunk_indices`` are optional host integer sequences,
    passed directly to the operator without Tensor-to-host conversion.
    Returns ``(attn_out, final_state)``; ``final_state`` is ``None`` unless
    ``output_final_state=True``. MindSpore automatically invokes the paired
    backward path when gradients are requested. The FLA master backward
    path requires BF16 q/k/v with 128-wide key/value dimensions,
    ``chunk_size=64``, ``use_gate_in_kernel=True``, and ``use_exp2=True``.
    Safe raw gates use the explicit stage chain, including ordinary training.
    State/recompute training currently requires ``safe_gate=True`` and the
    six local forward/backward stage APIs. That path differentiates both boundary states
    and canonicalizes V-first states internally to K-first.
    ``use_qk_l2norm_in_kernel`` and ``use_beta_sigmoid_in_kernel`` select the
    optional FwdV2 saved values consumed by backward.

    BF16 state relays can amplify cancellation in terminal-state-only losses;
    one strong-decay reference case currently exceeds the 4% gradient error
    target. State-gradient accuracy is not fully validated for that regime.
    """
    return _platform.custom_ops.npu_chunk_kda(
        q, k, v, g, beta, scale, chunk_size, layout, output_final_state,
        safe_gate, lower_bound, use_gate_in_kernel, a_log, dt_bias,
        cu_seqlens, chunk_indices, epsilon, use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel, allow_neg_eigval, use_exp2,
        initial_state, disable_recompute, state_v_first,
    )


def npu_chunk_kda_fwd_prepare(
        q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, scale: float,
        chunk_size: int = 64, *, layout: str = "BNSD",
        a_log: Optional[Tensor] = None, dt_bias: Optional[Tensor] = None,
        cu_seqlens: _Metadata = None, chunk_indices: _Metadata = None,
        epsilon: float = 1e-6, use_qk_l2norm_in_kernel: bool = False, use_gate_in_kernel: bool = False,
        use_beta_sigmoid_in_kernel: bool = False, allow_neg_eigval: bool = False,
        safe_gate: bool = False, lower_bound: float = -5.0, use_exp2: bool = True,
        backward_mode: str = "save") -> _StageOutputs:
    """Return head-major caches from local inputs in ``layout``.

    Output order is ``gk, Aqk, Akk, w, u, qg, kg, qg_scaled, q_hat, k_hat,
    q_rstd, k_rstd, beta_eff``. Optional output slots and supported flags
    follow the paired FLA-NPU stage ACLNN ABI.
    ``cu_seqlens`` and ``chunk_indices`` must be host integer sequences or ``None``.
    """
    return _platform.custom_ops.npu_chunk_kda_fwd_prepare(
        q, k, v, g, beta, scale, chunk_size, layout, a_log, dt_bias,
        cu_seqlens, chunk_indices, epsilon, use_qk_l2norm_in_kernel,
        use_gate_in_kernel, use_beta_sigmoid_in_kernel, allow_neg_eigval,
        safe_gate, lower_bound, use_exp2, backward_mode,
    )


def npu_chunk_kda_pre_process_fwd(
        k: Tensor, w: Tensor, u: Tensor, *, gk: Tensor, cu_seqlens: _Metadata = None,
        chunk_size: int = 64) -> Tuple[Tensor]:
    """Return the local FP32 forward state summary ``(summary,)``.

    With ``cu_seqlens=None``, inputs use dense ``[B, H, T, D]`` layout and
    each batch entry produces one summary. HP packs the sequences and supplies
    boundaries ``[0, T, ..., B*T]`` to FLA. Explicit boundaries apply to packed
    ``[1, H, T, D]`` inputs and are passed through unchanged.
    """
    return _platform.custom_ops.npu_chunk_kda_pre_process_fwd(
        k, w, u, gk, cu_seqlens, chunk_size,
    )


def npu_chunk_kda_fwd_h(
        k: Tensor, w: Tensor, u: Tensor, *, gk: Tensor, initial_state: Optional[Tensor] = None,
        output_final_state: bool = False, chunk_size: int = 64, cu_seqlens: _Metadata = None,
        chunk_indices: _Metadata = None, use_exp2: bool = True,
        state_v_first: bool = False) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """Propagate local chunk states from the caller-supplied boundary state."""
    return _platform.custom_ops.npu_chunk_kda_fwd_h(
        k, w, u, gk, initial_state, output_final_state, chunk_size,
        cu_seqlens, chunk_indices, use_exp2, state_v_first,
    )


def npu_chunk_kda_fwd_finalize(
        qg_scaled: Tensor, aqk: Tensor, v_new: Tensor, h: Tensor, *, output_layout: str = "BSND",
        state_v_first: bool = False, cu_seqlens: _Metadata = None, chunk_indices: _Metadata = None) -> Tensor:
    """Compute local attention output from forward caches and state relays."""
    return _platform.custom_ops.npu_chunk_kda_fwd_finalize(
        qg_scaled, aqk, v_new, h, output_layout, state_v_first,
        cu_seqlens, chunk_indices,
    )


def npu_chunk_kda_bwd_prepare(
        aqk: Tensor, v_new: Tensor, d_o: Tensor, h: Tensor, *, scale: float, layout: str = "BNSD",
        chunk_size: int = 64, state_v_first: bool = False, cu_seqlens: _Metadata = None,
        chunk_indices: _Metadata = None) -> Tuple[Tensor, Tensor, Tensor]:
    """Prepare local block gradients ``(dAqk, dv_local, dq_raw)``."""
    return _platform.custom_ops.npu_chunk_kda_bwd_prepare(
        aqk, v_new, d_o, h, scale, layout, chunk_size,
        state_v_first, cu_seqlens, chunk_indices,
    )


def npu_chunk_kda_pre_process_bwd(
        q: Tensor, k: Tensor, w: Tensor, d_o: Tensor, dv: Tensor, scale: float,
        chunk_size: int = 64, *, gk: Tensor, cu_seqlens: _Metadata = None) -> Tensor:
    """Build the local FP32 backward state summary for the caller's reverse scan.

    HP casts ``gk`` to the q/k dtype for this stage without modifying the
    caller's original gate cache.
    """
    return _platform.custom_ops.npu_chunk_kda_pre_process_bwd(
        q, k, w, d_o, dv, scale, chunk_size, gk, cu_seqlens,
    )


def npu_chunk_kda_bwd_dhu(
        q: Tensor, k: Tensor, w: Tensor, d_o: Tensor, dv: Tensor, scale: float,
        chunk_size: int = 64, *, gk: Tensor, h0: Optional[Tensor] = None,
        dht: Optional[Tensor] = None, cu_seqlens: _Metadata = None, chunk_indices: _Metadata = None,
        use_exp2: bool = True, state_v_first: bool = False) -> Tuple[Tensor, Optional[Tensor], Tensor]:
    """Propagate state gradients and return ``(dh, dh0, dv_scan)``."""
    return _platform.custom_ops.npu_chunk_kda_bwd_dhu(
        q, k, w, d_o, dv, scale, chunk_size, gk, h0, dht,
        cu_seqlens, chunk_indices, use_exp2, state_v_first,
    )


def npu_chunk_kda_bwd_finalize(
        q: Tensor, k: Tensor, v: Tensor, gk: Tensor, raw_g: Tensor, beta: Tensor,
        a_log: Tensor, dt_bias: Tensor, akk: Tensor, v_new: Tensor, h: Tensor, dh: Tensor,
        dv_scan: Tensor, d_aqk: Tensor, dq_raw: Tensor, *, scale: float, lower_bound: float = -5.0,
        chunk_size: int = 64, safe_gate: bool = True, use_gate_in_kernel: bool = True, use_exp2: bool = True,
        state_v_first: bool = False, q_rstd: Optional[Tensor] = None, k_rstd: Optional[Tensor] = None,
        cu_seqlens: _Metadata = None, chunk_indices: _Metadata = None,
        use_beta_sigmoid_in_kernel: bool = False, allow_neg_eigval: bool = False,
        output_layout: str = "BNSD") -> _StageOutputs:
    """Finalize local input and parameter gradients in ``output_layout``."""
    return _platform.custom_ops.npu_chunk_kda_bwd_finalize(
        q, k, v, gk, raw_g, beta, a_log, dt_bias, akk, v_new, h, dh,
        dv_scan, d_aqk, dq_raw, scale, lower_bound, chunk_size,
        safe_gate, use_gate_in_kernel, use_exp2, state_v_first, q_rstd,
        k_rstd, cu_seqlens, chunk_indices, use_beta_sigmoid_in_kernel,
        allow_neg_eigval, output_layout,
    )


def npu_chunk_kda_merge_fwd_bwd(
        state: Tensor, summaries: Tensor, pre_or_post_num_ranks: int, rank: int, *, forward: bool = True,
        state_v_first: bool = False) -> Tensor:
    """Merge summaries already gathered by the caller into the local state buffer."""
    return _platform.custom_ops.npu_chunk_kda_merge_fwd_bwd(
        state, summaries, pre_or_post_num_ranks, rank, forward, state_v_first,
    )
