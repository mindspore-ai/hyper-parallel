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
"""MindSpore custom kernel implementations and DFunction wrappers."""
import importlib
import os
import sys
from threading import Lock
from typing import Any, NamedTuple, Optional, Tuple

import mindspore as ms # pylint: disable=C0415

from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.shard.dfunction import DFunction


_CC_DIR = os.path.dirname(os.path.abspath(__file__))
_MS_EXTENSION_NAME = "hyper_parallel_custom_ops_ms"
_BUILD_LIB = os.path.join(_CC_DIR, "build", "lib")
#: Default ``pre_tokens`` / ``next_tokens`` of the lightning-indexer family (no window limit).
_MAX_INT64 = 9223372036854775807

if _BUILD_LIB not in sys.path:
    sys.path.insert(0, _BUILD_LIB)

_CUSTOM_OP_SOURCES = [
    os.path.join(_CC_DIR, "module.cc"),
    os.path.join(_CC_DIR, "dense_lightning_indexer_grad_kl_loss.cc"),
    os.path.join(_CC_DIR, "dense_lightning_indexer_softmax_lse.cc"),
    os.path.join(_CC_DIR, "sparse_lightning_indexer_grad_kl_loss.cc"),
    os.path.join(_CC_DIR, "mhc_post.cc"),
    os.path.join(_CC_DIR, "mhc_post_backward.cc"),
    os.path.join(_CC_DIR, "mhc_pre_sinkhorn.cc"),
    os.path.join(_CC_DIR, "mhc_pre_sinkhorn_backward.cc"),
    os.path.join(_CC_DIR, "mhc_pre_clamp_sinkhorn.cc"),
    os.path.join(_CC_DIR, "mhc_pre_clamp_sinkhorn_backward.cc"),
    os.path.join(_CC_DIR, "mhc_pre_cmhc.cc"),
    os.path.join(_CC_DIR, "mhc_pre_cmhc_backward.cc"),
    os.path.join(_CC_DIR, "situ_glu.cc"),
    os.path.join(_CC_DIR, "situ_glu_grad.cc"),
    os.path.join(_CC_DIR, "lightning_indexer_v2.cc"),
    os.path.join(_CC_DIR, "pool_key_indexer.cc"),
    os.path.join(_CC_DIR, "index_pool_dense_kl_loss_grad.cc"),
    os.path.join(_CC_DIR, "index_pool_sparse_teacher.cc"),
    os.path.join(_CC_DIR, "flash_attention_varlen_v4.cc"),
    os.path.join(_CC_DIR, "sparse_flash_mla.cc"),
    os.path.join(_CC_DIR, "sparse_flash_mla_grad.cc"),
    os.path.join(_CC_DIR, "sparse_lightning_indexer_kl_loss_grad.cc"),
    os.path.join(_CC_DIR, "chunk_kda_fwd.cc"),
    os.path.join(_CC_DIR, "chunk_kda_bwd.cc"),
    os.path.join(_CC_DIR, "chunk_kda_stages.cc"),
]

_ENHANCE_INDEXER_SOURCE = os.path.join(_CC_DIR, "lightning_indexer_enhance.cc")
_ENHANCE_ACLNN_HEADER = "aclnn_lightning_indexer_enhance.h"


def _ascend_roots():
    """Candidate ``ASCEND_HOME`` roots, most specific first."""
    roots = [os.environ.get("ASCEND_HOME_PATH", ""), "/usr/local/Ascend/ascend-toolkit/latest"]
    return [root for root in roots if root and os.path.isdir(root)]


def _opp_roots():
    """Candidate ``opp`` roots, honoring a custom ``--install-path`` via ``ASCEND_OPP_PATH``."""
    roots = []
    opp_path = os.environ.get("ASCEND_OPP_PATH", "")
    if opp_path and os.path.isdir(opp_path):
        roots.append(opp_path)
    roots += [os.path.join(root, "opp") for root in _ascend_roots()]
    return [root for root in roots if os.path.isdir(root)]


def aclnn_include_dirs():
    """Include directories that may hold both official and custom-package aclnn headers.

    Custom packages install flat into ``opp/vendors/<vendor>/op_api/include`` (no ``aclnnop``
    sub-directory), while built-in installs use ``.../op_api/include/aclnnop``; ``include``
    itself covers the toolkit-wide layout.
    """
    dirs = []
    for opp_root in _opp_roots():
        vendors = os.path.join(opp_root, "vendors")
        if not os.path.isdir(vendors):
            continue
        for vendor in sorted(os.listdir(vendors)):
            include_dir = os.path.join(vendors, vendor, "op_api", "include")
            if os.path.isdir(include_dir):
                dirs.append(include_dir)
    dirs += [os.path.join(root, "include") for root in _ascend_roots()]
    return dirs


def _vendor_aclnn_include_dirs():
    """Custom-package aclnn include directories only (what the JIT build must be told about)."""
    toolkit_dirs = {os.path.join(root, "include") for root in _ascend_roots()}
    return [include_dir for include_dir in aclnn_include_dirs() if include_dir not in toolkit_dirs]


def _enhance_header_candidates():
    """Every path ``aclnn_lightning_indexer_enhance.h`` may occupy on this host."""
    for include_dir in aclnn_include_dirs():
        yield os.path.join(include_dir, _ENHANCE_ACLNN_HEADER)
        yield os.path.join(include_dir, "aclnnop", _ENHANCE_ACLNN_HEADER)


def enhance_indexer_available():
    """Whether the enhanced indexer kernel can be compiled here.

    ``aclnnLightningIndexerEnhance`` ships in the omni-ops **CANN** custom-op package (the pip
    wheel only carries torch bindings), and its aclnn header is the single source of truth for
    compiling ``lightning_indexer_enhance.cc``: compiling without it can only fail the whole
    extension build, so a host that never installs the package keeps building exactly the
    sources it always did.
    """
    return any(os.path.exists(candidate) for candidate in _enhance_header_candidates())


def _vendor_aclnn_include_flags():
    """Include flags for CANN custom-op vendors' aclnn headers; "" when none is installed."""
    return " ".join("-I" + include_dir for include_dir in _vendor_aclnn_include_dirs())


if enhance_indexer_available():
    _CUSTOM_OP_SOURCES.append(_ENHANCE_INDEXER_SOURCE)


def _build_custom_ops():
    builder_kwargs = {}
    include_flags = _vendor_aclnn_include_flags()
    if include_flags:
        builder_kwargs["cflags"] = include_flags
    return ms.ops.CustomOpBuilder(
        _MS_EXTENSION_NAME,
        _CUSTOM_OP_SOURCES,
        backend="Ascend",
        **builder_kwargs,
    ).load()


try:
    _custom_ops = importlib.import_module(_MS_EXTENSION_NAME)
except ImportError:
    # Source-tree development: .so not pre-built; JIT-compile from local .cc files.
    _custom_ops = _build_custom_ops()
else:
    # Rebuild stale source-tree extensions that predate newly added symbols. This follows the
    # project convention (probe one new symbol, let the import path rebuild); a large job can
    # set HP_CUSTOM_OPS_NO_AUTO_REBUILD=1 and rebuild once beforehand instead, because hundreds
    # of ranks queueing on one shared build lock turns a slow build into an apparent hang.
    if not hasattr(_custom_ops, "npu_situ_glu"):
        _custom_ops = _build_custom_ops()
    elif (enhance_indexer_available()
          and not hasattr(_custom_ops, "npu_lightning_indexer_enhance")
          and os.environ.get("HP_CUSTOM_OPS_NO_AUTO_REBUILD", "0") != "1"):
        _custom_ops = _build_custom_ops()


def rebuild_custom_ops():
    """Rebuild the custom-op extension in this process and adopt it.

    The import path already rebuilds when a probed symbol is missing, so this is for the cases
    where that is undesirable: a job with hundreds of ranks must not have all of them queue on
    one shared build lock, so it rebuilds once here (with ``HP_CUSTOM_OPS_NO_AUTO_REBUILD=1``
    suppressing the per-rank attempt) and starts afterwards.

    Returns:
        module: The freshly built extension module.
    """
    global _custom_ops
    _custom_ops = _build_custom_ops()
    return _custom_ops


def _ensure_contiguous(*tensors):
    """Ensure all tensors are contiguous (no-op if already contiguous)."""
    return tuple(t.contiguous() if not t.is_contiguous() else t for t in tensors)


def _to_list_int64(val):
    """Convert Tensor(int32) to List[int64] for aclnn kernel consumption."""
    if isinstance(val, ms.Tensor):
        return val.asnumpy().astype("int64").tolist()
    return val


class _SparseFlashMlaSavedTensors(NamedTuple):
    """Tensors retained by sparse flash MLA for its backward pass."""

    query: ms.Tensor
    ori_kv: Optional[ms.Tensor]
    cmp_kv: Optional[ms.Tensor]
    sinks: Optional[ms.Tensor]
    ori_sparse_indices: Optional[ms.Tensor]
    cmp_sparse_indices: Optional[ms.Tensor]
    cu_seq_lens_q: Optional[ms.Tensor]
    cu_seq_lens_ori_kv: Optional[ms.Tensor]
    cu_seq_lens_cmp_kv: Optional[ms.Tensor]
    attention_out: ms.Tensor
    softmax_lse: ms.Tensor
    cmp_residual_kv: Optional[ms.Tensor]


def _restore_sparse_flash_mla_saved_tensors(ctx):
    """Restore optional tensors from the compact autograd saved-tensor sequence."""
    saved_tensors = iter(ctx.saved_tensors)
    presence = (
        True,
        ctx.has_ori_kv,
        ctx.has_cmp_kv,
        ctx.has_sinks,
        ctx.has_ori_sparse,
        ctx.has_cmp_sparse,
        ctx.has_cu_q,
        ctx.has_cu_ori_kv,
        ctx.has_cu_cmp_kv,
        True,
        True,
        ctx.has_cmp_residual,
    )
    values = (next(saved_tensors) if is_present else None for is_present in presence)
    return _SparseFlashMlaSavedTensors(*values)


class NpuDenseLightningIndexerSoftmaxLseDFunction(DFunction):  # pylint: disable=W0221
    """DFunction wrapper for npu_dense_lightning_indexer_softmax_lse on MindSpore.

    Routes plain-tensor calls directly to the MindSpore custom kernel, and
    DTensor calls through the distributed dispatch framework using the
    registered DistributedOp with the same op_name.

    All 11 forward arguments after ``ctx`` are positional to stay compatible
    with both MindSpore autograd function conventions.

    No backward is defined because the operator does not require gradients.
    """

    _op_name = "npu_dense_lightning_indexer_softmax_lse"

    @staticmethod
    def forward(ctx, query_index, key_index, weights,
                actual_seq_qlen, actual_seq_klen,
                layout, sparse_mode, pre_tokens, next_tokens):
        """Forward pass: delegates to the MindSpore Ascend custom kernel.

        Args:
            ctx: Autograd context.
            query_index: Lightning Indexer query input (Q̃).
            key_index: Lightning Indexer key input (K̃).
            weights: Lightning Indexer weight coefficient (W).
            actual_seq_qlen: Cumulative query sequence lengths; None for BSND.
            actual_seq_klen: Cumulative key sequence lengths; None for BSND.
            layout: Data layout format, 'BSND' or 'TND'.
            sparse_mode: Sparse computation mode (only mode 3 supported).
            pre_tokens: Number of preceding tokens for sparse attention.
            next_tokens: Number of following tokens for sparse attention.

        Returns:
            tuple[Tensor, Tensor]: (softmax_max_index, softmax_sum_index), both float32.
        """
        return _custom_ops.npu_dense_lightning_indexer_softmax_lse(
            query_index, key_index, weights,
            _to_list_int64(actual_seq_qlen), _to_list_int64(actual_seq_klen),
            layout, sparse_mode, pre_tokens, next_tokens,
        )

    @staticmethod
    def backward(ctx, *grad_outputs):
        """No-op backward — this operator does not require gradients."""
        return (None,) * 9


class NpuFlashAttentionVarLenV4DFunction(DFunction):  # pylint: disable=W0221
    """TND varlen FlashAttention through aclnn V4, differentiable.

    Unlike the indexer kernels around it this one **does** need a backward: the dense stage's
    teacher attention sits in the graph. The backward calls
    ``aclnnFlashAttentionUnpaddingScoreGradV4`` with the *same* softmax layout the forward
    produced -- ``softmaxInLayout`` and ``softmaxOutLayout`` must agree, and disagreeing is
    silent (the shapes match either way, only the numbers come out wrong).

    ``tnd_softmax_out=True`` asks the kernel for TND-ordered statistics, which is the whole
    point: the consumer then only transposes and needs no knowledge of where this chunk sits
    in the global sequence, so CP fold / head-tail balance wrappers can wrap this freely.
    """

    _op_name = "npu_flash_attention_varlen_v4"

    @staticmethod
    def forward(ctx, query, key, value, atten_mask, actual_seq_qlen, actual_seq_kvlen,
                scale_value, head_num, sparse_mode, pre_tokens, next_tokens, inner_precise,
                tnd_softmax_out):
        """Forward: returns ``(softmax_max, softmax_sum, attention_out)``."""
        q_len = _to_list_int64(actual_seq_qlen)
        kv_len = _to_list_int64(actual_seq_kvlen)
        outs = _custom_ops.npu_flash_attention_varlen_v4(
            query, key, value, atten_mask, q_len, kv_len, scale_value, head_num,
            sparse_mode, pre_tokens, next_tokens, inner_precise, tnd_softmax_out,
        )
        softmax_max, softmax_sum, attention_out = outs
        ctx.save_for_backward(query, key, value, atten_mask, softmax_max, softmax_sum, attention_out)
        ctx.fa_args = (q_len, kv_len, scale_value, head_num, sparse_mode, pre_tokens, next_tokens,
                       inner_precise, tnd_softmax_out)
        return softmax_max, softmax_sum, attention_out

    @staticmethod
    def backward(ctx, *grad_outputs):
        """Backward through the attention output only.

        The softmax statistics are consumed by the indexer loss, which produces its own
        gradients for the indexer parameters and routes nothing back here -- so their
        incoming gradients are ignored, mirroring what the stock FlashAttentionScore bprop
        does with them.
        """
        query, key, value, atten_mask, softmax_max, softmax_sum, attention_out = ctx.saved_tensors
        (q_len, kv_len, scale_value, head_num, sparse_mode, pre_tokens, next_tokens,
         inner_precise, tnd_softmax) = ctx.fa_args
        dy = grad_outputs[2]
        if dy is None:
            return (None,) * 13
        dq, dk, dv = _custom_ops.npu_flash_attention_varlen_grad_v4(
            query, key, value, dy, atten_mask, softmax_max, softmax_sum, attention_out,
            q_len, kv_len, scale_value, head_num, sparse_mode, pre_tokens, next_tokens,
            inner_precise, tnd_softmax,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None, None


class NpuDenseLightningIndexerGradKlLossDFunction(DFunction):  # pylint: disable=W0221
    """DFunction wrapper for npu_dense_lightning_indexer_grad_kl_loss on MindSpore.

    Routes plain-tensor calls directly to the MindSpore custom kernel, and
    DTensor calls through the distributed dispatch framework using the
    registered DistributedOp with the same op_name.

    All 18 forward arguments after ``ctx`` are positional to stay compatible
    with both MindSpore autograd function conventions.
    """

    _op_name = "npu_dense_lightning_indexer_grad_kl_loss"

    @staticmethod
    def forward(ctx, query, key, query_index, key_index, weights,
                softmax_max, softmax_sum, softmax_max_index, softmax_sum_index,
                scale_value, query_rope, key_rope,
                actual_seq_qlen, actual_seq_klen,
                layout, sparse_mode, pre_tokens, next_tokens):
        """Forward pass: delegates to the MindSpore Ascend custom kernel.

        Args:
            ctx: Autograd context.
            query: Main attention query (Q). dtype bfloat16/float16.
            key: Main attention key (K). dtype bfloat16/float16.
            query_index: Lightning Indexer query input (Q̃). dtype bfloat16/float16.
            key_index: Lightning Indexer key input (K̃). dtype bfloat16/float16.
            weights: Lightning Indexer weight coefficient (W).
            softmax_max: Attention softmax max values. dtype float32.
            softmax_sum: Attention softmax sum values. dtype float32.
            softmax_max_index: Index attention softmax max (from softmax_lse). dtype float32.
            softmax_sum_index: Index attention softmax sum (from softmax_lse). dtype float32.
            scale_value: Scaling factor. dtype float32.
            query_rope: Optional MLA query rope tensor.
            key_rope: Optional MLA key rope tensor.
            actual_seq_qlen: Cumulative query sequence lengths; None for BSND.
            actual_seq_klen: Cumulative key sequence lengths; None for BSND.
            layout: Data layout format, 'BSND' or 'TND'.
            sparse_mode: Sparse computation mode (only mode 3 supported).
            pre_tokens: Number of preceding tokens for sparse attention.
            next_tokens: Number of following tokens for sparse attention.

        Returns:
            tuple[Tensor, Tensor, Tensor, Tensor]:
                (d_query_index, d_key_index, d_weights, loss).
        """
        result = _custom_ops.npu_dense_lightning_indexer_grad_kl_loss(
            query, key, query_index, key_index, weights,
            softmax_max, softmax_sum, softmax_max_index, softmax_sum_index,
            scale_value, query_rope, key_rope,
            _to_list_int64(actual_seq_qlen), _to_list_int64(actual_seq_klen),
            layout, sparse_mode, pre_tokens, next_tokens,
        )
        ctx.save_for_backward(result[0], result[1], result[2])
        return result

    @staticmethod
    def backward(ctx, *grad_outputs):
        d_query_index, d_key_index, d_weights = _ensure_contiguous(*ctx.saved_tensors)
        return (None, None, d_query_index, d_key_index, d_weights,
                None, None, None, None, None, None, None, None, None, None, None, None, None)


class NpuSparseLightningIndexerGradKlLossDFunction(DFunction):  # pylint: disable=W0221
    """DFunction wrapper for npu_sparse_lightning_indexer_grad_kl_loss on MindSpore.

    Routes plain-tensor calls directly to the MindSpore custom kernel, and
    DTensor calls through the distributed dispatch framework using the
    registered DistributedOp with the same op_name.

    All 17 forward arguments after ``ctx`` are positional to stay compatible
    with both MindSpore autograd function conventions.
    """

    _op_name = "npu_sparse_lightning_indexer_grad_kl_loss"

    @staticmethod
    def forward(ctx, query, key, query_index, key_index, weights,
                sparse_indices, softmax_max, softmax_sum, scale_value,
                query_rope, key_rope,
                actual_seq_qlen, actual_seq_klen,
                layout, sparse_mode, pre_tokens, next_tokens):
        """Forward pass: delegates to the MindSpore Ascend custom kernel.

        Args:
            ctx: Autograd context.
            query: Main attention query (q_t). dtype bfloat16/float16.
            key: Main attention key (K_t). dtype bfloat16/float16.
            query_index: Lightning Indexer query input (q̃_t). dtype bfloat16/float16.
            key_index: Lightning Indexer key input (K̃_t). dtype bfloat16/float16.
            weights: Lightning Indexer weight coefficient (W_t).
            sparse_indices: Sorted token indices for key/key_index. dtype bfloat16/float16.
            softmax_max: Attention softmax max values.
            softmax_sum: Attention softmax sum values.
            scale_value: Scaling factor. dtype float.
            query_rope: Optional MLA query rope tensor.
            key_rope: Optional MLA key rope tensor.
            actual_seq_qlen: Cumulative query sequence lengths; None for BSND.
            actual_seq_klen: Cumulative key sequence lengths; None for BSND.
            layout: Data layout format, 'BSND' or 'TND'.
            sparse_mode: Sparse computation mode (only mode 3 supported).
            pre_tokens: Number of preceding tokens for sparse attention.
            next_tokens: Number of following tokens for sparse attention.

        Returns:
            tuple[Tensor, Tensor, Tensor, Tensor]:
                (d_query_index, d_key_index, d_weights, loss).
        """
        result = _custom_ops.npu_sparse_lightning_indexer_grad_kl_loss(
            query, key, query_index, key_index, weights,
            sparse_indices, softmax_max, softmax_sum, scale_value,
            query_rope, key_rope,
            _to_list_int64(actual_seq_qlen), _to_list_int64(actual_seq_klen),
            layout, sparse_mode, pre_tokens, next_tokens,
        )
        ctx.save_for_backward(result[0], result[1], result[2])
        return result

    @staticmethod
    def backward(ctx, *grad_outputs):
        d_query_index, d_key_index, d_weights = _ensure_contiguous(*ctx.saved_tensors)
        return (None, None, d_query_index, d_key_index, d_weights,
                None, None, None, None, None, None, None, None, None, None, None, None)


class NpuMhcPostDFunction(DFunction):  # pylint: disable=W0221
    """DFunction wrapper for npu_mhc_post on MindSpore.

    Routes plain-tensor calls directly to the MindSpore custom kernel, and
    DTensor calls through the distributed dispatch framework using the
    registered DistributedOp with the same op_name.

    All 4 forward arguments after ``ctx`` are positional to stay compatible
    with both MindSpore autograd function conventions.
    """

    _op_name = "npu_mhc_post"

    @staticmethod
    def forward(ctx, x, h_res, h_out, h_post):
        """Forward pass: delegates to the MindSpore Ascend custom kernel.

        Args:
            ctx: Autograd context.
            x: Input tensor of shape [B,S,N,D] or [T,N,D]. dtype bfloat16/float16.
            h_res: mHC h_res transformation matrix. dtype float32.
            h_out: Attention/MLP layer output. dtype bfloat16/float16.
            h_post: mHC h_post transformation matrix. dtype float32.

        Returns:
            Tensor: Output tensor with same shape and dtype as x.
        """
        ctx.save_for_backward(x, h_res, h_out, h_post)
        return _custom_ops.npu_mhc_post(x, h_res, h_out, h_post)

    @staticmethod
    def backward(ctx, *grad_outputs):
        """Backward pass: calls npu_mhc_post_backward kernel.

        Args:
            ctx: Autograd context.
            grad_outputs: Upstream gradients; grad_outputs[0] is grad_y.

        Returns:
            tuple: (grad_x, grad_h_res, grad_h_out, grad_h_post).
        """
        x, h_res, h_out, h_post = ctx.saved_tensors
        grad_y, x, h_res, h_out, h_post = _ensure_contiguous(
            grad_outputs[0], x, h_res, h_out, h_post)
        grads = _custom_ops.npu_mhc_post_backward(
            grad_y, x, h_res, h_out, h_post)
        return grads[0], grads[1], grads[2], grads[3]


class NpuMhcPreSinkhornDFunction(DFunction):  # pylint: disable=W0221
    """DFunction wrapper for npu_mhc_pre_sinkhorn on MindSpore.

    Routes plain-tensor calls directly to the MindSpore custom kernel, and
    DTensor calls through the distributed dispatch framework using the
    registered DistributedOp with the same op_name.

    All 9 forward arguments after ``ctx`` are positional to stay compatible
    with both MindSpore autograd function conventions.
    """

    _op_name = "npu_mhc_pre_sinkhorn"

    @staticmethod
    def forward(ctx, x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps, out_flag):
        """Forward pass: delegates to the MindSpore Ascend custom kernel.

        Args:
            ctx: Autograd context.
            x: Input tensor. dtype bfloat16/float16.
            phi: mHC parameter matrix. dtype float32.
            alpha: mHC scaling parameters. dtype float32.
            bias: mHC bias parameters. dtype float32.
            hc_mult: HC dimension size (currently only 4 supported).
            num_iters: Sinkhorn iteration count.
            hc_eps: H_pre sigmoid eps parameter.
            norm_eps: RmsNorm eps parameter.
            out_flag: Whether to output intermediate gradients.

        Returns:
            tuple[Tensor, ...]: 8 output tensors
                (h_in, h_post, h_res, h_pre, hc_before_norm, inv_rms, sum_out, norm_out).
        """
        result = _custom_ops.npu_mhc_pre_sinkhorn(
            x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps, out_flag
        )
        _, _, _, h_pre, hc_before_norm, inv_rms, sum_out, norm_out = result
        ctx.save_for_backward(x, phi, alpha, bias,
                              h_pre, hc_before_norm, inv_rms, sum_out, norm_out)
        ctx.hc_eps = hc_eps
        return result

    @staticmethod
    def backward(ctx, *grad_outputs):
        """Backward pass: calls npu_mhc_pre_sinkhorn_backward kernel.

        Args:
            ctx: Autograd context.
            grad_outputs: Upstream gradients for the 8 forward outputs.
                grad_outputs[0]=grad_h_in, [1]=grad_h_post, [2]=grad_h_res;
                [3..7] correspond to saved intermediates and are None.

        Returns:
            tuple: (grad_x, grad_phi, grad_alpha, grad_bias, None×5) —
                gradients for the 9 forward inputs.
        """
        x, phi, alpha, bias, h_pre, hc_before_norm, inv_rms, sum_out, norm_out = ctx.saved_tensors
        (grad_h_in, grad_h_post, grad_h_res,
         x, phi, alpha, bias,
         h_pre, hc_before_norm, inv_rms, sum_out, norm_out) = _ensure_contiguous(
            grad_outputs[0], grad_outputs[1], grad_outputs[2],
            x, phi, alpha, bias,
            h_pre, hc_before_norm, inv_rms, sum_out, norm_out)
        b, s, n = grad_h_post.shape
        grad_h_res = grad_h_res.reshape(b, s, n, n)
        grads = _custom_ops.npu_mhc_pre_sinkhorn_backward(
            grad_h_in, grad_h_post, grad_h_res,
            x, phi, alpha, bias,
            h_pre, hc_before_norm, inv_rms, sum_out, norm_out,
            ctx.hc_eps)
        return grads[0], grads[1], grads[2], grads[3], None, None, None, None, None


_MHC_PRE_CLAMP_NONE_GRADS = (None,) * 7


class NpuMhcPreClampSinkhornDFunction(DFunction):  # pylint: disable=W0221
    """DFunction wrapper for npu_mhc_pre_clamp_sinkhorn on MindSpore.

    This matches the static-graph aclnnMhcPreClampSinkhorn integration:
    forward has 11 arguments and returns 9 tensors, and backward consumes
    h_res_logits plus clamp_min/clamp_max.
    """

    _op_name = "npu_mhc_pre_clamp_sinkhorn"

    @staticmethod
    def forward(ctx, x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps,
                out_flag, clamp_min, clamp_max):
        """Forward pass: delegates to the clamp-enabled Ascend custom kernel."""
        result = _custom_ops.npu_mhc_pre_clamp_sinkhorn(
            x, phi, alpha, bias, hc_mult, num_iters, hc_eps, norm_eps,
            out_flag, clamp_min, clamp_max
        )
        _, _, _, h_pre, hc_before_norm, inv_rms, sum_out, norm_out, h_res_logits = result
        ctx.save_for_backward(x, phi, alpha, bias,
                              h_pre, hc_before_norm, inv_rms, sum_out, norm_out, h_res_logits)
        ctx.hc_eps = hc_eps
        ctx.clamp_min = clamp_min
        ctx.clamp_max = clamp_max
        return result

    @staticmethod
    def backward(ctx, *grad_outputs):
        """Backward pass: calls npu_mhc_pre_clamp_sinkhorn_backward kernel."""
        x, phi, alpha, bias, h_pre, hc_before_norm, inv_rms, sum_out, norm_out, h_res_logits = ctx.saved_tensors
        (grad_h_in, grad_h_post, grad_h_res,
         x, phi, alpha, bias,
         h_pre, hc_before_norm, inv_rms, sum_out, norm_out, h_res_logits) = _ensure_contiguous(
            grad_outputs[0], grad_outputs[1], grad_outputs[2],
            x, phi, alpha, bias,
            h_pre, hc_before_norm, inv_rms, sum_out, norm_out, h_res_logits)
        n = grad_h_post.shape[-1]
        grad_h_res = ms.ops.reshape(grad_h_res, tuple(grad_h_res.shape[:-1]) + (n, n))

        grads = _custom_ops.npu_mhc_pre_clamp_sinkhorn_backward(
            grad_h_in, grad_h_post, grad_h_res,
            x, phi, alpha, bias,
            h_pre, hc_before_norm, inv_rms, sum_out, norm_out, h_res_logits,
            ctx.hc_eps, ctx.clamp_min, ctx.clamp_max)
        return tuple(grads[:4]) + _MHC_PRE_CLAMP_NONE_GRADS


class NpuMhcPreCmhcDFunction(DFunction):  # pylint: disable=W0221
    """DFunction wrapper for npu_mhc_pre_cmhc on MindSpore.

    Forward returns 7 tensors (hin, h_post, h_res, inv_rms, h_mix, h_pre, coeff).
    Backward consumes inv_rms/h_mix/h_pre/h_post/coeff + perm_mats (9 saved)
    plus grad_h_in/grad_h_post/grad_h_res. Note: backward aclnn takes NEITHER
    bias (grad_bias derived internally) NOR gamma (kernel (void)gamma); gamma
    is optional and passes through as None (aclnn gammaOptional=nullptr).
    """

    _op_name = "npu_mhc_pre_cmhc"

    @staticmethod
    def forward(
            ctx: Any,
            x: ms.Tensor,
            phi: ms.Tensor,
            alpha: ms.Tensor,
            bias: ms.Tensor,
            perm_mats: ms.Tensor,
            gamma: Optional[ms.Tensor],
            hc_eps: float,
            norm_eps: float,
    ) -> Tuple[ms.Tensor, ...]:
        """Forward pass: delegates to the MindSpore Ascend CMHC custom kernel.

        Args:
            ctx: Autograd context.
            x: Input tensor. dtype bfloat16/float16.
            phi: mHC parameter matrix [n!+2n, n*d]. dtype float32.
            alpha: mHC scaling parameters [3]. dtype float32.
            bias: mHC bias parameters [n!+2n]. dtype float32.
            perm_mats: Permutation matrices [n!, n, n] (gamma-blended). dtype float32.
            gamma: RMSNorm gamma [n, d]. dtype float32. Optional; kernel ignores (void)gamma.
            hc_eps: H_pre sigmoid eps parameter.
            norm_eps: RmsNorm eps parameter.

        Returns:
            tuple[Tensor, ...]: 7 output tensors
                (h_in, h_post, h_res, inv_rms, h_mix, h_pre, coeff).
        """
        result = _custom_ops.npu_mhc_pre_cmhc(x, phi, alpha, bias, perm_mats, gamma, hc_eps, norm_eps)
        _, h_post, _, inv_rms, h_mix, h_pre, coeff = result
        ctx.save_for_backward(x, phi, alpha, perm_mats, inv_rms, h_mix, h_pre, h_post, coeff)
        ctx.hc_eps = hc_eps
        return result

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Optional[ms.Tensor]) -> Tuple[Optional[ms.Tensor], ...]:
        """Backward pass: calls npu_mhc_pre_cmhc_backward kernel.

        Args:
            ctx: Autograd context.
            grad_outputs: Upstream gradients for the 7 forward outputs.
                grad_outputs[0]=grad_h_in, [1]=grad_h_post, [2]=grad_h_res;
                [3..6] correspond to saved intermediates and are None.

        Returns:
            tuple: (grad_x, grad_phi, grad_alpha, grad_bias, None, None, None, None) --
                gradients for the 8 forward inputs (perm_mats/gamma/hc_eps/norm_eps
                have no gradient).
        """
        x, phi, alpha, perm_mats, inv_rms, h_mix, h_pre, h_post, coeff = ctx.saved_tensors
        (grad_h_in, grad_h_post, grad_h_res,
         x, phi, alpha, perm_mats, inv_rms, h_mix, h_pre, h_post, coeff) = _ensure_contiguous(
            grad_outputs[0], grad_outputs[1], grad_outputs[2],
            x, phi, alpha, perm_mats, inv_rms, h_mix, h_pre, h_post, coeff)
        # h_res forward output is [B,S,n*n] (3D); backward aclnn expects [B,S,n,n] (4D).
        n = x.shape[-2]
        grad_h_res = ms.ops.reshape(grad_h_res, tuple(grad_h_res.shape[:-1]) + (n, n))
        # inv_rms forward output is [B,S] (2D); backward tiling expects [B,S,1] (3D).
        inv_rms = ms.ops.reshape(inv_rms, tuple(inv_rms.shape) + (1,))
        grads = _custom_ops.npu_mhc_pre_cmhc_backward(
            grad_h_in, grad_h_post, grad_h_res, x, phi, alpha,
            h_pre, h_mix, inv_rms, h_post, None, perm_mats, coeff, ctx.hc_eps)
        return tuple(grads[:4]) + (None, None, None, None)


class NpuSituGluDFunction(DFunction):  # pylint: disable=W0221
    """DFunction wrapper for npu_situ_glu on MindSpore.

    Wraps the fused aclnnSituGlu kernel: chunk + SiTU gate + tanh up + multiply
    in one launch. ``activate_left`` is pinned to True to match the mindformers
    SiTUGLU Cell's chunk(x, 2, dim) gate=front semantics.

    Forward: (x, dim, beta, linear_beta, activate_left) -> out.
    Backward: aclnnSituGluGrad(gradY, x, dim, beta, linearBeta, activateLeft,
    grad_x). Only x has a gradient; dim/beta/linear_beta/activate_left are
    attrs and return None.
    """

    _op_name = "npu_situ_glu"

    @staticmethod
    def forward(
            ctx: Any,
            x: ms.Tensor,
            dim: int,
            beta: float,
            linear_beta: float,
            activate_left: bool,
    ) -> ms.Tensor:
        """Forward pass: delegates to the MindSpore Ascend SiTU-GLU kernel.

        Args:
            ctx: Autograd context.
            x: Input tensor. dtype float32/float16/bfloat16. The kernel casts to
                float32 internally and casts back on return.
            dim: Axis along which x is split into gate/up halves. Range
                [-x.dim(), x.dim()-1]; x on this axis must be even.
            beta: Gate-branch soft-cap (SiTU: beta * tanh(g/beta) * sigmoid(g)).
            linear_beta: Up-branch soft-cap. When <= 0 the up branch is
                unchanged; otherwise linear_beta * tanh(up/linear_beta).
            activate_left: True -> gate is the front half (matches chunk
                semantics); False -> gate is the back half.

        Returns:
            Tensor: output y, same dtype as x; dim axis halved.
        """
        out = _custom_ops.npu_situ_glu(x, dim, beta, linear_beta, activate_left)
        ctx.save_for_backward(x)
        ctx.dim = dim
        ctx.beta = beta
        ctx.linear_beta = linear_beta
        ctx.activate_left = activate_left
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: ms.Tensor) -> Tuple[Optional[ms.Tensor], ...]:
        """Backward pass: calls npu_situ_glu_grad kernel.

        Args:
            ctx: Autograd context.
            grad_outputs: Upstream gradient for the single forward output
                (grad_outputs[0] == grad_y).

        Returns:
            tuple: (grad_x, None, None, None, None) -- gradient for the 5
                forward inputs; only x has a gradient.
        """
        x, = ctx.saved_tensors
        grad_y, x = _ensure_contiguous(grad_outputs[0], x)
        grad_x = _custom_ops.npu_situ_glu_grad(
            grad_y, x, ctx.dim, ctx.beta, ctx.linear_beta, ctx.activate_left)
        return (grad_x, None, None, None, None)


class NpuLightningIndexerDFunction(DFunction):  # pylint: disable=W0221
    """DFunction wrapper for npu_lightning_indexer.

    The underlying kernel handles all cmp_ratio values (1 / 4 / 128) directly.
    Forward-only: indexer gradients are produced by the network's explicit
    ``sparse_lightning_indexer_kl_loss_grad`` call.

    Signature mirrors the torch-extension ``lightning_indexer`` benchmark:
    positional ``(query, key, weights, sparse_count)`` (``sparse_count`` is
    benchmark ``topk``); the two layouts are merged into a single ``layout``
    (the kernel is fed identical ``layout_q`` / ``layout_k``).
    """

    _op_name = "npu_lightning_indexer"

    @staticmethod
    def forward(ctx, query, key, weights, sparse_count,
                cu_seq_lens_q=None, cu_seq_lens_k=None, cmp_residual_k=None,
                block_table=None, layout="BSND",
                sparse_mode=0, cmp_ratio=1, return_value=False):
        """Forward pass: call the custom kernel for all cmp_ratios.

        Remaining benchmark kwargs (seqused_q/k, output_idx_offset, metadata,
        max_seqlen_q) are presently unused by the external API and pinned to
        ``None`` / ``-1``.

        Returns:
            tuple[Tensor, Tensor]: (sparse_indices, sparse_values).
        """
        return _custom_ops.npu_lightning_indexer_v2(
            query, key, weights, sparse_count,
            cu_seq_lens_q, cu_seq_lens_k,
            None, None, cmp_residual_k, block_table, None, None, -1,
            layout, layout, sparse_mode, cmp_ratio, return_value)

    @staticmethod
    def backward(ctx, *grad_outputs):
        """No-op backward — indexer gradients come from kl_loss_grad."""
        return (None,) * 12


class NpuLightningIndexerEnhanceDFunction(DFunction):  # pylint: disable=W0221
    """DFunction wrapper for npu_lightning_indexer_enhance.

    Same call convention as the MindSpore built-in ``ops.lightning_indexer`` so that
    ``dsa_cp_fold.fold_lightning_indexer`` can drive it block by block, plus the two
    attributes the enhanced kernel adds. Forward-only, like ``NpuLightningIndexerDFunction``:
    indexer gradients come from the network's explicit ``sparse_lightning_indexer_kl_loss_grad``.

    ``return_value`` is expected to stay ``False`` on the DSA training path: the
    Cube-fills-Vector fast template needs it (the kernel then casts ``weights`` to fp32 on
    its own), and the produced ``sparse_values`` has no consumer on that path.
    """

    _op_name = "npu_lightning_indexer_enhance"

    #: Names ``forward`` takes after ``ctx, query, key, weights``, in positional order, with the
    #: defaults they carry there. Used to bind keyword calls back to positional ones.
    _KWARG_ORDER = (
        ("actual_seq_lengths_query", None), ("actual_seq_lengths_key", None), ("block_table", None),
        ("layout_query", "BSND"), ("layout_key", "BSND"), ("sparse_count", 2048),
        ("sparse_mode", 3), ("pre_tokens", _MAX_INT64), ("next_tokens", _MAX_INT64),
        ("return_value", False), ("sparse_block_size", 1), ("sparse_block_mode", 0),
    )

    @classmethod
    def apply(cls, *args, **kwargs):
        """Bind keyword arguments positionally before entering MindSpore autograd.

        ``mindspore.common._Function.apply`` accepts no keyword arguments, while both the DSA
        context-parallel fold wrapper and the public API hand these arguments over by name.
        DTensor calls keep their original shape so ``_OP_DISPATCHER`` still normalizes them.

        Args:
            *args: ``query``, ``key``, ``weights`` followed by any positional tail.
            **kwargs: The remaining ``forward`` arguments by name.

        Returns:
            object: Whatever ``DFunction.apply`` returns.
        """
        if kwargs and not any(isinstance(arg, DTensor) for arg in args):
            given = max(len(args) - 3, 0)
            args = list(args) + [kwargs[name] if name in kwargs else default
                                 for name, default in cls._KWARG_ORDER[given:]]
            kwargs = {}
        return super().apply(*args, **kwargs)

    @staticmethod
    def forward(ctx, query, key, weights, actual_seq_lengths_query=None, actual_seq_lengths_key=None,
                block_table=None, layout_query="BSND", layout_key="BSND", sparse_count=2048,
                sparse_mode=3, pre_tokens=_MAX_INT64, next_tokens=_MAX_INT64, return_value=False,
                sparse_block_size=1, sparse_block_mode=0):
        """Forward pass: call the enhanced top-K kernel.

        Returns:
            tuple[Tensor, Tensor]: (sparse_indices, sparse_values). ``sparse_values`` is not
            written by the kernel when ``return_value`` is false and must not be consumed.
        """
        kernel = getattr(_custom_ops, "npu_lightning_indexer_enhance", None)
        if kernel is None:
            rebuild_hint = (
                "Drop HP_CUSTOM_OPS_NO_AUTO_REBUILD from the environment so the import path "
                "rebuilds, or rebuild once in a single process and rerun:\n"
                "  python -c \"from hyper_parallel.platform.mindspore.custom_ops.custom_op_impl "
                "import rebuild_custom_ops; rebuild_custom_ops()\""
            )
            if not enhance_indexer_available():
                searched = "; ".join(aclnn_include_dirs()) or "<no aclnn include dir found>"
                raise RuntimeError(
                    "npu_lightning_indexer_enhance is unavailable: aclnn_lightning_indexer_enhance.h "
                    f"is not installed (searched: {searched}). Install the CANN custom-op package "
                    "built by omni-ops (CANN-omni_training_custom_ops-*.run, which lands in "
                    "opp/vendors/<vendor>/op_api/include); the pip wheel alone only carries torch "
                    "bindings and does not provide the aclnn header. " + rebuild_hint
                )
            raise RuntimeError(
                "npu_lightning_indexer_enhance is missing from the built custom-op extension: the "
                "cached extension predates the kernel. " + rebuild_hint
            )
        indices, values = kernel(
            query, key, weights,
            actual_seq_lengths_query, actual_seq_lengths_key, block_table,
            layout_query, layout_key,
            sparse_count, sparse_mode, pre_tokens, next_tokens,
            return_value, sparse_block_size, sparse_block_mode)
        return indices, values

    @staticmethod
    def backward(ctx, *grad_outputs):
        """No-op backward — indexer gradients come from kl_loss_grad."""
        return (None,) * 15


class NpuSparseFlashMlaDFunction(DFunction):  # pylint: disable=W0221
    """DFunction wrapper for the MLA sparse-attention kernel.

    Forward runs ``npu_sparse_flash_mla`` (the kernel derives its metadata from
    the tensor shapes internally); backward runs ``npu_sparse_flash_mla_grad``.
    """

    _op_name = "npu_sparse_flash_mla"

    @staticmethod
    def forward(ctx,  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements
                query, ori_kv, cmp_kv,
                cu_seq_lens_q, cu_seq_lens_ori_kv, cu_seq_lens_cmp_kv,
                ori_sparse_indices, cmp_sparse_indices, sinks,
                softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode,
                ori_win_left, ori_win_right,
                layout_q, layout_kv,
                cmp_residual_kv=None, seqused_ori_kv=None, seqused_cmp_kv=None,
                seqused_q=None):
        """Forward pass: runs MLA sparse attention (metadata computed in-kernel).

        Args:
            ctx: Autograd context.
            query: Query tensor.  dtype bfloat16/float16.
            ori_kv: Original KV tensor; None when absent.
            cmp_kv: Compressed KV tensor; None when absent.
            cu_seq_lens_q: Cumulative query seq lengths (TND); None for BSND.
            cu_seq_lens_ori_kv: Cumulative ori_kv seq lengths; None for PA_ND.
            cu_seq_lens_cmp_kv: Cumulative cmp_kv seq lengths; None for PA_ND.
            ori_sparse_indices: Sparse indices for ori_kv; None = band mode.
            cmp_sparse_indices: Sparse indices for cmp_kv (int32 Tensor).
            sinks: Attention-sink tensor (float32); None when absent.
            softmax_scale: Softmax scaling factor (float).
            cmp_ratio: KV compression ratio (int).
            ori_mask_mode: Mask mode for q×ori_kv (default 4=band).
            cmp_mask_mode: Mask mode for q×cmp_kv (default 3=rightDownCausal).
            ori_win_left: Band-mask left window (default 127).
            ori_win_right: Band-mask right window (default 0).
            layout_q: Q data layout — 'BSND' or 'TND'.
            layout_kv: KV data layout — 'PA_ND' or 'BSND'.

        Returns:
            tuple[Tensor, Tensor]: (attention_out, softmax_lse).
        """
        if cmp_ratio != 4:
            cmp_sparse_indices = None

        # The kernel computes its metadata internally.  topk_value_mode=1;
        # return_softmax_lse is forced True internally so the backward always
        # receives a valid LSE (a stale/zero LSE makes the grad kernel explode);
        # the external return value is gated separately by the wrapper's own
        # return_softmax_lse flag, independent of this.
        result = _custom_ops.npu_sparse_flash_mla(
            query, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
            None, None,                       # ori_block_table, cmp_block_table
            cu_seq_lens_q, cu_seq_lens_ori_kv, cu_seq_lens_cmp_kv,
            seqused_q, seqused_ori_kv, seqused_cmp_kv,   # seq_used_q, seq_used_ori_kv, seq_used_cmp_kv
            cmp_residual_kv, None, None,            # cmp_residual_kv, ori_topk_length, cmp_topk_length
            sinks,
            softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode,
            ori_win_left, ori_win_right, layout_q, layout_kv, 1, True,
        )
        attention_out, softmax_lse = result[0], result[1]

        ctx.has_ori_kv = ori_kv is not None
        ctx.has_cmp_kv = cmp_kv is not None
        ctx.has_sinks = sinks is not None
        ctx.has_ori_sparse = ori_sparse_indices is not None
        ctx.has_cmp_sparse = cmp_sparse_indices is not None
        ctx.has_cu_q = cu_seq_lens_q is not None
        ctx.has_cu_ori_kv = cu_seq_lens_ori_kv is not None
        ctx.has_cu_cmp_kv = cu_seq_lens_cmp_kv is not None
        ctx.has_cmp_residual = cmp_residual_kv is not None
        # metadata is NOT saved for backward: the grad kernel asserts metadata
        # must be nullptr and re-derives its own tiling internally.  cmp_residual_kv
        # IS saved — the grad kernel requires it for CFA/SCFA with cmp_mask_mode=3.
        saved_tensors = [
            query, ori_kv, cmp_kv, sinks, ori_sparse_indices, cmp_sparse_indices,
            cu_seq_lens_q, cu_seq_lens_ori_kv, cu_seq_lens_cmp_kv,
            attention_out, softmax_lse, cmp_residual_kv,
        ]
        ctx.save_for_backward(*[tensor for tensor in saved_tensors if tensor is not None])
        ctx.softmax_scale = softmax_scale
        ctx.cmp_ratio = cmp_ratio
        ctx.ori_mask_mode = ori_mask_mode
        ctx.cmp_mask_mode = cmp_mask_mode
        ctx.ori_win_left = ori_win_left
        ctx.ori_win_right = ori_win_right
        ctx.layout_q = layout_q
        ctx.layout_kv = layout_kv
        return attention_out, softmax_lse

    @staticmethod
    def backward(ctx, grad_attention_out, grad_softmax_lse):  # pylint: disable=unused-argument
        """Backward pass: calls npu_sparse_flash_mla_grad kernel."""
        state = _restore_sparse_flash_mla_saved_tensors(ctx)
        # metadata MUST be None: the grad kernel asserts it is nullptr and
        # re-derives tiling internally.  cmp_residual_kv is passed through —
        # required for CFA/SCFA (cmp_ratio!=1) with cmp_mask_mode=3.
        grads = _custom_ops.npu_sparse_flash_mla_grad(
            state.query, grad_attention_out, state.attention_out, state.softmax_lse,
            state.ori_kv, state.cmp_kv, state.ori_sparse_indices, state.cmp_sparse_indices,
            state.cu_seq_lens_q, state.cu_seq_lens_ori_kv, state.cu_seq_lens_cmp_kv,
            None, None, None,                 # seq_used_q, seq_used_ori_kv, seq_used_cmp_kv
            state.cmp_residual_kv, None, None,  # cmp_residual_kv, ori_topk_length, cmp_topk_length
            state.sinks, None,                 # sinks, metadata(None → grad kernel self-derives)
            ctx.softmax_scale, ctx.cmp_ratio, ctx.ori_mask_mode, ctx.cmp_mask_mode,
            ctx.ori_win_left, ctx.ori_win_right, ctx.layout_q, ctx.layout_kv,
        )
        d_query = grads[0]
        d_ori_kv = grads[1] if state.ori_kv is not None else None
        d_cmp_kv = grads[2] if state.cmp_kv is not None else None
        d_sinks = grads[3] if state.sinks is not None else None
        # grads[4], grads[5] = ori/cmp_softmax_l1_norm — discarded here.
        # 21 positional forward args (ctx excluded):
        # query, ori_kv, cmp_kv, cu_seq_lens_q, cu_seq_lens_ori_kv, cu_seq_lens_cmp_kv,
        # ori_sparse_indices, cmp_sparse_indices, sinks,
        # softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right,
        # layout_q, layout_kv, cmp_residual_kv, seqused_ori_kv, seqused_cmp_kv, seqused_q
        return (d_query, d_ori_kv, d_cmp_kv,
                None, None, None,
                None, None, d_sinks,
                None, None, None, None, None, None,
                None, None, None, None, None, None)


def npu_sparse_flash_mla_grad(*args, **kwargs):
    """Raw ``sparse_flash_mla_grad`` kernel passthrough (stateless, no autograd).

    Runs the same backward kernel as ``NpuSparseFlashMlaDFunction.backward``, but
    returns its full 6-tuple so a network-defined custom backward can also
    consume ``ori/cmp_softmax_l1_norm`` (the main-attention target distribution
    ``p`` for the Lightning-Indexer KL loss).  Intended to be called from inside
    another custom function's ``backward`` (autograd already off); it builds no
    graph.  ``metadata`` must be ``None`` — the grad kernel re-derives its own
    tiling internally.

    Returns:
        tuple[Tensor, ...]: ``(d_query, d_ori_kv, d_cmp_kv, d_sinks,
        ori_softmax_l1_norm, cmp_softmax_l1_norm)``.
    """
    return _custom_ops.npu_sparse_flash_mla_grad(*args, **kwargs)


class NpuSparseLightningIndexerKlLossGradDFunction(DFunction):  # pylint: disable=W0221
    """DFunction wrapper for ``npu_sparse_lightning_indexer_kl_loss_grad``.

    The kernel takes the pre-computed main-attention target distribution
    ``attn_softmax_l1_norm`` and produces ``(dq, dk, dw, softmax_out)`` — the
    gradients w.r.t. ``query``/``key``/``weights`` plus the indexer-branch
    softmax; it neither recomputes the main attention nor outputs a loss.
    Metadata is computed inside the kernel from the tensor shapes.  Backward
    propagates ``(dq, dk, dw)`` to those inputs.
    """

    _op_name = "npu_sparse_lightning_indexer_kl_loss_grad"

    @staticmethod
    def forward(ctx, query, key, weights, sparse_indices, attn_softmax_l1_norm,
                cu_seq_lens_q, cu_seq_lens_k, seqused_q, seqused_k, cmp_residual_k,
                layout, mask_mode, cmp_ratio):
        """Forward pass: runs the KL-loss grad kernel (metadata computed in-kernel).

        Args:
            ctx: Autograd context.
            query: Lightning Indexer query (q̃). dtype bfloat16/float16.
            key: Lightning Indexer key (k̃). dtype bfloat16/float16.
            weights: Lightning Indexer weight coefficient (w).
            sparse_indices: Sorted token indices (int32).
            attn_softmax_l1_norm: Main-attention target distribution p (float32),
                pre-computed by the main-attention branch.
            cu_seq_lens_q: Cumulative query sequence lengths; None for BSND.
            cu_seq_lens_k: Cumulative key sequence lengths; None for BSND.
            seqused_q: Used query sequence lengths; None when absent.
            seqused_k: Used key sequence lengths; None when absent.
            cmp_residual_k: Optional compressed-KV residual.
            layout: Data layout format — 'BSND' or 'TND'.
            mask_mode: Sparse mask mode (only 3 supported).
            cmp_ratio: KV compression ratio.

        Returns:
            tuple[Tensor, Tensor, Tensor, Tensor]:
                (d_query, d_key, d_weights, softmax_out).
        """
        # The kernel computes its metadata internally.
        result = _custom_ops.npu_sparse_lightning_indexer_kl_loss_grad(
            query, key, weights, sparse_indices, attn_softmax_l1_norm,
            cu_seq_lens_q, cu_seq_lens_k, seqused_q, seqused_k, cmp_residual_k,
            layout, layout, mask_mode, cmp_ratio,
        )
        ctx.save_for_backward(result[0], result[1], result[2])
        return result

    @staticmethod
    def backward(ctx, *grad_outputs):
        """Backward: propagate the fused gradients to query/key/weights inputs."""
        d_query, d_key, d_weights = _ensure_contiguous(*ctx.saved_tensors)
        # 13 positional forward args: query, key, weights, sparse_indices,
        # attn_softmax_l1_norm, cu_seq_lens_q, cu_seq_lens_k, seqused_q, seqused_k,
        # cmp_residual_k, layout, mask_mode, cmp_ratio.
        return (d_query, d_key, d_weights,
                None, None, None, None, None, None, None, None, None, None)


def _canonical_chunk_indices(cu_seqlens, chunk_size):
    """Build flattened ``(sequence, local_chunk)`` metadata."""
    if cu_seqlens is None:
        return None
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    indices = []
    for sequence, (begin, end) in enumerate(zip(cu_seqlens, cu_seqlens[1:])):
        for chunk in range((int(end) - int(begin) + chunk_size - 1) // chunk_size):
            indices.extend((sequence, chunk))
    return indices


def _canonicalize_chunk_kda_inputs(q, k, v, g, beta, layout):
    """Convert public inputs to dense BNSD or packed NTD."""
    if layout in ("BNSD", "NTD"):
        return q, k, v, g, beta
    if layout == "BSND":
        return (
            ms.ops.transpose(q, (0, 2, 1, 3)).contiguous(),
            ms.ops.transpose(k, (0, 2, 1, 3)).contiguous(),
            ms.ops.transpose(v, (0, 2, 1, 3)).contiguous(),
            ms.ops.transpose(g, (0, 2, 1, 3)).contiguous(),
            ms.ops.transpose(beta, (0, 2, 1)).contiguous(),
        )
    if layout == "TND":
        return (
            ms.ops.transpose(q, (1, 0, 2)).contiguous(),
            ms.ops.transpose(k, (1, 0, 2)).contiguous(),
            ms.ops.transpose(v, (1, 0, 2)).contiguous(),
            ms.ops.transpose(g, (1, 0, 2)).contiguous(),
            ms.ops.transpose(beta, (1, 0)).contiguous(),
        )
    raise ValueError("Chunk KDA layout must be BSND, BNSD, TND, or NTD.")


def _restore_chunk_kda_qkv_gradients(dq, dk, dv, layout):
    """Restore q/k/v gradients from canonical head-major layout."""
    if layout == "BSND":
        return (
            ms.ops.transpose(dq, (0, 2, 1, 3)).contiguous(),
            ms.ops.transpose(dk, (0, 2, 1, 3)).contiguous(),
            ms.ops.transpose(dv, (0, 2, 1, 3)).contiguous(),
        )
    if layout == "TND":
        return (
            ms.ops.transpose(dq, (1, 0, 2)).contiguous(),
            ms.ops.transpose(dk, (1, 0, 2)).contiguous(),
            ms.ops.transpose(dv, (1, 0, 2)).contiguous(),
        )
    return dq, dk, dv


def _restore_chunk_kda_token_gradients(dg, db, layout):
    """Restore token-major gate/beta gradients to the public input layout."""
    if layout == "BNSD":
        return (
            ms.ops.transpose(dg, (0, 2, 1, 3)).contiguous(),
            ms.ops.transpose(db, (0, 2, 1)).contiguous(),
        )
    if layout == "NTD":
        return (
            ms.ops.transpose(dg, (1, 0, 2)).contiguous(),
            ms.ops.transpose(db, (1, 0)).contiguous(),
        )
    return dg, db


def _chunk_kda_head_to_token(tensor, canonical_layout):
    """Convert head-major raw-gate or beta tensors to the ACLNN token-major contract."""
    if canonical_layout == "BNSD":
        axes = (0, 2, 1, 3) if len(tensor.shape) == 4 else (0, 2, 1)
    else:
        axes = (1, 0, 2) if len(tensor.shape) == 3 else (1, 0)
    return ms.ops.transpose(tensor, axes).contiguous()


def _run_chunk_kda_fwd(q, k, v, g, beta, scale, chunk_size, layout,
                       safe_gate, lower_bound, use_gate_in_kernel, a_log,
                       dt_bias, cu_seqlens, chunk_indices,
                       initial_state=None, state_v_first=False, epsilon=1e-6,
                       use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False,
                       allow_neg_eigval=False, use_exp2=True):
    """Run the shared Chunk KDA forward implementation."""
    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = _canonical_chunk_indices(cu_seqlens, chunk_size)
    q_head, k_head, v_head, g_head, beta_head = _canonicalize_chunk_kda_inputs(
        q, k, v, g, beta, layout
    )
    q_head, k_head, v_head, g_head, beta_head = _ensure_contiguous(
        q_head, k_head, v_head, g_head, beta_head
    )
    canonical_layout = "NTD" if len(q_head.shape) == 3 else "BNSD"
    result = _custom_ops.npu_chunk_kda_fwd(
        q_head, k_head, v_head, g_head, beta_head, scale, chunk_size,
        canonical_layout, True, safe_gate, lower_bound,
        use_gate_in_kernel, a_log, None if dt_bias is None else dt_bias.reshape(-1).contiguous(),
        initial_state, cu_seqlens,
        chunk_indices, state_v_first, epsilon, use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel, allow_neg_eigval, use_exp2
    )
    canonical_inputs = (q_head, k_head, v_head, g_head, beta_head)
    return result, canonical_inputs, chunk_indices


def _run_chunk_kda_bwd(q, k, v, beta, gk, aqk, akk, w, qg, kg, v_new, h,
                       d_o, scale, chunk_size, layout="BNSD", raw_g=None,
                       a_log=None, dt_bias=None, cu_seqlens=None,
                       chunk_indices=None, safe_gate=False,
                       use_gate_in_kernel=False, lower_bound=-5.0,
                       q_rstd=None, k_rstd=None, beta_eff=None,
                       use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False,
                       use_exp2=True):
    """Run backward with head-major qkv/caches and token-major gate inputs."""
    canonical_layout = "NTD" if len(q.shape) == 3 else "BNSD"
    raw_token = None if raw_g is None else _chunk_kda_head_to_token(raw_g, canonical_layout)
    beta_token = _chunk_kda_head_to_token(beta, canonical_layout)
    d_o = d_o.contiguous()
    head_axis = 0 if canonical_layout == "NTD" else 1
    heads = q.shape[head_axis]
    value_heads = v.shape[head_axis]
    if value_heads < heads or value_heads % heads != 0:
        raise ValueError("Chunk KDA requires HV >= H and HV % H == 0.")
    ratio = value_heads // heads
    q_kernel = q if ratio == 1 else ms.ops.repeat_interleave(q, ratio, axis=head_axis).contiguous()
    k_kernel = k if ratio == 1 else ms.ops.repeat_interleave(k, ratio, axis=head_axis).contiguous()
    if ratio != 1 and q_rstd is not None:
        q_rstd = ms.ops.repeat_interleave(q_rstd, ratio, axis=head_axis).contiguous()
        k_rstd = ms.ops.repeat_interleave(k_rstd, ratio, axis=head_axis).contiguous()
    key_dim = q.shape[-1]
    bias_head = None if dt_bias is None else dt_bias.reshape((value_heads, key_dim)).contiguous()
    outputs = _custom_ops.npu_chunk_kda_bwd(
        q_kernel, k_kernel, v, beta_token, gk, aqk, akk, w, qg, kg, v_new, h,
        d_o, raw_token, a_log, bias_head,
        cu_seqlens, chunk_indices, scale, chunk_size, safe_gate,
        use_gate_in_kernel, lower_bound, canonical_layout, q_rstd, k_rstd,
        beta_eff, use_beta_sigmoid_in_kernel, allow_neg_eigval, use_exp2
    )
    dq, dk, dv, db, dg, d_a, d_bias = outputs
    if ratio != 1:
        if canonical_layout == "BNSD":
            batch, _, tokens, dim = dq.shape
            dq = dq.reshape((batch, heads, ratio, tokens, dim)).sum(axis=2)
            dk = dk.reshape((batch, heads, ratio, tokens, dim)).sum(axis=2)
        else:
            _, tokens, dim = dq.shape
            dq = dq.reshape((heads, ratio, tokens, dim)).sum(axis=1)
            dk = dk.reshape((heads, ratio, tokens, dim)).sum(axis=1)
    dq, dk, dv = _restore_chunk_kda_qkv_gradients(dq, dk, dv, layout)
    dg, db = _restore_chunk_kda_token_gradients(dg, db, layout)
    if dt_bias is not None:
        d_bias = d_bias.reshape(dt_bias.shape)
    return dq, dk, dv, db, dg, d_a, d_bias


class NpuChunkKdaDFunction(DFunction):
    """Differentiable Chunk KDA wrapper for dense and packed layouts."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, scale, chunk_size, layout,
                output_final_state, safe_gate, lower_bound,
                use_gate_in_kernel, a_log, dt_bias, cu_seqlens,
                chunk_indices, epsilon, use_qk_l2norm_in_kernel,
                use_beta_sigmoid_in_kernel, allow_neg_eigval, use_exp2):
        """Run forward and retain the intermediates required by backward."""
        result, canonical_inputs, chunk_indices = _run_chunk_kda_fwd(
            q, k, v, g, beta, scale, chunk_size, layout,
            safe_gate, lower_bound, use_gate_in_kernel, a_log, dt_bias,
            cu_seqlens, chunk_indices, epsilon=epsilon,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval, use_exp2=use_exp2
        )
        q_head, k_head, v_head, g_head, beta_head = canonical_inputs
        saved = [q_head, k_head, v_head, beta_head, result[2], result[3], result[4],
                 result[5], result[7], result[8], result[9], result[10], g_head]
        if use_qk_l2norm_in_kernel:
            saved.extend(result[11:15])
        if use_beta_sigmoid_in_kernel:
            saved.append(result[15])
        if a_log is not None:
            saved.append(a_log)
        if dt_bias is not None:
            saved.append(dt_bias)
        ctx.save_for_backward(*saved)
        ctx.has_a_log = a_log is not None
        ctx.has_dt_bias = dt_bias is not None
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        ctx.layout = layout
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_indices = chunk_indices
        ctx.safe_gate = safe_gate
        ctx.lower_bound = lower_bound
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.epsilon = epsilon
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        ctx.allow_neg_eigval = allow_neg_eigval
        ctx.use_exp2 = use_exp2
        return result[0], result[1] if output_final_state else None

    @staticmethod
    def backward(ctx, *grad_outputs):
        """Run fused backward and reject unsupported final-state gradients."""
        grad_attn = grad_outputs[0]
        grad_state = grad_outputs[1] if len(grad_outputs) > 1 else None
        if grad_state is not None:
            raise RuntimeError(
                "Chunk KDA final_state is not differentiable in the current integration. "
                "Do not include final_state in the training loss."
            )
        if grad_attn is None:
            return (None,) * 21
        saved = ctx.saved_tensors
        q, k, v, beta, gk, aqk, akk, w, qg, kg, v_new, h, raw_g = saved[:13]
        index = 13
        q_rstd = k_rstd = beta_eff = None
        if ctx.use_qk_l2norm_in_kernel:
            q, k, q_rstd, k_rstd = saved[index:index + 4]
            index += 4
        if ctx.use_beta_sigmoid_in_kernel:
            beta_eff = saved[index]
            index += 1
        a_log = saved[index] if ctx.has_a_log else None
        index += int(ctx.has_a_log)
        dt_bias = saved[index] if ctx.has_dt_bias else None
        outputs = _run_chunk_kda_bwd(
            q, k, v, beta, gk, aqk, akk, w, qg, kg, v_new, h,
            grad_attn, ctx.scale, ctx.chunk_size,
            ctx.layout,
            raw_g=raw_g, a_log=a_log, dt_bias=dt_bias,
            cu_seqlens=ctx.cu_seqlens, chunk_indices=ctx.chunk_indices,
            safe_gate=ctx.safe_gate, use_gate_in_kernel=ctx.use_gate_in_kernel,
            lower_bound=ctx.lower_bound,
            q_rstd=q_rstd, k_rstd=k_rstd, beta_eff=beta_eff,
            use_beta_sigmoid_in_kernel=ctx.use_beta_sigmoid_in_kernel,
            allow_neg_eigval=ctx.allow_neg_eigval, use_exp2=ctx.use_exp2,
        )
        dq, dk, dv, db, dg, d_a, d_bias = outputs
        return (dq, dk, dv, dg, db, None, None, None, None, None,
                None, None, d_a if ctx.use_gate_in_kernel else None,
                d_bias if ctx.has_dt_bias else None, None, None, None,
                None, None, None, None)


def _chunk_kda_stage_prepare(inputs, options, mode):
    from hyper_parallel.custom_ops.experimental.experimental_ops import npu_chunk_kda_fwd_prepare  # pylint: disable=C0415
    q, k, v, g, beta, a_log, bias = inputs
    return npu_chunk_kda_fwd_prepare(
        q, k, v, g, beta, options["scale"], options["chunk_size"],
        a_log=a_log, dt_bias=bias.reshape(-1).contiguous(), cu_seqlens=options["cu_seqlens"],
        chunk_indices=options["chunk_indices"], epsilon=options["epsilon"],
        use_qk_l2norm_in_kernel=options["use_qk_l2norm_in_kernel"],
        use_gate_in_kernel=True, safe_gate=True, lower_bound=options["lower_bound"],
        use_beta_sigmoid_in_kernel=options["use_beta_sigmoid_in_kernel"],
        allow_neg_eigval=options["allow_neg_eigval"], backward_mode=mode,
    )


def _chunk_kda_stage_scan_forward(cache, h0, options):
    from hyper_parallel.custom_ops.experimental.experimental_ops import npu_chunk_kda_fwd_h  # pylint: disable=C0415
    return npu_chunk_kda_fwd_h(
        cache[6], cache[3], cache[4], gk=cache[0], initial_state=h0,
        output_final_state=True, chunk_size=options["chunk_size"],
        cu_seqlens=options["cu_seqlens"], chunk_indices=options["chunk_indices"],
    )


class _ChunkKdaStageFunction(DFunction):
    """Save/recompute relays with h0/dht/dh0 and K-first internal states."""

    @staticmethod
    def forward(ctx: Any, q: ms.Tensor, k: ms.Tensor, v: ms.Tensor, g: ms.Tensor,
                beta: ms.Tensor, a_log: ms.Tensor, bias: ms.Tensor,
                initial_state: ms.Tensor | None, options: dict) -> tuple:
        """Prepare local relays and optionally obtain the caller-supplied boundary state."""
        inputs = (q, k, v, g, beta, a_log, bias)
        cache = _chunk_kda_stage_prepare(inputs, options, "save" if options["disable_recompute"] else "none")
        h0 = initial_state
        h, vn, final = _chunk_kda_stage_scan_forward(cache, h0, options)
        from hyper_parallel.custom_ops.experimental.experimental_ops import npu_chunk_kda_fwd_finalize  # pylint: disable=C0415
        out = npu_chunk_kda_fwd_finalize(
            cache[7], cache[1], vn, h, output_layout="BNSD",
            cu_seqlens=options["cu_seqlens"], chunk_indices=options["chunk_indices"],
        )
        saved = dict(zip(("q", "k", "v", "g", "beta", "a", "bias"), inputs))
        if h0 is not None:
            saved["h0"] = h0
        if options["disable_recompute"]:
            saved.update({f"cache{i}": value for i, value in enumerate(cache) if value is not None})
            saved.update(h=h, vn=vn)
        ctx.names = tuple(saved)
        ctx.save_for_backward(*saved.values())
        ctx.options = options
        ctx.has_initial = initial_state is not None
        ctx.final_shape = final.shape
        return out, final if options["output_final_state"] else None

    @staticmethod
    def backward(ctx: Any, grad_out: ms.Tensor | None, grad_final: ms.Tensor | None = None) -> tuple:
        """Reconstruct or load relays, reverse the state scan, then finalize."""
        from mindspore import mint  # pylint: disable=C0415
        from hyper_parallel.custom_ops.experimental.experimental_ops import (  # pylint: disable=C0415
            npu_chunk_kda_bwd_prepare,
            npu_chunk_kda_bwd_dhu,
            npu_chunk_kda_bwd_finalize,
        )
        saved = dict(zip(ctx.names, ctx.saved_tensors))
        options = ctx.options
        inputs = tuple(saved[key] for key in ("q", "k", "v", "g", "beta", "a", "bias"))
        q, k, v, g, beta, a_log, bias = inputs
        h0 = saved.get("h0")
        if options["disable_recompute"]:
            cache = tuple(saved.get(f"cache{i}") for i in range(13))
            h, vn = saved["h"], saved["vn"]
        else:
            # Rebuild prepare + state relays; forward token caches are not retained.
            cache = _chunk_kda_stage_prepare(inputs, options, "save")
            h, vn, _ = _chunk_kda_stage_scan_forward(cache, h0, options)
        d_o = mint.zeros_like(v) if grad_out is None else grad_out.contiguous()
        metadata = {key: options[key] for key in ("cu_seqlens", "chunk_indices", "chunk_size")}
        da, dv_local, dq_raw = npu_chunk_kda_bwd_prepare(
            cache[1], vn, d_o, h,
            scale=options["scale"], **metadata,
        )
        relay_h0 = mint.zeros(ctx.final_shape, dtype=q.dtype) if h0 is None else h0.astype(q.dtype)
        dh, dh0, dv_scan = npu_chunk_kda_bwd_dhu(
            cache[5], cache[6], cache[3], d_o, dv_local, options["scale"],
            gk=cache[0], h0=relay_h0,
            dht=None if grad_final is None else grad_final.astype(q.dtype).contiguous(), **metadata,
        )
        norm = options["use_qk_l2norm_in_kernel"]
        sigmoid = options["use_beta_sigmoid_in_kernel"]
        dq, dk, dv, dbeta, dg, d_a, d_bias = npu_chunk_kda_bwd_finalize(
            cache[8] if norm else q, cache[9] if norm else k, v, cache[0], g,
            cache[12] if sigmoid else beta, a_log, bias.reshape(v.shape[1], q.shape[-1]).contiguous(),
            cache[2], vn, h, dh, dv_scan, da, dq_raw, scale=options["scale"],
            lower_bound=options["lower_bound"], q_rstd=cache[10] if norm else None,
            k_rstd=cache[11] if norm else None, use_beta_sigmoid_in_kernel=sigmoid,
            allow_neg_eigval=options["allow_neg_eigval"], **metadata,
        )
        d_bias = d_bias.reshape(bias.shape)
        dh0 = dh0.astype(h0.dtype) if ctx.has_initial else None
        return dq, dk, dv, dg, dbeta, d_a, d_bias, dh0, None


def _chunk_kda_head_major(tensor, layout, scalar=False):
    if layout == "BSND":
        return tensor.transpose((0, 2, 1) if scalar else (0, 2, 1, 3)).contiguous()
    if layout == "TND":
        tensor = tensor.transpose((1, 0) if scalar else (1, 0, 2))
    if layout in ("TND", "NTD"):
        tensor = tensor.expand_dims(0)
    return tensor.contiguous()


def run_chunk_kda_stages(
        q: ms.Tensor, k: ms.Tensor, v: ms.Tensor, g: ms.Tensor, beta: ms.Tensor,
        scale: float, chunk_size: int = 64, *, layout: str = "BNSD",
        output_final_state: bool = False, safe_gate: bool = False, lower_bound: float = -5.,
        use_gate_in_kernel: bool = True, a_log: ms.Tensor | None = None,
        dt_bias: ms.Tensor | None = None, cu_seqlens: list | None = None,
        chunk_indices: list | None = None, initial_state: ms.Tensor | None = None,
        disable_recompute: bool = True, state_v_first: bool = False, epsilon: float = 1e-6,
        use_qk_l2norm_in_kernel: bool = False, use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False, use_exp2: bool = True) -> tuple:
    """Run the state-aware local training path assembled from explicit KDA stages.

    This local adapter only handles mathematical tensors and boundary states.
    Parallelization and parameter-gradient reductions belong to the caller.
    """
    from mindspore import mint  # pylint: disable=C0415
    # Keep only adapter-specific layout/GQA guards here; FLA validates kernel inputs.
    if not safe_gate or not use_gate_in_kernel or not use_exp2 or a_log is None:
        raise ValueError("State-aware KDA stages require safe_gate/use_gate_in_kernel/use_exp2=True and a_log.")
    if layout not in ("BNSD", "BSND", "NTD", "TND"):
        raise ValueError("layout must be BNSD, BSND, NTD or TND.")
    packed = len(q.shape) == 3
    if packed != (layout in ("NTD", "TND")):
        raise ValueError("rank-3 uses NTD/TND; rank-4 uses BNSD/BSND.")
    q, k, v, g = (_chunk_kda_head_major(tensor, layout) for tensor in (q, k, v, g))
    beta = _chunk_kda_head_major(beta, layout, scalar=True)
    if q.shape[1] != v.shape[1]:
        if v.shape[1] % q.shape[1]:
            raise ValueError("value heads must be a multiple of query/key heads.")
        ratio = v.shape[1] // q.shape[1]
        q, k = (mint.repeat_interleave(tensor, ratio, dim=1) for tensor in (q, k))
    if dt_bias is None:
        dt_bias = mint.zeros((v.shape[1], q.shape[-1]), dtype=ms.float32)
    if initial_state is not None and state_v_first:
        initial_state = initial_state.swapaxes(-1, -2).contiguous()
    options = {"scale": scale, "chunk_size": chunk_size, "output_final_state": output_final_state,
               "lower_bound": lower_bound, "cu_seqlens": cu_seqlens, "chunk_indices": chunk_indices,
               "disable_recompute": disable_recompute, "epsilon": epsilon,
               "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
               "use_beta_sigmoid_in_kernel": use_beta_sigmoid_in_kernel, "allow_neg_eigval": allow_neg_eigval}
    out, final = _ChunkKdaStageFunction.apply(q, k, v, g, beta, a_log, dt_bias, initial_state, options)
    out = out.squeeze(0).transpose(1, 0, 2) if packed else out.transpose(0, 2, 1, 3)
    if final is not None and state_v_first:
        final = final.swapaxes(-1, -2)
    return out, final


_INDEX_POOL_BUILD_LOCK = Lock()


def _index_pool_op(name: str):
    """Resolve only the requested binding, including on partially upgraded extensions."""
    op = getattr(_custom_ops, name, None)
    if op is not None:
        return op
    # Other callers may have rebuilt the extension while we waited.
    with _INDEX_POOL_BUILD_LOCK:
        op = getattr(_custom_ops, name, None)
        if op is not None:
            return op
        if os.environ.get("HP_CUSTOM_OPS_NO_AUTO_REBUILD") == "1":
            raise RuntimeError(
                f"Missing IndexPool binding {name}. HP_CUSTOM_OPS_NO_AUTO_REBUILD=1 disables automatic "
                "rebuilding. Prebuild the HyperParallel MindSpore extension before launching the job."
            )
        op = getattr(rebuild_custom_ops(), name, None)
        if op is None:
            raise RuntimeError(
                f"Rebuilt HyperParallel MindSpore extension still lacks {name}. "
                "Check the installed HyperParallel sources and restart with the updated extension."
            )
        return op


def _dense_mla_probs(query: ms.Tensor, key: ms.Tensor, lse: ms.Tensor, scale: float) -> ms.Tensor:
    """Use the A2/A3 packed-row schedule only for eligible single-document blocks."""
    rows, heads, _ = query.shape
    # Match canPackDense in SparseFlashMlaSoftmaxL1Norm. The document has already
    # been sliced, so an extra batch dimension cannot mix packed TND documents.
    if 0 < heads <= 64 and 64 % heads == 0 and rows * heads >= 512:
        packed = _index_pool_op("npu_index_pool_dense_mla_bsnd")
        return packed(query[None], key[None], lse[None], scale)[0]
    cu_q = ms.Tensor([0, rows], ms.int32)
    cu_k = ms.Tensor([0, key.shape[0]], ms.int32)
    return _index_pool_op("npu_index_pool_dense_mla_teacher")(query, key, lse, cu_q, cu_k, scale)


def _dense_mla_target(query: ms.Tensor, key: ms.Tensor, maximum: ms.Tensor, denominator: ms.Tensor,
                      pool_size: int, scale: float) -> ms.Tensor:
    """Recover full-domain FA probabilities and normalize only complete visible pools."""
    rows, prefix = query.shape[0], key.shape[0]
    if not 0 < rows <= prefix or not 0 < pool_size <= prefix:
        raise ValueError("Dense MLA requires a nonempty query suffix and at least one complete key pool.")
    pools = prefix // pool_size
    lse = maximum.float() + ms.mint.log(denominator.float())
    lse = ms.mint.permute(lse, (2, 1, 0)).contiguous()
    probs = _dense_mla_probs(query, key, lse, scale)
    mass = ms.mint.sum(probs[:, 0, :pools * pool_size].reshape(rows, pools, pool_size), dim=-1)
    visible = ms.mint.arange(prefix - rows + 1, prefix + 1, dtype=ms.int32)
    ends = ms.mint.arange(1, pools + 1, dtype=ms.int32) * pool_size
    # The unmasked BSND kernel may overflow on future logits. Select zero
    # instead of multiplying by zero, which would leave NaNs in the row sum.
    mass = ms.mint.where(ends[None, :] <= visible[:, None], mass, 0.0)
    return mass / ms.mint.clamp(ms.mint.sum(mass, dim=-1, keepdim=True), min=1e-20)


def npu_index_pool_dense_kl_teacher_block(
    query: ms.Tensor, key: ms.Tensor, weights: ms.Tensor, teacher_query: ms.Tensor, teacher_key: ms.Tensor,
    maximum: ms.Tensor, denominator: ms.Tensor, pool_size: int, scale: float, pool_block: int,
) -> tuple[ms.Tensor, ms.Tensor, ms.Tensor, ms.Tensor]:
    """Produce and consume the pooled teacher for one document-local query suffix."""
    if teacher_key.shape[1:] == (1, 576):
        if pool_size <= 0 or teacher_query.shape[-1] != 576 or key.shape[0] != teacher_key.shape[0] // pool_size:
            raise ValueError("Dense MLA requires D576 queries and one Student key per complete pool.")
        target = _dense_mla_target(teacher_query, teacher_key, maximum, denominator, pool_size, scale)
        return _index_pool_op("npu_index_pool_kl_from_teacher")(
            query, key, weights, target, teacher_key.shape[0], pool_size, pool_block,
        )
    return _index_pool_op("npu_index_pool_dense_kl_teacher_block")(
        query, key, weights, teacher_query, teacher_key, maximum, denominator, pool_size, scale, pool_block,
    )


def npu_pool_key_indexer(query: ms.Tensor, key: ms.Tensor, weights: ms.Tensor,
                         tail_count: int, topk: int, pool_size: int) -> ms.Tensor:
    """Select token indices using the local BSND PoolKeyIndexer V2 vendor operator."""
    if query.ndim != 4 or key.ndim != 4 or weights.shape != query.shape[:3]:
        raise ValueError("PoolKeyIndexer expects BSND query/key and BSN weights.")
    if topk <= 0 or pool_size <= 0 or topk % pool_size or not 0 <= tail_count < pool_size:
        raise ValueError("PoolKeyIndexer requires a positive divisible budget and a valid per-sample tail.")
    uncached = _index_pool_op("npu_pool_key_indexer_uncached")
    query, key, weights = _ensure_contiguous(query, key, weights)
    # PoolKeyIndexer checks the batch stride even for B=1. A prefix of a
    # gathered bank can be contiguous to MindSpore but retain a singleton stride.
    if key.stride(0) != key.shape[1] * key.shape[2] * key.shape[3]:
        key = key + 0
    return uncached(query, key, weights, tail_count, topk, pool_size)


def npu_index_pool_sparse_teacher(
    query: ms.Tensor, key: ms.Tensor, lse: ms.Tensor, indices: ms.Tensor, lengths: ms.Tensor,
    cu_q: Optional[ms.Tensor], cu_k: Optional[ms.Tensor], scale: float, max_k: int,
) -> ms.Tensor:
    """Return per-token FP32 head means using the arch22 D576 teacher patch."""
    if (cu_q is None) != (cu_k is None):
        raise ValueError("Pass both cumulative lengths for TND or neither for BSND.")
    if query.shape[-1] != 576 or key.shape[-2:] != (1, 576) or not 1 <= query.shape[-2] <= 128:
        raise ValueError("IndexPool sparse teacher expects D=576, one KV head and 1-128 query heads.")
    return _index_pool_op("npu_index_pool_sparse_teacher")(
        query.contiguous(), key.contiguous(), lse.contiguous(), indices.contiguous(), lengths.contiguous(),
        cu_q, cu_k, scale, max_k,
    )


class NpuPoolKeyIndexerDFunction(DFunction):
    """Select locally after the CP style has prepared the causal bank."""

    @staticmethod
    def forward(ctx: Any, *args: Any) -> ms.Tensor:
        """Dispatch the uncached selector."""
        return npu_pool_key_indexer(*args)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple:
        """Discrete routes carry no gradients."""
        return (None,) * 6


class NpuIndexPoolSparseTeacherDFunction(DFunction):
    """Reconstruct a detached Teacher from this attention block."""

    @staticmethod
    def forward(ctx: Any, *args: Any) -> ms.Tensor:
        """Return per-token probabilities."""
        return npu_index_pool_sparse_teacher(*args)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple:
        """Teacher supervision does not differentiate the trunk."""
        return (None,) * 9


class NpuIndexPoolDenseKLTeacherBlockDFunction(DFunction):
    """Expose a local loss and its explicit Student gradients."""

    @staticmethod
    def forward(ctx: Any, *args: Any) -> tuple:
        """Save the gradients of this query block for the loss output."""
        result = npu_index_pool_dense_kl_teacher_block(*args)
        ctx.input_dtypes = tuple(x.dtype for x in args[:3])
        ctx.save_for_backward(*result[1:])
        return result

    @staticmethod
    def backward(ctx: Any, grad_loss: ms.Tensor, *grad_outputs: Any) -> tuple:
        """Scale Student gradients without differentiating the Teacher."""
        grads = tuple((x * grad_loss).astype(dtype) for x, dtype in zip(ctx.saved_tensors, ctx.input_dtypes))
        return (*grads, None, None, None, None, None, None, None)
