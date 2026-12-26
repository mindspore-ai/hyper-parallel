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
"""Built-in shape-only FakeTensor kernel implementations for dry-run.

Every kernel below derives output shapes and dtypes only; gradients mirror the
differentiated forward inputs without copying values or launching device work.
"""

from typing import Any, Optional

import torch
from torch._subclasses import fake_impls

from hyper_parallel.components.ops.impl.dsa import _lightning_indexer as lightning_indexer_ops
from hyper_parallel.components.ops.impl.dsa import _sparse_flash_mla as sparse_flash_mla_ops
from hyper_parallel.tools.dryrun.ops.registry import (
    register_fake_ops,
    register_lazy_op_loader,
)


# ---------------------------------------------------------------------------
# Host memory kernels
# ---------------------------------------------------------------------------

def pin_memory_fake(self: torch.Tensor, device: Optional[Any] = None) -> torch.Tensor:
    """Derive shape for ``aten::_pin_memory`` without touching a live device runtime.

    Logically a pinned mirror occupies the same host bytes as a regular CPU tensor.
    """
    del device
    return torch.empty_like(self)


HOST_FAKE_KERNELS = {
    "aten::_pin_memory": pin_memory_fake,
}


# ---------------------------------------------------------------------------
# Ascend custom operator kernels
# ---------------------------------------------------------------------------

def sparse_attention_grad_fake(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sparse_indices: Any,
        d_out: Any,
        out: Any,
        softmax_max: Any,
        softmax_sum: Any,
        scale_value: float,
        sparse_block_size: int,
        query_rope: Optional[torch.Tensor] = None,
        key_rope: Optional[torch.Tensor] = None,
        actual_seq_qlen: Any = None,
        actual_seq_kvlen: Any = None,
        layout: str = "BSND",
        sparse_mode: int = 3,
        pre_tokens: int = 9223372036854775807,
        next_tokens: int = 9223372036854775807,
        attention_mode: int = 0,
        deterministic: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Gradients of query/key/value/rope mirror the forward inputs."""
    del (
        sparse_indices, d_out, out, softmax_max, softmax_sum, scale_value,
        sparse_block_size, actual_seq_qlen, actual_seq_kvlen, layout,
        sparse_mode, pre_tokens, next_tokens, attention_mode, deterministic,
    )
    grad_query_rope = (
        torch.empty_like(query_rope) if query_rope is not None else torch.empty_like(query)
    )
    grad_key_rope = (
        torch.empty_like(key_rope) if key_rope is not None else torch.empty_like(key)
    )
    return (
        torch.empty_like(query),
        torch.empty_like(key),
        torch.empty_like(value),
        grad_query_rope,
        grad_key_rope,
    )


def indexer_kl_loss_grad_fake(
        query: torch.Tensor,
        key: torch.Tensor,
        query_index: torch.Tensor,
        key_index: torch.Tensor,
        weights: torch.Tensor,
        sparse_indices: Any,
        softmax_max: Any,
        softmax_sum: Any,
        scale_value: float,
        query_rope: Optional[torch.Tensor] = None,
        key_rope: Optional[torch.Tensor] = None,
        actual_seq_qlen: Any = None,
        actual_seq_klen: Any = None,
        layout: str = "BSND",
        sparse_mode: int = 3,
        pre_tokens: int = 2147483647,
        next_tokens: int = 2147483647,
        deterministic: bool = False,
        sparse_block_size: int = 1,
) -> tuple[torch.Tensor, ...]:
    """Indexer gradients mirror their weights; the inner loss is scalar."""
    del (
        query, key, sparse_indices, softmax_max, softmax_sum, scale_value,
        query_rope, key_rope, actual_seq_qlen, actual_seq_klen, layout,
        sparse_mode, pre_tokens, next_tokens, deterministic, sparse_block_size,
    )
    return (
        torch.empty_like(query_index),
        torch.empty_like(key_index),
        torch.empty_like(weights),
        torch.empty((), dtype=torch.float32, device=weights.device),
    )


def mhc_pre_grad_fake(
        x: torch.Tensor,
        phi: torch.Tensor,
        alpha: torch.Tensor,
        h_in_grad: Any,
        h_post_grad: Any,
        h_comb_before_grad: Any,
        inv_rms: Any,
        mm_res: Any,
        h_pre: Any,
        h_post: Any,
        gamma: Optional[torch.Tensor] = None,
        hc_eps: float = 1.0e-6,
        grad_x_post: Any = None,
) -> tuple[torch.Tensor, ...]:
    """Gradients follow ``(x, phi, alpha, beta, gamma)`` of the forward."""
    del (
        h_in_grad, h_post_grad, h_comb_before_grad, inv_rms, mm_res,
        h_pre, h_post, hc_eps, grad_x_post,
    )
    grad_gamma = (
        torch.empty_like(gamma) if gamma is not None else torch.empty_like(alpha)
    )
    return (
        torch.empty_like(x),
        torch.empty_like(phi),
        torch.empty_like(alpha),
        torch.empty((phi.shape[0],), dtype=alpha.dtype, device=alpha.device),
        grad_gamma,
    )


def flash_attention_score_enhance_fake(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        head_num: int,
        input_layout: str,
        pse: Any = None,
        padding_mask: Any = None,
        atten_mask: Any = None,
        sink_tensor: Any = None,
        query_rope: Any = None,
        key_rope: Any = None,
        scale: float = 1.0,
        keep_prob: float = 1.0,
        pre_tokens: int = 2147483647,
        next_tokens: int = 2147483647,
        inner_precise: int = 0,
        prefix: Any = None,
        actual_seq_qlen: Any = None,
        actual_seq_kvlen: Any = None,
        sparse_mode: int = 0,
        sink_num: int = 0,
        pse_type: int = 1,
        softmaxOutLayout: str = "",  # pylint: disable=invalid-name
        q_start_idx: Any = None,
        kv_start_idx: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attention output matches the query; LSE carries per-head scalars."""
    del (
        key, value, pse, padding_mask, atten_mask, sink_tensor, query_rope,
        key_rope, scale, keep_prob, pre_tokens, next_tokens, inner_precise,
        prefix, actual_seq_qlen, actual_seq_kvlen, sparse_mode, sink_num,
        pse_type, softmaxOutLayout, q_start_idx, kv_start_idx,
    )
    if input_layout == "TND":
        tokens = query.shape[0]
    elif input_layout == "BNSD":
        tokens = query.shape[0] * query.shape[2]
    else:
        tokens = query.shape[0] * query.shape[1]
    lse_shape = (head_num, int(tokens), 8)
    device = query.device
    return (
        torch.empty_like(query),
        torch.empty(lse_shape, dtype=torch.float32, device=device),
        torch.empty(lse_shape, dtype=torch.float32, device=device),
    )


def flash_attention_score_grad_enhance_fake(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        dy: torch.Tensor,
        head_num: int,
        input_layout: str,
        pse: Optional[torch.Tensor] = None,
        padding_mask: Any = None,
        atten_mask: Any = None,
        softmax_max: Any = None,
        softmax_sum: Any = None,
        softmax_in: Any = None,
        attention_in: Any = None,
        sink_tensor: Optional[torch.Tensor] = None,
        query_rope: Any = None,
        key_rope: Any = None,
        scale_value: float = 1.0,
        keep_prob: float = 1.0,
        pre_tokens: int = 2147483647,
        next_tokens: int = 2147483647,
        inner_precise: int = 0,
        prefix: Any = None,
        actual_seq_qlen: Any = None,
        actual_seq_kvlen: Any = None,
        sparse_mode: int = 0,
        sink_num: int = 0,
        pse_type: int = 1,
        softmaxInLayout: str = "",  # pylint: disable=invalid-name
        q_start_idx: Any = None,
        kv_start_idx: Any = None,
) -> tuple[Optional[torch.Tensor], ...]:
    """Attention backward mirrors query, key, value, and optional pse/sink."""
    del (
        dy, head_num, input_layout, padding_mask, atten_mask, softmax_max,
        softmax_sum, softmax_in, attention_in, query_rope, key_rope,
        scale_value, keep_prob, pre_tokens, next_tokens, inner_precise,
        prefix, actual_seq_qlen, actual_seq_kvlen, sparse_mode, sink_num,
        pse_type, softmaxInLayout, q_start_idx, kv_start_idx,
    )
    grad_pse = torch.empty_like(pse) if pse is not None else None
    grad_sink = torch.empty_like(sink_tensor) if sink_tensor is not None else None
    return (
        torch.empty_like(query),
        torch.empty_like(key),
        torch.empty_like(value),
        grad_pse,
        grad_sink,
    )


CUSTOM_FAKE_KERNELS = {
    "custom::npu_sparse_flash_attention_grad_enhance": sparse_attention_grad_fake,
    "custom::npu_sparse_lightning_indexer_grad_kl_loss_enhance": indexer_kl_loss_grad_fake,
    "custom::npu_manifold_constrained_hyper_connection_pre_grad": mhc_pre_grad_fake,
    "custom::npu_flash_attention_score_enhance": flash_attention_score_enhance_fake,
    "custom::npu_flash_attention_score_grad_enhance": flash_attention_score_grad_enhance_fake,
}


# ---------------------------------------------------------------------------
# CANN transformer operator kernels
# ---------------------------------------------------------------------------

def cann_sparse_mla_metadata_fake(
        num_heads_q: int,
        num_heads_kv: int,
        head_dim: int,
        **kwargs: Any,
) -> torch.Tensor:
    """Derive shape for ``cann_ops_transformer::sparse_flash_mla_metadata``."""
    del num_heads_q, num_heads_kv, head_dim, kwargs
    return torch.empty((1,), device="meta", dtype=torch.int64)


def cann_sparse_mla_forward_fake(
        q: torch.Tensor,
        *,
        return_softmax_lse: bool = False,
        layout_q: str = "BSND",
        **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive output and LSE shapes for ``cann_ops_transformer::sparse_flash_mla``."""
    raw = kwargs.get("ori_kv")
    kv_heads = q.shape[-2] if raw is None else raw.shape[-2]
    groups = q.shape[-2] // kv_heads
    if not return_softmax_lse:
        lse_shape = ()
    elif layout_q == "TND":
        lse_shape = (kv_heads, q.shape[0], groups)
    else:
        lse_shape = (q.shape[0], kv_heads, q.shape[1], groups)
    return torch.empty_like(q), q.new_empty(lse_shape, dtype=torch.float32)


def cann_sparse_mla_backward_fake(
        q: torch.Tensor,
        dout: torch.Tensor,
        attn_out: torch.Tensor,
        softmax_lse: torch.Tensor,
        *,
        ori_kv: Optional[torch.Tensor] = None,
        cmp_kv: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
        **kwargs: Any,
) -> tuple[torch.Tensor, ...]:
    """Derive gradient shapes for ``cann_ops_transformer::sparse_flash_mla_grad``."""
    del dout, attn_out, softmax_lse, kwargs
    empty = q.new_empty((0,))
    return (
        torch.empty_like(q),
        torch.empty_like(ori_kv) if ori_kv is not None else empty,
        torch.empty_like(cmp_kv) if cmp_kv is not None else empty,
        torch.empty_like(sinks) if sinks is not None else empty,
        empty,
        empty,
    )


def cann_lightning_indexer_metadata_fake(
        num_heads_q: int,
        num_heads_k: int,
        head_dim: int,
        topk: int,
        **kwargs: Any,
) -> torch.Tensor:
    """Derive shape for ``cann_ops_transformer::lightning_indexer_metadata``."""
    del num_heads_q, num_heads_k, head_dim, topk, kwargs
    return torch.empty((1,), device="meta", dtype=torch.int64)


def cann_lightning_indexer_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        topk: int,
        *,
        layout_q: str = "BSND",
        **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive index and auxiliary shapes for ``cann_ops_transformer::lightning_indexer``."""
    del k, weights, kwargs
    if layout_q == "TND":
        indices_shape = (q.shape[0], 1, topk)
    else:
        indices_shape = (q.shape[0], q.shape[1], 1, topk)
    indices = torch.empty(indices_shape, device=q.device, dtype=torch.int32)
    auxiliary = torch.empty(indices_shape, device=q.device, dtype=torch.float32)
    return indices, auxiliary


CANN_FAKE_KERNELS = {
    "cann_ops_transformer::sparse_flash_mla_metadata": cann_sparse_mla_metadata_fake,
    "cann_ops_transformer::sparse_flash_mla": cann_sparse_mla_forward_fake,
    "cann_ops_transformer::sparse_flash_mla_grad": cann_sparse_mla_backward_fake,
    "cann_ops_transformer::lightning_indexer_metadata": cann_lightning_indexer_metadata_fake,
    "cann_ops_transformer::lightning_indexer": cann_lightning_indexer_fake,
}

_CANN_LAZY_LOADERS = (
    (sparse_flash_mla_ops, "_load_attention_ops"),
    (lightning_indexer_ops, "_load_indexer_op"),
    (lightning_indexer_ops, "_load_indexer_metadata_op"),
)


def _cann_mla_fake_dispatch(mode, op, q, **kwargs):
    """Use integer group sizes for CANN 9.1, whose Meta kernel divides head counts with /."""
    del op  # FakeTensor dispatch passes the registered operator before its tensor arguments.
    with mode:
        return cann_sparse_mla_forward_fake(q, **kwargs)


def register_cann_fake_ops() -> None:
    """Register shape-only fake kernels for loaded CANN sparse-attention operators."""
    register_fake_ops(CANN_FAKE_KERNELS, allow_missing=True, allow_existing=True)
    packet = getattr(torch.ops.cann_ops_transformer, "sparse_flash_mla", None)
    if packet is not None and packet.default not in fake_impls.op_implementations_dict:
        fake_impls.register_op_impl(packet.default)(_cann_mla_fake_dispatch)


def register_builtin_fake_ops() -> None:
    """Register all built-in host, Ascend custom, and CANN fake kernels."""
    for module, attr_name in _CANN_LAZY_LOADERS:
        register_lazy_op_loader(module, attr_name, register_cann_fake_ops)
    register_fake_ops(HOST_FAKE_KERNELS, allow_missing=False, allow_existing=True)
    register_fake_ops(CUSTOM_FAKE_KERNELS, allow_missing=True, allow_existing=True)
    register_cann_fake_ops()


__all__ = [
    "CANN_FAKE_KERNELS",
    "CUSTOM_FAKE_KERNELS",
    "HOST_FAKE_KERNELS",
    "cann_lightning_indexer_fake",
    "cann_lightning_indexer_metadata_fake",
    "cann_sparse_mla_backward_fake",
    "cann_sparse_mla_forward_fake",
    "cann_sparse_mla_metadata_fake",
    "flash_attention_score_enhance_fake",
    "flash_attention_score_grad_enhance_fake",
    "indexer_kl_loss_grad_fake",
    "mhc_pre_grad_fake",
    "pin_memory_fake",
    "register_builtin_fake_ops",
    "register_cann_fake_ops",
    "sparse_attention_grad_fake",
]
