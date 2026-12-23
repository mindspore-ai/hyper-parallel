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
"""Local selected-key mass for compressed sparse attention, before TP reduction."""

from __future__ import annotations

from functools import lru_cache, partial
from typing import Protocol

import torch

from hyper_parallel.components.ops.impl.dsa._utils import selected_mass, teacher_bank
from hyper_parallel.components.csa_layout import CSATNDPlan

from .._dependency import require_package, require_symbol
from ..factory import _select_for_call
from ..registry import OpRegistry
from ..spec import OpSpec


class CompressedSparseTeacherFn(Protocol):
    """Detached local head sum over selected compressed keys with per-head sinks."""

    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, indices: torch.Tensor, sinks: torch.Tensor,
        *, scale: float, ratio: int, residual: int, query_chunk_size: int, sequence_layout: CSATNDPlan | None,
    ) -> torch.Tensor:
        """Return unnormalized FP32 teacher mass on this rank."""


COMPRESSED_SPARSE_TEACHER = OpSpec[CompressedSparseTeacherFn](config_key="compressed_sparse_teacher")
_LSE_QUERY_BLOCK = 2048


def compressed_sparse_teacher(
    query: torch.Tensor, key: torch.Tensor, indices: torch.Tensor, sinks: torch.Tensor,
    *, scale: float, ratio: int, residual: int = 0, query_chunk_size: int = 256,
    sequence_layout: CSATNDPlan | None = None,
) -> torch.Tensor:
    """Sum selected compressed-key probabilities over the local main heads.

    Args:
        query: Main queries [B,H,Q,D] in compact document order.
        key: Compressed key bank [B,K,D] of nonempty document prefixes.
        indices: Sorted document-local IDs [B,Q,S], with trailing -1 padding.
            Each row contains the top min(S, visible keys) causal selections.
        sinks: One sink logit per local query head.
        scale: Dot-product scale.
        ratio: Raw tokens per compressed key.
        residual: Incomplete group size at the end of a single prefix.
        query_chunk_size: Maximum number of rows in a native score tile.
        sequence_layout: Compact packed lengths and per-document residuals, with B=1.

    Returns:
        Detached FP32 tensor [B,Q,S]. Invalid slots have zero mass.

    Notes:
        Each head normalizes over its selected keys and its sink, excluding the
        raw sliding window. The caller sums TP contributions before normalizing rows.
    """
    _validate_tensors(query, key, indices, sinks)
    if ratio <= 0 or query_chunk_size <= 0 or not 0 <= residual < ratio:
        raise ValueError("Invalid compression ratio, residual or query chunk size")
    if sequence_layout is not None:
        sequence_layout.validate_shape(query.transpose(1, 2), key)
        if any(q > k * ratio + r for q, k, r in zip(
                sequence_layout.q_lengths, sequence_layout.k_lengths, sequence_layout.residuals)):
            raise ValueError("A packed query span exceeds its causal prefix")
        if residual or any(not 0 <= r < ratio for r in sequence_layout.residuals):
            raise ValueError("Packed teachers require valid per-document residuals only")
    elif query.shape[2] > key.shape[1] * ratio + residual:
        raise ValueError("Query length exceeds its causal prefix")
    operation = _select_for_call(COMPRESSED_SPARSE_TEACHER, device=query.device)
    with torch.no_grad(), torch.autocast(device_type=query.device.type, enabled=False):
        return operation(query, key, indices, sinks, scale=scale, ratio=ratio, residual=residual,
                         query_chunk_size=query_chunk_size, sequence_layout=sequence_layout)


def _validate_tensors(query, key, indices, sinks):
    """Check backend-independent tensor metadata without copying routes to the host."""
    if query.ndim != 4 or key.ndim != 3 or key.shape[0] != query.shape[0] or key.shape[2] != query.shape[3]:
        raise ValueError("compressed_sparse_teacher requires BHQD queries and BKD keys")
    if min(*query.shape, key.shape[1]) < 1 or sinks.shape != (query.shape[1],):
        raise ValueError("Use nonempty compressed prefixes and one sink per query head")
    if indices.ndim != 3 or indices.shape[:2] != (query.shape[0], query.shape[2]) or not indices.shape[2]:
        raise ValueError("Expected selected IDs with shape [B,Q,S] and positive capacity")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Selected IDs must be int32 or int64")
    if any(t.device != query.device for t in (key, indices, sinks)):
        raise ValueError("Teacher inputs must share a device")
    if not all(t.is_floating_point() for t in (query, key, sinks)):
        raise ValueError("Teacher queries, keys and sinks must be floating point")


def _native(query, key, indices, sinks, *, scale, ratio, residual, query_chunk_size, sequence_layout):
    """Retain the bounded FP32 reference on every device."""
    if sequence_layout is None:
        return _native_document(query, key, indices, sinks, scale, ratio, residual, query_chunk_size)
    parts = []
    q_start = k_start = 0
    for q_len, k_len, tail in zip(sequence_layout.q_lengths, sequence_layout.k_lengths, sequence_layout.residuals):
        rows = slice(q_start, q_start + q_len)
        parts.append(_native_document(query[:, :, rows], key[:, k_start:k_start + k_len], indices[:, rows],
                                      sinks, scale, ratio, tail, query_chunk_size))
        q_start += q_len
        k_start += k_len
    return torch.cat(parts, dim=1)


def _native_document(query, key, indices, sinks, scale, ratio, residual, chunk_size):
    """Compute a dense prefix only while every causal key must be selected."""
    batch, heads, length, _ = query.shape
    width = indices.shape[-1]
    offset = key.shape[1] * ratio + residual - length
    prefix_rows = min(length, max(0, ratio * width - 1 - offset))
    target = query.new_zeros(indices.shape, dtype=torch.float32)
    max_keys = min(key.shape[1], (offset + prefix_rows) // ratio) if prefix_rows else 0
    if max_keys:
        prefix = key[:, :max_keys].float()
        counts = (torch.arange(prefix_rows, device=query.device) + offset + 1) // ratio
        valid = torch.arange(max_keys, device=query.device)[None, :] < counts[:, None]
        for start in range(0, prefix_rows, chunk_size):
            end = min(start + chunk_size, prefix_rows)
            scores = torch.einsum("bhqd,bkd->bhqk", query[:, :, start:end].float(), prefix) * scale
            mask = valid[None, None, start:end]
            scores.masked_fill_(~mask, -1.0e9)
            sink = sinks.float().view(1, -1, 1, 1).expand(batch, heads, end - start, 1)
            probability = torch.cat((scores, sink), -1).softmax(-1)[..., :-1]
            target[:, start:end, :max_keys] = probability.masked_fill(~mask, 0).sum(1)
            del scores, sink, probability
        del prefix
    # Reuse a bounded FP32 bank across Q chunks within this teacher call.
    # Larger banks remain in their input dtype and are converted only
    # after selected-key gathering; never retain activation caches across
    # layers or training steps.
    bank = teacher_bank(key, batch * (length - prefix_rows) * width)
    for start in range(prefix_rows, length, chunk_size):
        end = min(start + chunk_size, length)
        target[:, start:end] = selected_mass(
            query[:, :, start:end], bank, indices[:, start:end], sinks, scale,
        )
    return target


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _flat_lse_layout(q_lengths, k_lengths, device):
    """Translate explicit routes into a single compact bank without copying a long CP prefix."""
    q_total, k_total = sum(q_lengths), sum(k_lengths)
    starts = torch.tensor(k_lengths, device=device, dtype=torch.int32)
    starts = starts.cumsum(0, dtype=torch.int32) - starts
    counts = torch.tensor(q_lengths, device=device, dtype=torch.long)
    offsets = torch.repeat_interleave(starts, counts, output_size=q_total)
    cu_q = torch.tensor([0, q_total], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, max(q_total, k_total)], device=device, dtype=torch.int32)
    return cu_q, cu_k, offsets.view(-1, 1, 1)


def _selected_lse(kernels, query, key, tokens, lengths, sinks, scale, plan=None):
    """Include each head's sink and exclude the raw sliding window."""
    forward, metadata_op = kernels[:2]
    heads, dim = query.shape[-2:]
    if plan is None:
        batch, length = query.shape[:2]
        max_key = max(length, key.shape[1])
        layout = {"layout_q": "BSND", "layout_kv": "BSND"}
    else:
        batch, length, max_key = len(plan.q_lengths), max(plan.q_lengths), max(plan.k_lengths)
        cu_q, cu_k = plan.cumulative(query.device, torch.int32)
        if any(q > k for q, k in zip(plan.q_lengths, plan.k_lengths)):
            # A2 can skip leading queries on short physical banks. Explicit routes
            # already enforce document membership. Pad at most one local Q span.
            cu_q, cu_k, offsets = _flat_lse_layout(plan.q_lengths, plan.k_lengths, query.device)
            tokens = tokens + offsets
            batch, length = 1, query.shape[0]
            max_key = max(length, key.shape[0])
        layout = {"layout_q": "TND", "layout_kv": "TND", "cu_seqlens_q": cu_q, "cu_seqlens_ori_kv": cu_k}
    if key.shape[-3] < max_key:
        key = torch.nn.functional.pad(key, (0, 0, 0, 0, 0, max_key - key.shape[-3]))
    metadata = metadata_op(
        heads, 1, dim, ori_topk_length=lengths, batch_size=batch, max_seqlen_q=length,
        max_seqlen_ori_kv=max_key, ori_topk=tokens.shape[-1], cmp_topk=0, cmp_ratio=1,
        ori_mask_mode=0, cmp_mask_mode=0, has_ori_kv=True, has_cmp_kv=False, **layout,
    )
    return forward(
        query, ori_kv=key, ori_sparse_indices=tokens, ori_topk_length=lengths, sinks=sinks, metadata=metadata,
        softmax_scale=scale, ori_mask_mode=0, return_softmax_lse=True, **layout,
    )[1]


def _bsnd_lse(kernels, query, key, tokens, lengths, sinks, scale):
    """Bound temporary attention outputs for a single long document."""
    pieces = []
    for start in range(0, query.shape[1], _LSE_QUERY_BLOCK):
        rows = slice(start, start + _LSE_QUERY_BLOCK)
        pieces.append(_selected_lse(
            kernels, query[:, rows].contiguous(), key, tokens[:, rows].contiguous(),
            lengths[:, rows].contiguous(), sinks, scale,
        ))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=2)


def _cann(query, key, indices, sinks, *, scale, ratio, residual, query_chunk_size, sequence_layout, kernels):
    """Use explicit compressed routes for LSE and L1Norm. Causality is encoded in the IDs."""
    del ratio, residual, query_chunk_size
    if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 or query.shape[-1] != 512:
        raise ValueError("compressed_sparse_teacher/cann requires BF16 queries and keys with D=512")
    if indices.shape[-1] != 512:
        raise ValueError("compressed_sparse_teacher/cann requires 512 selected slots")
    return _cann_mass(query, key, indices, sinks, scale, sequence_layout, kernels)


def _cann_mass(query, key, indices, sinks, scale, plan, kernels):
    """Aggregate sparse probabilities in FP32 for the local head shard."""
    norm, metadata_op = kernels[2:]
    query_length_shape = indices.shape
    batch, heads, length, dim = query.shape
    if plan is None:
        query = query.transpose(1, 2).contiguous()
        # A singleton batch can keep its parent bank stride after a CP prefix slice.
        # As in LI and KLGrad, give CANN the compact BSND strides without copying it.
        key = key.contiguous().view(batch, key.shape[1], 1, dim)
        indices = indices.unsqueeze(2)
        layout = {"layout_q": "BSND", "layout_k": "BSND", "max_seqlen_k": key.shape[1]}
    else:
        query = query.transpose(1, 2).squeeze(0).contiguous()
        key = key.squeeze(0).contiguous().unsqueeze(1)
        indices = indices.squeeze(0).unsqueeze(1)
        batch, length = len(plan.q_lengths), max(plan.q_lengths)
        cu_q, cu_k = plan.cumulative(query.device, torch.int32)
        layout = {"layout_q": "TND", "layout_k": "TND", "max_seqlen_k": max(plan.k_lengths),
                  "cu_seqlens_q": cu_q, "cu_seqlens_k": cu_k}
    sinks = sinks.float().contiguous()
    valid = indices >= 0
    # Native routes need one safe slot even when the document has no complete group for this row.
    lengths = valid.sum(-1, dtype=torch.int32).clamp_min_(1)
    tokens = indices.int().clamp_min(0).contiguous()
    if plan is None:
        lse = _bsnd_lse(kernels, query, key, tokens, lengths, sinks, scale)
    else:
        lse = _selected_lse(kernels, query, key, tokens, lengths, sinks, scale, plan)
    options = {"mask_mode": 0, "cmp_ratio": 1, "topk_length": lengths, **layout}
    metadata = metadata_op(
        heads, 1, dim, batch_size=batch, max_seqlen_q=length, topk=tokens.shape[-1], **options,
    )
    mass = norm(
        query, key, lse.contiguous(), sparse_indices=tokens, metadata=metadata, softmax_scale=scale, **options,
    ).squeeze(-2)
    # L1Norm reports the mean over local query heads for a single KV head.
    # A selective checkpoint may retain the native output for replay.
    return mass.masked_fill(~valid.squeeze(-2), 0).mul_(heads).view(query_length_shape)


def _load_cann() -> CompressedSparseTeacherFn:
    """Load both CANN forward operators and their metadata on explicit selection only."""
    module = require_package("cann_ops_transformer")
    names = ("sparse_flash_mla", "sparse_flash_mla_metadata",
             "sparse_flash_mla_softmax_l1_norm", "sparse_flash_mla_softmax_l1_norm_metadata")
    for name in names:
        require_symbol(module, name)
    return partial(_cann, kernels=tuple(getattr(module, name) for name in names))


def register_compressed_sparse_teacher(registry: OpRegistry) -> None:
    """Register the local head sum independently of student KL and TP communication."""
    registry.register_family("compressed_sparse_teacher", specs=(COMPRESSED_SPARSE_TEACHER,))
    registry.register_impl(COMPRESSED_SPARSE_TEACHER, name="native", devices=("cpu", "cuda", "npu"),
                           load=lambda: _native)
    registry.register_impl(COMPRESSED_SPARSE_TEACHER, name="cann", devices=("npu",), load=_load_cann)
