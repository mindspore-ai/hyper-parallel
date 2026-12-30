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
"""Compressed-key teacher KL loss for the DeepSeek V4.1 DSA Indexer."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, Protocol

import torch

from hyper_parallel.components.ops.impl.dsa._dsa_dense import dsa_dense_indexer_kl_loss, dsa_dense_indexer_lse
from hyper_parallel.components.ops.impl.dsa._dsa_kl_loss import dsa_kl_loss as fused_packed_kl
from hyper_parallel.components.ops.impl.dsa._sparse_lightning_indexer_kl_loss_grad import (
    _MAX_FP32_BANK_BYTES, gather_selected_keys,
    sparse_lightning_indexer_kl_loss,
    validate_fused_kl_inputs,
)

from hyper_parallel.components.quantization.quantizers.csa2 import CSA2CacheQuantizer
from hyper_parallel.components.quantization.tensor.csa2_cache_tensor import CSA2CacheTensor

from ..._dependency import load_cann, require_package, require_symbol
from ...factory import _select_for_call
from ...registry import OpRegistry
from ...spec import OpSpec
from ._utils import ReduceSum, packed_segments, query_chunks, selected_packed_keys, selected_packed_scores
from .indexer import _indexer_input_error
from .layout import DsaQueryLayout


class DsaIndexerKlFn(Protocol):
    """Distill the compressed attention teacher into the indexer using scalar KL.

    Compute teacher probabilities from selected compressed attention keys and
    sink normalization, and compare them with the indexer distribution. Teacher
    states and selections are detached. Only student queries, index keys and
    merge weights receive gradients. loss_coeff scales the local query loss;
    query_chunk_size bounds native intermediate score storage.
    """

    def __call__(
        self, x: torch.Tensor, index_key: torch.Tensor, merge_weight: torch.Tensor,
        attention_query: torch.Tensor, compressed_key: torch.Tensor, topk_indices: torch.Tensor,
        sinks: torch.Tensor, *, attention_scale: float, loss_coeff: float, query_chunk_size: int = 256,
        reduce_sum: ReduceSum | None = None, layout: DsaQueryLayout | None = None,
        teacher_reduce_sum: ReduceSum | None = None,
    ) -> torch.Tensor:
        """Return the coefficient-scaled loss across all local query rows.

        Args:
            x: Student indexer queries [batch, query_length, heads, head_dim].
            index_key: Student compressed indexer key bank.
            merge_weight: Student per-query indexer head weights.
            attention_query: Teacher queries [batch, heads, query_length, head_dim]; detached.
            compressed_key: Teacher compressed key bank; no gradient is propagated.
            topk_indices: Selected compressed-key IDs, with -1 padding.
            sinks: Teacher sink logits; no gradient is propagated.
            attention_scale: Multiplier for teacher query-key scores.
            loss_coeff: Loss multiplier; zero disables the KL contribution.
            query_chunk_size: Query rows per native score chunk.
            reduce_sum: Optional callback combining partial student scores.
            layout: Optional logical document and compressed-key visibility metadata.
            teacher_reduce_sum: Sum local teacher mass across TP when student heads are replicated.

        Returns:
            A scalar coefficient-scaled KL loss with gradients only on the three student inputs.
        """


def dsa_indexer_kl(
    x: torch.Tensor,
    index_key: torch.Tensor,
    merge_weight: torch.Tensor,
    attention_query: torch.Tensor,
    compressed_key: torch.Tensor,
    topk_indices: torch.Tensor,
    sinks: torch.Tensor,
    *,
    attention_scale: float,
    loss_coeff: float,
    query_chunk_size: int = 256,
    reduce_sum: ReduceSum | None = None,
    layout: DsaQueryLayout | None = None,
    teacher_reduce_sum: ReduceSum | None = None,
) -> torch.Tensor:
    """Compute the scalar Indexer KL loss, with gradients restricted to the student.

    Args:
        x: Student indexer queries [batch, query_length, heads, head_dim].
        index_key: Student compressed indexer key bank.
        merge_weight: Student per-query indexer head weights.
        attention_query: Teacher queries [batch, heads, query_length, head_dim]; detached.
        compressed_key: Teacher compressed key bank; no gradient is propagated.
        topk_indices: Selected compressed-key IDs, with -1 padding.
        sinks: Teacher sink logits; no gradient is propagated.
        attention_scale: Multiplier for teacher query-key scores.
        loss_coeff: Loss multiplier; zero disables the KL contribution.
        query_chunk_size: Query rows per native score chunk.
        reduce_sum: Optional callback combining partial student scores.
        layout: Optional logical document and compressed-key visibility metadata.
        teacher_reduce_sum: Sum local teacher mass across TP when student heads are replicated.

    Returns:
        A scalar coefficient-scaled KL loss with gradients only on the three student inputs.

    Notes:
        Distill the compressed attention teacher into the indexer using scalar KL.

        Compute teacher probabilities from selected compressed attention keys and
        sink normalization, and compare them with the indexer distribution. Teacher
        states and selections are detached. Only student queries, index keys and
        merge weights receive gradients. loss_coeff scales the local query loss;
        query_chunk_size bounds native intermediate score storage.
    """
    implementation = _select_for_call(DSA_INDEXER_KL, device=x.device)
    return implementation(
        x,
        index_key,
        merge_weight,
        attention_query,
        compressed_key,
        topk_indices,
        sinks,
        attention_scale=attention_scale,
        loss_coeff=loss_coeff,
        query_chunk_size=query_chunk_size,
        reduce_sum=reduce_sum,
        layout=layout,
        teacher_reduce_sum=teacher_reduce_sum,
    )


DSA_INDEXER_KL = OpSpec[DsaIndexerKlFn](config_key='dsa_indexer_kl', variant='compressed_teacher')


class PackedDsaKlFn(Protocol):
    """Distill packed sparse attention into the indexer on selected keys.

    Form a detached teacher from latent and rotary scores on valid causal
    TopK keys, average its probabilities across query-head groups, and compare
    with weighted ReLU indexer scores. Sum KL over tokens, divide by the total
    student token count, and multiply by loss_coeff. Native recomputes teacher
    probabilities rather than consuming the supplied fused softmax statistics.
    """

    def __call__(
        self, x: torch.Tensor, index_key: torch.Tensor, merge_weight: torch.Tensor,
        query: torch.Tensor, key: torch.Tensor, topk_indices: torch.Tensor,
        softmax_max: torch.Tensor, softmax_sum: torch.Tensor, query_rope: torch.Tensor, key_rope: torch.Tensor,
        query_ends: torch.Tensor | tuple[int, ...], key_ends: torch.Tensor | tuple[int, ...],
        scale: float, loss_coeff: float,
    ) -> torch.Tensor:
        """Return a token-mean KL loss with gradients on the three student inputs only.

        Args:
            x: Flattened student queries in TND layout.
            index_key: Flattened student keys in TND layout.
            merge_weight: Flattened student head weights in TN layout.
            query: Detached teacher latent queries in TND layout.
            key: Detached teacher latent keys in TND layout.
            topk_indices: Document-local TopK IDs with -1 padding.
            softmax_max: Teacher sparse maxima [kv_heads, tokens, groups], supplied for fused kernels.
            softmax_sum: Teacher sparse exponential sums, matching softmax_max.
            query_rope: Detached teacher rotary queries in TND layout.
            key_rope: Detached teacher rotary keys in TND layout.
            query_ends: Cumulative packed query document ends.
            key_ends: Cumulative packed key document ends.
            scale: Teacher query-key score multiplier.
            loss_coeff: Multiplier for the token-mean loss.

        Returns:
            Scalar FP32 KL loss with gradients on x, index_key and merge_weight only.
        """


DSA_PACKED_KL = OpSpec[PackedDsaKlFn](config_key='dsa_indexer_kl', variant='packed_sparse_teacher')


class DenseDsaKlFn(Protocol):
    """Distill dense unabsorbed MLA into the indexer within each packed document.

    Build the detached causal teacher from latent plus rotary query-key scores
    and average its probabilities across heads. Compare with the weighted ReLU
    indexer distribution over visible keys. Return token-mean KL times
    loss_coeff. Native recomputes teacher probabilities; supplied max/sum
    statistics serve the fused kernel interface.
    """

    def __call__(
        self, x: torch.Tensor, index_key: torch.Tensor, weights: torch.Tensor, query: torch.Tensor, key: torch.Tensor,
        maximum: torch.Tensor, total: torch.Tensor, query_rope: torch.Tensor, key_rope: torch.Tensor,
        query_ends: torch.Tensor | tuple[int, ...], key_ends: torch.Tensor | tuple[int, ...],
        *, scale: float, loss_coeff: float,
        student_lse: Callable | None = None,
    ) -> torch.Tensor:
        """Return the token-mean KL and differentiate the indexer inputs only.

        Args:
            x: Flattened student queries in TND layout.
            index_key: Flattened student keys in TND layout.
            weights: Flattened student head weights in TN layout.
            query: Detached unabsorbed teacher queries in TND layout.
            key: Detached teacher keys in TND layout.
            maximum: Teacher softmax maxima [heads, tokens, 1], for fused kernels.
            total: Teacher shifted exponential sums matching maximum.
            query_rope: Detached teacher rotary queries in TND layout.
            key_rope: Detached teacher rotary keys in TND layout.
            query_ends: Cumulative packed query document ends.
            key_ends: Cumulative packed key document ends.
            scale: Teacher query-key score multiplier.
            loss_coeff: Multiplier for the token-mean loss.
            student_lse: Optional checkpoint-aware statistics provider for fused dense KL.

        Returns:
            Scalar FP32 KL loss with gradients on x, index_key and weights only.
        """


DSA_DENSE_KL = OpSpec[DenseDsaKlFn](config_key='dsa_indexer_kl', variant='packed_dense_teacher')


def dsa_indexer_kl_packed(
    x: torch.Tensor,
    index_key: torch.Tensor,
    merge_weight: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    query_ends: torch.Tensor | tuple[int, ...],
    key_ends: torch.Tensor | tuple[int, ...],
    scale: float,
    loss_coeff: float,
) -> torch.Tensor:
    """Return a token-mean KL loss with gradients on the three student inputs only.

    Args:
        x: Flattened student queries in TND layout.
        index_key: Flattened student keys in TND layout.
        merge_weight: Flattened student head weights in TN layout.
        query: Detached teacher latent queries in TND layout.
        key: Detached teacher latent keys in TND layout.
        topk_indices: Document-local TopK IDs with -1 padding.
        softmax_max: Teacher sparse maxima [kv_heads, tokens, groups], supplied for fused kernels.
        softmax_sum: Teacher sparse exponential sums, matching softmax_max.
        query_rope: Detached teacher rotary queries in TND layout.
        key_rope: Detached teacher rotary keys in TND layout.
        query_ends: Cumulative packed query document ends.
        key_ends: Cumulative packed key document ends.
        scale: Teacher query-key score multiplier.
        loss_coeff: Multiplier for the token-mean loss.

    Returns:
        Scalar FP32 KL loss with gradients on x, index_key and merge_weight only.

    Notes:
        Distill packed sparse attention into the indexer on selected keys.

        Form a detached teacher from latent and rotary scores on valid causal
        TopK keys, average its probabilities across query-head groups, and compare
        with weighted ReLU indexer scores. Sum KL over tokens, divide by the total
        student token count, and multiply by loss_coeff. Native recomputes teacher
        probabilities rather than consuming the supplied fused softmax statistics.
        CANN floors probabilities at 1e-8 for the scalar logs only. Its student
        gradients use the original softmax probabilities.
    """
    operation = _select_for_call(DSA_PACKED_KL, device=x.device)
    return operation(
        x,
        index_key,
        merge_weight,
        query,
        key,
        topk_indices,
        softmax_max,
        softmax_sum,
        query_rope,
        key_rope,
        query_ends,
        key_ends,
        scale,
        loss_coeff,
    )


def dsa_indexer_kl_dense(
    x: torch.Tensor,
    index_key: torch.Tensor,
    weights: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    maximum: torch.Tensor,
    total: torch.Tensor,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    query_ends: torch.Tensor | tuple[int, ...],
    key_ends: torch.Tensor | tuple[int, ...],
    *,
    scale: float,
    loss_coeff: float,
    student_lse: Callable | None = None,
) -> torch.Tensor:
    """Return the token-mean KL and differentiate the indexer inputs only.

    Args:
        x: Flattened student queries in TND layout.
        index_key: Flattened student keys in TND layout.
        weights: Flattened student head weights in TN layout.
        query: Detached unabsorbed teacher queries in TND layout.
        key: Detached teacher keys in TND layout.
        maximum: Teacher softmax maxima [heads, tokens, 1], for fused kernels.
        total: Teacher shifted exponential sums matching maximum.
        query_rope: Detached teacher rotary queries in TND layout.
        key_rope: Detached teacher rotary keys in TND layout.
        query_ends: Cumulative packed query document ends.
        key_ends: Cumulative packed key document ends.
        scale: Teacher query-key score multiplier.
        loss_coeff: Multiplier for the token-mean loss.
        student_lse: Optional checkpoint-aware student statistics provider for fused dense KL.

    Returns:
        Scalar FP32 KL loss with gradients on x, index_key and weights only.

    Notes:
        Distill dense unabsorbed MLA into the indexer within each packed document.

        Build the detached causal teacher from latent plus rotary query-key scores
        and average its probabilities across heads. Compare with the weighted ReLU
        indexer distribution over visible keys. Return token-mean KL times
        loss_coeff. Native recomputes teacher probabilities; supplied max/sum
        statistics serve the fused kernel interface.
        CANN floors probabilities at 1e-8 for the scalar logs only. Its student
        gradients use the original softmax probabilities.
    """
    operation = _select_for_call(DSA_DENSE_KL, device=x.device)
    return operation(
        x,
        index_key,
        weights,
        query,
        key,
        maximum,
        total,
        query_rope,
        key_rope,
        query_ends,
        key_ends,
        scale=scale,
        loss_coeff=loss_coeff, student_lse=student_lse,
    )


def _native_dense_kl(
    x: torch.Tensor, index_key: torch.Tensor, weights: torch.Tensor, query: torch.Tensor, key: torch.Tensor,
    maximum: torch.Tensor, total: torch.Tensor, query_rope: torch.Tensor, key_rope: torch.Tensor,
    query_ends: torch.Tensor | tuple[int, ...], key_ends: torch.Tensor | tuple[int, ...],
    *, scale: float, loss_coeff: float,
    student_lse: Callable | None = None,
) -> torch.Tensor:
    """Compute packed dense-teacher KL while differentiating only student inputs."""
    del maximum, total, student_lse
    # Accumulate gradients of a shared student key across query chunks
    # and repeated selections before rounding back to the source dtype.
    index_key = index_key.float()
    loss = x.new_zeros((), dtype=torch.float32)
    with torch.autocast(device_type=x.device.type, enabled=False):
        for qs, qe, ks, ke in packed_segments(query_ends, key_ends):
            key_pos = torch.arange(ke - ks, device=x.device)
            for start in range(qs, qe, 128):
                end = min(start + 128, qe)
                causal = torch.arange(start, end, device=x.device) - qe + ke - ks
                valid = key_pos[None, :] <= causal[:, None]
                with torch.no_grad():
                    logits = torch.einsum("thd,khd->thk", query[start:end].float(), key[ks:ke].float())
                    rotary = torch.einsum("thd,khd->thk", query_rope[start:end].float(), key_rope[ks:ke].float())
                    teacher = ((logits + rotary) * scale).masked_fill(~valid[:, None], -1.0e9)
                    target = teacher.softmax(-1).mean(1).masked_fill(~valid, 0.0)
                student = (x[start:end].float() @ index_key[ks:ke, 0].T).relu()
                student = (student * weights[start:end].float().unsqueeze(-1)).sum(dim=1)
                student = student.masked_fill(~valid, -1.0e9)
                loss = loss + (target * (target.clamp_min(1.0e-30).log() - student.log_softmax(-1))).sum()
    return loss * (loss_coeff / x.shape[0])


def _cann_dense_kl(
    x: torch.Tensor, index_key: torch.Tensor, weights: torch.Tensor, query: torch.Tensor, key: torch.Tensor,
    maximum: torch.Tensor, total: torch.Tensor, query_rope: torch.Tensor, key_rope: torch.Tensor,
    query_ends: torch.Tensor | tuple[int, ...], key_ends: torch.Tensor | tuple[int, ...],
    *, scale: float, loss_coeff: float,
    student_lse: Callable | None = None,
) -> torch.Tensor:
    """Return the CANN dense KL scalar and its precomputed student gradients."""
    if student_lse is None:
        indexer_stats = dsa_dense_indexer_lse(x, index_key, weights, query_lengths=query_ends, key_lengths=key_ends)
    else:
        indexer_stats = student_lse(x, index_key, weights, query_ends, key_ends)
    return dsa_dense_indexer_kl_loss(
        x, index_key, weights, query, key, maximum, total, indexer_stats, scale=scale,
        query_rope=query_rope, key_rope=key_rope, query_lengths=query_ends, key_lengths=key_ends,
        loss_coefficient=loss_coeff,
    )


def _load_cann_dense_kl() -> DenseDsaKlFn:
    extension = require_package("torch_npu")
    require_symbol(extension, "npu_dense_lightning_indexer_softmax_lse")
    require_symbol(extension, "npu_dense_lightning_indexer_grad_kl_loss")
    return _cann_dense_kl


def _native_packed_kl(
    x: torch.Tensor, index_key: torch.Tensor, merge_weight: torch.Tensor,
    query: torch.Tensor, key: torch.Tensor, topk_indices: torch.Tensor,
    softmax_max: torch.Tensor, softmax_sum: torch.Tensor, query_rope: torch.Tensor, key_rope: torch.Tensor,
    query_ends: torch.Tensor | tuple[int, ...], key_ends: torch.Tensor | tuple[int, ...],
    scale: float, loss_coeff: float,
) -> torch.Tensor:
    """Compute sparse-teacher KL over selected document-local keys."""
    del softmax_max, softmax_sum
    # Accumulate gradients of a shared student key across query chunks
    # and repeated selections before rounding back to the source dtype.
    index_key = index_key.float()
    loss = x.new_zeros((), dtype=torch.float32)
    with torch.autocast(device_type=x.device.type, enabled=False):
        for qs, qe, ks, ke in packed_segments(query_ends, key_ends):
            for start in range(qs, qe, 32):
                end = min(start + 32, qe)
                indices = topk_indices[start:end]
                causal = torch.arange(start, end, device=x.device) - qe + ke - ks
                with torch.no_grad():
                    selected, valid = selected_packed_keys(key[ks:ke], indices, causal_end=causal)
                    rotary_keys, _ = selected_packed_keys(key_rope[ks:ke], indices, causal_end=causal)
                    teacher = (selected_packed_scores(query[start:end], selected)
                               + selected_packed_scores(query_rope[start:end], rotary_keys)) * scale
                    teacher = teacher.masked_fill(~valid.unsqueeze(2), -1.0e9).softmax(-1)
                    target = teacher.mean(dim=2).masked_fill(~valid, 0.0)
                selected, _ = selected_packed_keys(index_key[ks:ke], indices, causal_end=causal)
                student = selected_packed_scores(x[start:end], selected).relu()
                weights = merge_weight[start:end].unflatten(-1, (selected.shape[1], -1)).float()
                student = (student * weights.unsqueeze(-1)).sum(dim=2).masked_fill(~valid, -1.0e9)
                loss = loss + (target * (target.clamp_min(1.0e-30).log() - student.log_softmax(-1))).sum()
    return loss * (loss_coeff / x.shape[0])


def _load_cann_packed_kl() -> PackedDsaKlFn:
    extension = require_package("torch_npu")
    require_symbol(extension, "npu_sparse_lightning_indexer_grad_kl_loss")
    return fused_packed_kl


def _prepare_packed_teacher_bank(cache: torch.Tensor, selected_count: int) -> torch.Tensor | None:
    """Decode a bounded Main teacher with zero sentinel rows for invalid selections."""
    if (not isinstance(cache, CSA2CacheTensor) or cache.cache_format != "main_kv"
            or cache.ndim != 3 or cache.shape[1] == 0 or cache.dtype not in (torch.bfloat16, torch.float16)):
        return None
    bank_bytes = cache.shape[0] * (cache.shape[1] + 2) * cache.shape[-1] * 4
    selected_bytes = selected_count * cache.shape[-1] * cache.element_size()
    if not 0 < bank_bytes <= _MAX_FP32_BANK_BYTES or bank_bytes >= selected_bytes:
        return None
    # Preserve the codec's original low-precision rescale rounding before FP32.
    # This received bank is local to one no-grad forward, including under CP.
    # Small sentinel rows avoid masking the much larger gathered teacher tensor.
    return torch.nn.functional.pad(CSA2CacheQuantizer.dequantize(cache).float(), (0, 0, 1, 1))


def _teacher_mass(
    query: torch.Tensor, key: torch.Tensor, sinks: torch.Tensor, scale: float,
    safe_indices: torch.Tensor, valid: torch.Tensor,
) -> torch.Tensor:
    """Compute one chunk of unnormalized teacher mass before the TP sum."""
    selected_key = gather_selected_keys(key, safe_indices).float()
    return _attention_mass(query, selected_key, sinks, scale, valid)


def _attention_mass(query, selected_key, sinks, scale, valid):
    scores = torch.einsum("bhcd,bckd->bhck", query.float(), selected_key) * scale
    scores.masked_fill_(~valid.unsqueeze(1), -1.0e9)
    sink_logits = sinks.float().view(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[2], -1)
    target = torch.cat((scores, sink_logits), dim=-1).softmax(dim=-1)
    return target[..., :-1].masked_fill(~valid.unsqueeze(1), 0.0).sum(dim=1)


@torch.library.custom_op("hyper_parallel::chunked_teacher_mass", mutates_args=())
def _chunked_teacher_mass(
    query: torch.Tensor, key: torch.Tensor, sinks: torch.Tensor, indices: torch.Tensor, scale: float, chunk_size: int,
) -> torch.Tensor:
    """Keep the large per-head scores chunked even when the number of chunks changes."""
    mass = indices.new_empty(indices.shape, dtype=torch.float32)
    for start, end in query_chunks(indices.shape[1], chunk_size):
        selected = indices[:, start:end]
        mass[:, start:end] = _teacher_mass(
            query[:, :, start:end], key, sinks, scale, selected.clamp_min(0).long(), selected >= 0,
        )
    return mass


@_chunked_teacher_mass.register_fake
def _teacher_fake(query, key, sinks, indices, scale, chunk_size):
    del query, key, sinks, scale, chunk_size
    return indices.new_empty(indices.shape, dtype=torch.float32)


@torch.library.custom_op("hyper_parallel::chunked_indexer_kl", mutates_args=())
def _chunked_indexer_kl(
    query: torch.Tensor, key: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor,
    mass: torch.Tensor, coeff: float, chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the same native KL reduction and gradient accumulation on the current rows."""
    return _SharedCompressedIndexerKLLoss.compute(
        query, key, weights, indices, coeff, chunk_size, None, lambda start, end, *_: mass[:, start:end],
    )


@_chunked_indexer_kl.register_fake
def _kl_fake(query, key, weights, indices, mass, coeff, chunk_size):
    del indices, mass, coeff, chunk_size
    return (query.new_empty((), dtype=torch.float32), torch.empty_like(query, dtype=torch.float32),
            torch.empty_like(key, dtype=torch.float32), torch.empty_like(weights, dtype=torch.float32))


class _SharedCompressedIndexerKLLoss(torch.autograd.Function):
    """Sparse KL with forward-computed Indexer gradients applied during backward."""

    @staticmethod
    def forward(
            ctx: Any,
            index_query: torch.Tensor,
            index_key: torch.Tensor,
            merge_weight: torch.Tensor,
            attention_query: torch.Tensor,
            compressed_key: torch.Tensor,
            topk_indices: torch.Tensor,
            sinks: torch.Tensor,
            attention_scale: float,
            loss_coeff: float,
            query_chunk_size: int,
            reduce_sum: Callable[[torch.Tensor], torch.Tensor] | None,
            teacher_reduce_sum: ReduceSum | None,
    ) -> torch.Tensor:
        """Compute sparse KL and save only the three Indexer gradients."""
        with torch.autocast(device_type=index_query.device.type, enabled=False):
            if (isinstance(index_query.shape[1], torch.SymInt) and reduce_sum is None
                    and not isinstance(compressed_key, CSA2CacheTensor)):
                # A single visible TP collective over [B, S, K] keeps communication
                # independent of the chunk loop and avoids capturing a process group.
                mass = _chunked_teacher_mass(
                    attention_query, compressed_key, sinks, topk_indices, attention_scale, query_chunk_size,
                )
                if teacher_reduce_sum is not None:
                    mass = teacher_reduce_sum(mass)
                result = _chunked_indexer_kl(
                    index_query, index_key, merge_weight, topk_indices, mass, loss_coeff, query_chunk_size,
                )
            else:
                chunk_rows = min(index_query.shape[1], query_chunk_size)
                selected_count = index_query.shape[0] * chunk_rows * topk_indices.shape[-1]
                teacher_bank = _prepare_packed_teacher_bank(compressed_key, selected_count)

                def teacher(
                        start: int, end: int, selected: torch.Tensor, safe_indices: torch.Tensor, valid: torch.Tensor,
                ) -> torch.Tensor:
                    """Gather and reduce the teacher mass for the current query chunk."""
                    chunk = attention_query[:, :, start:end]
                    if isinstance(compressed_key, CSA2CacheTensor):
                        if teacher_bank is None:
                            keys = CSA2CacheQuantizer.dequantize_selected(compressed_key, safe_indices).float()
                        else:
                            teacher_indices = selected.clamp(min=-1, max=compressed_key.shape[1]).long() + 1
                            keys = gather_selected_keys(teacher_bank, teacher_indices)
                        target = _attention_mass(chunk, keys, sinks, attention_scale, valid)
                    else:
                        target = _teacher_mass(chunk, compressed_key, sinks, attention_scale, safe_indices, valid)
                    return teacher_reduce_sum(target) if teacher_reduce_sum is not None else target

                result = _SharedCompressedIndexerKLLoss.compute(
                    index_query, index_key, merge_weight, topk_indices, loss_coeff, query_chunk_size,
                    reduce_sum, teacher,
                )
        ctx.save_for_backward(*result[1:])
        return result[0]

    @staticmethod
    def compute(
            index_query: torch.Tensor, index_key: torch.Tensor, merge_weight: torch.Tensor,
            topk_indices: torch.Tensor, loss_coeff: float, query_chunk_size: int,
            reduce_sum: ReduceSum | None, teacher: Callable,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Accumulate the scalar KL and all three student gradients in FP32."""
        batch_size, sequence_length, _, _ = index_query.shape
        denominator = batch_size * sequence_length
        total_loss = index_query.new_zeros((), dtype=torch.float32)
        grad_index_query = torch.zeros_like(index_query, dtype=torch.float32)
        grad_index_key = torch.zeros_like(index_key, dtype=torch.float32)
        grad_merge_weight = torch.zeros_like(merge_weight, dtype=torch.float32)

        with torch.no_grad(), torch.autocast(device_type=index_query.device.type, enabled=False):
            for start, end in query_chunks(sequence_length, query_chunk_size):
                selected = topk_indices[:, start:end]
                valid = selected >= 0
                # Graph capture forbids data-dependent control flow, so empty
                # rows contribute through masks instead of a `torch.any` skip:
                # their targets are all-zero, their gradients are all-zero, and
                # eager evaluates exactly the same masked expressions.
                safe_indices = selected.clamp_min(0).long()

                query_chunk = index_query[:, start:end].float()
                weight_chunk = merge_weight[:, start:end].float()
                selected_index_key = gather_selected_keys(index_key, safe_indices).float()
                index_dots = torch.einsum(
                    "bcid,bckd->bcik", query_chunk, selected_index_key
                )
                index_relu = index_dots.relu()
                index_scores = (index_relu * weight_chunk.unsqueeze(-1)).sum(dim=2)
                if reduce_sum is not None:
                    index_scores = reduce_sum(index_scores)
                index_scores.masked_fill_(~valid, -1.0e9)

                target = teacher(start, end, selected, safe_indices, valid)
                target = target / target.sum(dim=-1, keepdim=True).clamp_min(
                    torch.finfo(torch.float32).tiny
                )

                log_prediction = index_scores.log_softmax(dim=-1)
                target_log = target.clamp_min(torch.finfo(torch.float32).tiny).log()
                row_loss = (target * (target_log - log_prediction)).sum(dim=-1)
                # Masked reduction instead of boolean indexing: identical value
                # in eager and traceable across runtime-dependent row validity.
                row_mask = valid.any(dim=-1).to(row_loss.dtype)
                total_loss.add_((row_loss * row_mask).sum() * (loss_coeff / denominator))

                grad_scores = log_prediction.exp() * target.sum(-1, keepdim=True) - target
                grad_scores.mul_(loss_coeff / denominator)
                grad_scores.masked_fill_(~valid, 0.0)
                grad_dots = (
                    grad_scores.unsqueeze(2)
                    * weight_chunk.unsqueeze(-1)
                    * (index_dots > 0).to(index_dots.dtype)
                )
                grad_index_query[:, start:end] = torch.einsum(
                    "bcik,bckd->bcid", grad_dots, selected_index_key
                )
                grad_merge_weight[:, start:end] = (
                    grad_scores.unsqueeze(2) * index_relu
                ).sum(dim=-1)
                selected_key_grad = torch.einsum(
                    "bcik,bcid->bckd", grad_dots, query_chunk
                )
                # Preserve the einsum result if SAC cached its storage.
                selected_key_grad = selected_key_grad.masked_fill(~valid.unsqueeze(-1), 0.0)
                # Each selected key contributes a complete gradient row. Avoid
                # CANN ScatterAdd's expanded-index host preprocessing path.
                key_indices = safe_indices.reshape(batch_size, -1)
                key_grad_rows = selected_key_grad.reshape(batch_size, -1, index_key.shape[-1])
                for batch_idx in range(batch_size):
                    grad_index_key[batch_idx].index_put_(
                        (key_indices[batch_idx],), key_grad_rows[batch_idx], accumulate=True
                    )

        return total_loss, grad_index_query, grad_index_key, grad_merge_weight

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor) -> tuple:
        """Return the precomputed Indexer gradients and detach the teacher."""
        grad_index_query, grad_index_key, grad_merge_weight = ctx.saved_tensors
        return (
            grad_index_query * grad_loss,
            grad_index_key * grad_loss,
            grad_merge_weight * grad_loss,
            *((None,) * 9),
        )


def native_dsa_indexer_kl(
    x: torch.Tensor, index_key: torch.Tensor, merge_weight: torch.Tensor,
    attention_query: torch.Tensor, compressed_key: torch.Tensor, topk_indices: torch.Tensor,
    sinks: torch.Tensor, *, attention_scale: float, loss_coeff: float, query_chunk_size: int = 256,
    reduce_sum: ReduceSum | None = None, layout: DsaQueryLayout | None = None,
    teacher_reduce_sum: ReduceSum | None = None,
) -> torch.Tensor:
    """Compute the reference KL loss and propagate only the student gradients."""
    index_query = x
    if query_chunk_size <= 0:
        raise ValueError(f"query_chunk_size must be positive, got {query_chunk_size}")
    if not loss_coeff:
        return index_query.sum(dtype=torch.float32) * 0.0
    if index_key.shape[1] == 0:
        # Keep zero gradients connected even when no document contains a complete block.
        return (index_query[..., :0].sum(dtype=torch.float32) + index_key.sum(dtype=torch.float32)
                + merge_weight[..., :0].sum(dtype=torch.float32)) * 0.0
    if topk_indices.shape[:2] != index_query.shape[:2]:
        raise ValueError("topk_indices and index_query must share batch/query dimensions")
    if layout is not None:
        topk_indices = _mask_compressed_keys(topk_indices, layout, index_query)
    return _SharedCompressedIndexerKLLoss.apply(
        x, index_key, merge_weight, attention_query.detach(), compressed_key.detach(),
        topk_indices, sinks.detach(), attention_scale, loss_coeff, query_chunk_size, reduce_sum,
        teacher_reduce_sum if teacher_reduce_sum is not None else reduce_sum,
    )


def _mask_compressed_keys(
    indices: torch.Tensor, layout: DsaQueryLayout, query: torch.Tensor,
) -> torch.Tensor:
    upper, lower = layout.compressed_bounds(query)
    outside = indices >= upper.unsqueeze(-1)
    if lower is not None:
        outside = outside | (indices < lower.unsqueeze(-1))
    return indices.masked_fill(outside, -1)


def _indexer_kl_input_error(
    x: torch.Tensor, index_key: torch.Tensor, topk_indices: torch.Tensor,
    layout: DsaQueryLayout | None, reduce_sum: ReduceSum | None,
) -> str | None:
    """Explain why the CANN KL candidate cannot represent this call."""
    if layout is None or _indexer_input_error(x, layout, reduce_sum) is not None:
        return "fused KL requires BF16 D=128, ordinary TopK512, document segments and complete student heads"
    if x.shape[2] not in (8, 16, 32, 64) or not min(512, index_key.shape[1]) <= topk_indices.shape[-1] <= 512:
        return "fused KL requires supported head counts and ordinary TopK512 indices"
    return None


def _cann_kl(
    x: torch.Tensor, index_key: torch.Tensor, merge_weight: torch.Tensor,
    attention_query: torch.Tensor, compressed_key: torch.Tensor, topk_indices: torch.Tensor,
    sinks: torch.Tensor, *, attention_scale: float, loss_coeff: float, query_chunk_size: int = 256,
    reduce_sum: ReduceSum | None = None, layout: DsaQueryLayout | None = None,
    teacher_reduce_sum: ReduceSum | None = None,
) -> torch.Tensor:
    """Validate compressed selections and invoke the fused CANN KL adapter."""
    reason = _indexer_kl_input_error(x, index_key, topk_indices, layout, reduce_sum)
    if reason is not None:
        raise ValueError(reason)
    del reduce_sum
    if query_chunk_size <= 0:
        raise ValueError(f"query_chunk_size must be positive, got {query_chunk_size}")
    if isinstance(compressed_key, CSA2CacheTensor):
        compressed_key = CSA2CacheQuantizer.dequantize(compressed_key)
    indices = _mask_compressed_keys(topk_indices, layout, x)
    validate_fused_kl_inputs(x, index_key, merge_weight, indices)
    return sparse_lightning_indexer_kl_loss(
        x, index_key, merge_weight, attention_query.detach(), compressed_key.detach(),
        indices, sinks.detach(), attention_scale, loss_coeff, query_chunk_size, layout.compress_ratio, layout.segments,
        teacher_reduce_sum,
    )


def register_dsa_indexer_kl(registry: OpRegistry) -> None:
    """Register the compressed-teacher KL contract and its implementations."""
    registry.register_family("dsa_indexer_kl", specs=(DSA_INDEXER_KL, DSA_PACKED_KL, DSA_DENSE_KL))
    registry.register_impl(
        DSA_INDEXER_KL, name="native", devices=("cpu", "cuda", "npu"), load=lambda: native_dsa_indexer_kl,
    )
    registry.register_impl(
        DSA_PACKED_KL, name="native", devices=("cpu", "cuda", "npu"), load=lambda: _native_packed_kl,
    )
    registry.register_impl(DSA_PACKED_KL, name="cann", devices=("npu",), load=_load_cann_packed_kl)
    registry.register_impl(
        DSA_DENSE_KL, name="native", devices=("cpu", "cuda", "npu"), load=lambda: _native_dense_kl,
    )
    registry.register_impl(DSA_DENSE_KL, name="cann", devices=("npu",), load=_load_cann_dense_kl)
    registry.register_impl(
        DSA_INDEXER_KL, name="cann", devices=("npu",),
        load=partial(load_cann, _cann_kl, "sparse_lightning_indexer_kl_loss_grad",
                     "sparse_lightning_indexer_kl_loss_grad_metadata"),
    )
