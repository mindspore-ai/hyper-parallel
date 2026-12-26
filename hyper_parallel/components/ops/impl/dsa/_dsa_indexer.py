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
"""DSA sparse-attention indexer."""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import torch
from einops import rearrange

from ._lightning_indexer import packed_lightning_indexer


def _cann_lightning_indexer(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    actual_seq_qlen: torch.Tensor,
    actual_seq_klen: torch.Tensor,
    sparse_count: int,
) -> torch.Tensor:
    """Call the ops-transformer LightningIndexer V2 with TND metadata."""
    # The package is optional and is needed only for this selected CANN path.
    from cann_ops_transformer.ops import (  # pylint: disable=import-outside-toplevel
        lightning_indexer, lightning_indexer_metadata,
    )

    cu_q = torch.cat((actual_seq_qlen.new_zeros(1), actual_seq_qlen))
    cu_k = torch.cat((actual_seq_klen.new_zeros(1), actual_seq_klen))
    metadata = lightning_indexer_metadata(
        query.shape[-2], key.shape[-2], query.shape[-1], sparse_count,
        cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, batch_size=cu_q.numel() - 1,
        max_seqlen_q=int((cu_q[1:] - cu_q[:-1]).max().item()),
        max_seqlen_k=int((cu_k[1:] - cu_k[:-1]).max().item()),
        layout_q="TND", layout_k="TND", mask_mode=3, cmp_ratio=1,
    )
    kwargs = {"cu_seqlens_q": cu_q, "cu_seqlens_k": cu_k, "metadata": metadata,
              "layout_q": "TND", "layout_k": "TND", "mask_mode": 3, "cmp_ratio": 1, "return_value": 0}
    indices, _ = lightning_indexer(
        query.contiguous(), key.contiguous(), weights.float().contiguous(), sparse_count, **kwargs,
    )
    return indices


@lru_cache(maxsize=128)
def _host_segments(q_ends: tuple, k_ends: tuple, query_rows: int, key_rows: int) -> tuple:
    """Validate host endpoints and describe the corresponding native causal segments."""
    if (not q_ends or len(q_ends) != len(k_ends)
            or q_ends[-1] != query_rows or k_ends[-1] != key_rows
            or any(end <= start for ends in (q_ends, k_ends)
                   for start, end in zip((0, *ends[:-1]), ends))):
        raise ValueError("DSA host lengths must be positive paired cumulative ends covering Q and K")
    return tuple((a, b, c, d, 0) for a, b, c, d in
                 zip((0, *q_ends[:-1]), q_ends, (0, *k_ends[:-1]), k_ends))


def dsa_indexer(
    index_query: torch.Tensor,
    index_key: torch.Tensor,
    merge_weight: torch.Tensor,
    actual_seq_qlen: torch.Tensor | tuple[int, ...] | None,
    actual_seq_kvlen: torch.Tensor | tuple[int, ...] | None,
    sparse_count: int,
    *, segments: tuple | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate top-k token indices for DSA sparse attention.

    Args:
        index_query: Indexer query in BSND layout.
        index_key: Indexer key in BSND layout.
        merge_weight: Per-head indexer weights in BSN layout.
        actual_seq_qlen: Cumulative query lengths as an int32 NPU tensor.
        actual_seq_kvlen: Cumulative key lengths as an int32 NPU tensor.
        sparse_count: Number of token indices selected for each query.
        segments: Optional CP query ranges and document key prefixes.

    Returns:
        Top-k indices in ``[T, N_kv, K]`` int32 layout, followed by the query,
        key, and merge-weight tensors in TND, TND, and TN layouts. Positions
        without enough causal candidates are filled with ``-1``. The flattened
        tensors can be passed directly to :func:`dsa_kl_loss`.
    """
    index_query_tnd = rearrange(index_query, "b s n d -> (b s) n d")
    index_key_tnd = rearrange(index_key, "b s n d -> (b s) n d")
    merge_weight_tnd = rearrange(merge_weight, "b s n -> (b s) n")
    if segments is None and isinstance(actual_seq_qlen, tuple):
        segments = _host_segments(actual_seq_qlen, actual_seq_kvlen, index_query_tnd.shape[0], index_key_tnd.shape[0])
    if segments is not None:
        topk_indices = packed_lightning_indexer(
            index_query_tnd.unsqueeze(0), index_key_tnd.squeeze(1).unsqueeze(0),
            merge_weight_tnd.unsqueeze(0), segments, sparse_count,
        )
    else:
        topk_indices = _cann_lightning_indexer(
            index_query_tnd, index_key_tnd, merge_weight_tnd, actual_seq_qlen, actual_seq_kvlen, sparse_count,
        )
    return topk_indices, index_query_tnd, index_key_tnd, merge_weight_tnd
