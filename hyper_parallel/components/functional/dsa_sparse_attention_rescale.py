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
"""Combine sparse attention and parameter sinks through the public operator API."""

from typing import Tuple

import torch

from hyper_parallel.components.ops import deepseek_sparse_attention_with_sink


def dsa_sparse_attention_rescale(
    query_nope: torch.Tensor,
    compressed_kv: torch.Tensor,
    query_rope: torch.Tensor,
    key_rope: torch.Tensor,
    sink_key: torch.Tensor,
    sink_value: torch.Tensor,
    topk_indices: torch.Tensor,
    batch_size: int,
    sequence_length: int,
    num_heads: int,
    scale: float,
    keep_prob: float,
    actual_seq_qlen: torch.Tensor,
    actual_seq_kvlen: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine DSA sparse attention and parameter-sink attention.

    The four DSA states and both sink states use BSND layout. ``topk_indices``
    is the int32 output from :func:`dsa_indexer`; sequence lengths are
    cumulative int32 tensors. The returned BSND output is followed by the
    sparse-attention softmax maximum and sum used by :func:`dsa_kl_loss`.
    """
    if (batch_size, sequence_length, num_heads) != tuple(query_nope.shape[:3]):
        raise ValueError("batch_size, sequence_length and num_heads must match the query BSND dimensions")
    return deepseek_sparse_attention_with_sink(
        query_nope, compressed_kv, query_rope, key_rope, topk_indices,
        scale, actual_seq_qlen, actual_seq_kvlen,
        sink_key=sink_key, sink_value=sink_value, dropout=1.0 - keep_prob,
    )
