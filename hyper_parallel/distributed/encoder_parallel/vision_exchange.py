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
"""Exchange a bucket of independent images with one Ulysses round trip per layer."""

from collections.abc import Callable

import torch
from torch import Tensor

from hyper_parallel.distributed.context_parallel.collectives import ulysses_head_to_seq, ulysses_seq_to_head
from hyper_parallel.distributed.encoder_parallel.attention import EncoderAttentionContext


def exchange_vision_qkv(
    query: Tensor, key: Tensor, value: Tensor, context: EncoderAttentionContext,
) -> tuple[Tensor, ...]:
    """Exchange [tokens, heads, width] projections, batching the equal-shaped case."""
    if context.cp_mesh.size() == 1:
        return query, key, value
    if not query.shape == key.shape == value.shape:
        # Grouped-query attention may project fewer K/V heads than Q heads.
        return tuple(ulysses_seq_to_head(rows, seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
                     for rows in (query, key, value))
    # Keep the leading QKV dimension so the resulting TND tensors are contiguous.
    packed = torch.stack((query, key, value))
    return ulysses_seq_to_head(packed, seq_dim=1, head_dim=2, cp_mesh=context.cp_mesh).unbind(0)


def segmented_vision_attention(
    query: Tensor, key: Tensor, value: Tensor, context: EncoderAttentionContext, attend: Callable[..., Tensor],
) -> Tensor:
    """Gather rank-local segments together but apply attention separately to each image.

    Example: ranks hold [A0, B0] and [A1, B1]. The exchange yields [A0, B0, A1, B1].
    Attend to [A0, A1] and [B0, B1] independently, then restore the rank-major order
    before returning the local rows. All segments can have different padded sizes.
    """
    ranks = context.cp_mesh.size()
    parts = exchange_vision_qkv(query, key, value, context)
    by_rank = [tensor.unflatten(0, (ranks, -1)) for tensor in parts]
    outputs = []
    for segment in context.segments:
        start, length = segment.packed_offset, segment.local_padded_length
        image = [rows[:, start:start + length].flatten(0, 1) for rows in by_rank]
        valid = ranks * length if segment.is_dummy else segment.item.sequence_length
        attended = attend(*image, key_length=valid)
        outputs.append(attended.unflatten(0, (ranks, length)))
    combined = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
    return ulysses_head_to_seq(combined.flatten(0, 1), seq_dim=0, head_dim=1, cp_mesh=context.cp_mesh)
