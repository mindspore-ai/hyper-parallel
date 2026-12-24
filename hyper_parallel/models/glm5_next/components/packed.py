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
"""Document boundaries shared by GLM recurrent and sparse attention."""

from typing import Any

import torch

from hyper_parallel.data.constants import IGNORE_INDEX


def document_targets(batch: dict[str, Any]) -> dict[str, Any]:
    """Align both target shifts and compute per-document LM/MTP counts before sharding."""
    offsets = batch["cu_seq_lens"].long()
    ends = offsets[1:] - 1
    labels = batch["shift_labels"]
    future = labels.roll(-1, dims=1)
    next_ids = batch["input_ids"].roll(-1, dims=1)
    future[:, ends] = IGNORE_INDEX
    next_ids[:, ends] = 0
    valid = torch.cat((labels, future)).ne(IGNORE_INDEX)
    prefix = torch.nn.functional.pad(valid.long().cumsum(1), (1, 0))
    counts = prefix[:, offsets].diff(dim=1)
    return dict(batch, mtp_input_ids=next_ids, mtp_labels=future, mtp_counts=counts.sum(1),
                document_counts=counts)


def document_scales(offsets: tuple[int, ...], counts: torch.Tensor, rank: int, length: int,
                    pool_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Map document weights to local queries and complete blocks in their visible KV prefixes.

    Args:
        offsets: Global document boundaries including zero.
        counts: Global supervised token counts per document.
        rank: Chronological CP rank.
        length: Number of local queries.
        pool_size: Number of original keys per pooled key.
    """
    start = rank * length
    stop = start + length
    scale = counts.float() * offsets[-1] / counts.sum().clamp_min(1) / counts.new_tensor(offsets).diff()
    queries, blocks = [], []
    for i, (left, right) in enumerate(zip(offsets, offsets[1:])):
        end = min(right, stop)
        size = end - max(left, start)
        if size > 0:
            queries.append(scale[i].expand(size))
            blocks.append(scale[i].expand((end - left) // pool_size))
    return torch.cat(queries), torch.cat(blocks)
