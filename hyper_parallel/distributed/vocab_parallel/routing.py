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
"""Route arbitrary global row requests to vocabulary table owners."""

from __future__ import annotations

from collections.abc import Callable

import torch

from hyper_parallel.distributed.parallel_tracing import parallel_region
from hyper_parallel.distributed.ragged_collectives import exchange_counts, ragged_all_to_all, split_sizes
from .partition import VocabPartition
from .validation import validate_row_ids


@parallel_region("vocab_parallel")
def vocab_lookup(
    ids: torch.Tensor,
    local_lookup: Callable[[torch.Tensor], torch.Tensor],
    *,
    partition: VocabPartition,
    sorted_ids: bool = False,
) -> torch.Tensor:
    """Return requested rows in the shape of the ID tensor followed by the row width.

    Args:
        ids: Global int32 or int64 row IDs in arbitrary shape.
        local_lookup: Owner-local lookup returning one vector per ID on the input device.
            Called once on every owner, including for empty requests.
        partition: This table's row interval and existing communication resources.
        sorted_ids: Use the fast path for IDs already sorted in ascending order.
    """
    flat_ids = ids.reshape(-1)
    validate_row_ids(flat_ids, partition.logical_rows, partition)
    flat_ids = flat_ids.long()
    if partition.vp_size == 1:
        values = local_lookup(flat_ids)
        return values.reshape(*ids.shape, values.shape[-1])

    peers = partition.vp_size
    rows = partition.rows_per_owner
    group = partition.vp_group
    owner = torch.div(flat_ids, rows, rounding_mode="floor")
    counts = owner.new_zeros(peers).scatter_add_(0, owner, torch.ones_like(owner))
    received = exchange_counts(counts, group)
    send_counts = split_sizes(counts, flat_ids.numel())
    recv_counts = split_sizes(received)

    # The small owner indices fit exactly in float32, which keeps Ascend ArgSort on AiCore.
    permutation = None if sorted_ids else torch.argsort(owner.float(), stable=True)
    requests = flat_ids if permutation is None else flat_ids.index_select(0, permutation)
    local_ids = ragged_all_to_all(requests, send_counts, recv_counts, group) - partition.global_row_start
    validate_row_ids(local_ids, rows, partition, owner_local=True)
    values = local_lookup(local_ids)
    returned = ragged_all_to_all(values, recv_counts, send_counts, group)
    if permutation is not None:
        # Each destination occurs once. Additive scatter can corrupt rows on Ascend.
        returned = torch.empty_like(returned).index_copy_(0, permutation, returned)
    return returned.reshape(*ids.shape, values.shape[-1])
