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
"""Batched future-token exchange across contiguous CP owners."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn


def extend_mtp_fields(
    fields: dict[str, torch.Tensor], width: int, group: dist.ProcessGroup | None, rank: int, size: int,
) -> dict[str, torch.Tensor]:
    """Append future token metadata, batching all depths and peers into one exchange."""
    batch, length = fields["input_ids"].shape
    if size == 1:
        return {name: nn.functional.pad(value, (0, width)) for name, value in fields.items()}

    # Pack only the boundary. A very short shard may require pieces from several right peers.
    prefix = torch.stack([value[:, :width] for value in fields.values()], dim=-1)
    operations = []
    received = []
    for offset in range(1, min(size - 1, (width + length - 1) // length) + 1):
        count = min(length, width - (offset - 1) * length)
        if rank >= offset:
            peer = dist.get_global_rank(group, rank - offset)
            operations.append(dist.P2POp(dist.isend, prefix[:, :count].contiguous(), peer, group))
        if rank + offset < size:
            peer = dist.get_global_rank(group, rank + offset)
            received.append(prefix.new_empty((batch, count, len(fields))))
            operations.append(dist.P2POp(dist.irecv, received[-1], peer, group))
    for request in dist.batch_isend_irecv(operations):
        request.wait()

    missing = width - min(width, (size - 1 - rank) * length)
    if missing:
        received.append(prefix.new_zeros((batch, missing, len(fields))))
    halo = received[0] if len(received) == 1 else torch.cat(received, dim=1)
    return {name: torch.cat((value, halo[..., i]), dim=1) for i, (name, value) in enumerate(fields.items())}
