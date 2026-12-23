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
"""Prepare teacher-forced MTP inputs over contiguous context-parallel shards."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import nn


@dataclass(frozen=True)
class MTPSequence:
    """CP-local, fixed-length inputs, decoder metadata and optional targets in prediction order."""

    input_ids: tuple[torch.Tensor, ...]
    decoder_kwargs: tuple[dict[str, Any], ...]
    targets: tuple[torch.Tensor, ...]


def _extend_mtp_fields(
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


def _mtp_layout(
    input_ids: torch.Tensor, document_ends: Sequence[int] | None, rank: int, size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Map local rows to their global packed document and exclusive end."""
    batch, length = input_ids.shape
    width = length * size
    row_ends = tuple(range(width, batch * width + 1, width))
    ends = row_ends if document_ends is None else tuple(document_ends)
    if (not ends or ends[-1] != row_ends[-1] or not set(row_ends).issubset(ends)
            or any(not isinstance(end, int) or isinstance(end, bool) or end <= start
                   for start, end in zip((0, *ends), ends))):
        raise ValueError("MTP document_ends must increase and cover every global batch row")
    row_start = torch.arange(batch, device=input_ids.device)[:, None] * width
    columns = rank * length + torch.arange(length, device=input_ids.device)
    slots = row_start + columns
    boundaries = slots.new_tensor(ends)
    sequence_ids = torch.searchsorted(boundaries, slots, right=True)
    return sequence_ids, boundaries[sequence_ids] - slots, width - columns, ends


def _mtp_fields(
    input_ids: torch.Tensor, position_ids: torch.Tensor,
    next_token_labels: torch.Tensor | None, token_mask: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Validate each local field before packing it into a CP message."""
    if input_ids.ndim != 2 or input_ids.numel() == 0 or input_ids.dtype != torch.long:
        raise ValueError("MTP input_ids must be a nonempty int64 [B, S] tensor")
    fields = {"input_ids": input_ids, "position_ids": position_ids}
    if next_token_labels is not None:
        fields["labels"] = next_token_labels
    if token_mask is not None:
        fields["token_mask"] = token_mask
    for name, value in fields.items():
        dtype = torch.bool if name == "token_mask" else torch.long
        if value is None or value.shape != input_ids.shape or value.dtype != dtype or value.device != input_ids.device:
            raise ValueError(f"MTP {name} must have dtype {dtype} and match the local input IDs")
    return fields


def prepare_mtp_inputs(
    input_ids: torch.Tensor, *, num_depths: int, position_ids: torch.Tensor,
    next_token_labels: torch.Tensor | None = None, document_ends: Sequence[int] | None = None,
    token_mask: torch.Tensor | None = None, loss_mask: torch.Tensor | None = None,
    cp_group: dist.ProcessGroup | None = None,
    ignore_index: int = -100,
) -> MTPSequence:
    """Prepare all fixed-length prediction inputs before running the MTP layers.

    Args:
        input_ids: Local int64 token IDs [B, S].
        num_depths: Number of future-token prediction steps.
        position_ids: Local int64 rotary positions [B, S].
        next_token_labels: Optional aligned main-LM targets, already shifted once globally.
            At the end of the global input window a valid label may refer to a token
            outside that window. Use ignore_index when that token is unavailable.
        document_ends: Global cumulative physical document ends without a leading zero.
            Each batch row ends a document. Defaults to one document per row.
        token_mask: Optional local boolean validity mask with padding at document tails.
        loss_mask: Optional binary supervision mask aligned with next_token_labels.
            Masked prompt tokens remain valid conditioning inputs.
        cp_group: CP group of contiguous equal-length shards in rank order. All ranks
            supply the same fields and depth count. None selects a local sequence.
        ignore_index: Value for unsupervised targets.

    Returns:
        Per-depth local IDs, decoder metadata and targets. Targets are empty without labels.
    """
    if isinstance(num_depths, bool) or not isinstance(num_depths, int) or num_depths < 1:
        raise ValueError("MTP num_depths must be a positive integer")
    fields = _mtp_fields(input_ids, position_ids, next_token_labels, token_mask)
    if loss_mask is not None:
        if next_token_labels is None or loss_mask.shape != input_ids.shape or loss_mask.device != input_ids.device:
            raise ValueError("MTP loss_mask requires aligned next_token_labels and must match local input IDs")
        fields["labels"] = next_token_labels.masked_fill(loss_mask == 0, ignore_index)
    rank, size = (dist.get_rank(cp_group), dist.get_world_size(cp_group)) if cp_group is not None else (0, 1)
    sequence_ids, remaining, row_remaining, ends = _mtp_layout(input_ids, document_ends, rank, size)
    # With padding, also check the physical successor of each shifted input.
    width = num_depths + int(token_mask is not None and next_token_labels is not None)
    extended = _extend_mtp_fields(fields, width, cp_group, rank, size)
    real = extended["token_mask"].bool() if token_mask is not None else None
    length = input_ids.shape[1]

    def valid_at(offset: int) -> torch.Tensor:
        """Check whether a future token is real and in the query's document.

        Args:
            offset: Distance from the query to the future token.
        """
        same_document = remaining > offset
        if real is None:
            return same_document
        return same_document & token_mask & real[:, offset:offset + length]

    # A depth's target token is the following depth's input. Compute its mask once.
    last_offset = num_depths + int(next_token_labels is not None)
    masks = {offset: valid_at(offset) for offset in range(1, last_offset + 1)}
    ids, metadata, targets = [], [], []
    for depth in range(1, num_depths + 1):
        valid = masks[depth]
        window = slice(depth, depth + length)
        ids.append(extended["input_ids"][:, window].masked_fill(~valid, 0))
        metadata.append({
            "position_ids": extended["position_ids"][:, window].masked_fill(~valid, 0),
            "token_mask": valid, "sequence_ids": sequence_ids, "num_sequences": len(ends), "actual_seq_len": ends,
        })
        if next_token_labels is not None:
            # An S+1 window may supply one extra label (e.g. EOS) at the global row end.
            supervised = valid & (masks[depth + 1] | (row_remaining == depth + 1))
            targets.append(extended["labels"][:, window].masked_fill(~supervised, ignore_index))
    return MTPSequence(tuple(ids), tuple(metadata), tuple(targets))
