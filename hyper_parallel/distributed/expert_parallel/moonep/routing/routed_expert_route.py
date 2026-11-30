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
"""Shared range compilation for device dispatch and Megakernel experts."""
from __future__ import annotations

import numpy as np
import torch

from hyper_parallel.distributed.expert_parallel.moonep import routed_experts_provider


def _checked_tables(counts: torch.Tensor, allocation: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Validate small host tables before performing fixed-width prefix arithmetic."""
    for name, value in (("counts", counts), ("allocation", allocation)):
        if value.device.type != "cpu" or value.dtype != torch.int64 or value.ndim != 2:
            raise ValueError(f"{name} must be a CPU int64 matrix")
        if bool((value < 0).any()):
            raise ValueError(f"{name} must contain nonnegative counts")
    ranks, experts = counts.shape
    if ranks < 1 or experts < 1 or allocation.shape != (experts, ranks):
        raise ValueError("counts [R,E] and allocation [E,R] must have positive matching dimensions")
    # Python integers detect overflow before NumPy cumsum can silently wrap.
    source_total = sum(sum(row) for row in counts.tolist())
    target_total = sum(sum(row) for row in allocation.tolist())
    if max(source_total, target_total) > np.iinfo(np.int64).max:
        raise ValueError("route row offsets exceed the signed int64 ABI")
    source, target = counts.numpy(), allocation.numpy()
    if not np.array_equal(source.sum(axis=0), target.sum(axis=1)):
        raise ValueError("placement must preserve every expert's selection count")
    return source, target


def _compile_rank(
    source: np.ndarray, target: np.ndarray, rank: int, *, local_first: bool = False
) -> routed_experts_provider.RouteDescriptor:
    """Match local rows first when requested, then intersect remaining prefixes."""
    kept = np.minimum(source, target.T) if local_first else np.zeros_like(source)
    remaining_source, remaining_target = source - kept, target - kept.T
    source_end, target_end = remaining_source.cumsum(axis=0), remaining_target.cumsum(axis=1)
    source_begin, target_begin = source_end - remaining_source, target_end - remaining_target
    source_offsets = source.cumsum(axis=1) - source
    target_offsets = target.cumsum(axis=0) - target
    send_begin = np.maximum(source_begin[rank, :, None], target_begin)
    sent = np.maximum(np.minimum(source_end[rank, :, None], target_end) - send_begin, 0)
    receive_begin = np.maximum(source_begin, target_begin[None, :, rank])
    received = np.maximum(np.minimum(source_end, target_end[None, :, rank]) - receive_begin, 0)
    if local_first:
        # Removing min(source, target) leaves at most one nonzero local side,
        # so no residual self edge competes with these retained selections.
        sent[:, rank] = kept[rank]
        received[rank, :] = kept[rank]
    outgoing, incoming = [], []
    for expert, dst in zip(*np.nonzero(sent)):
        begin = int(send_begin[expert, dst])
        source_row = int(source_offsets[rank, expert])
        target_row = int(target_offsets[expert, dst])
        if not local_first or dst != rank:
            source_row += int(kept[rank, expert]) + begin - int(source_begin[rank, expert])
            target_row += int(kept[dst, expert]) + begin - int(target_begin[expert, dst])
        outgoing.append(
            routed_experts_provider.RouteEdge(
                rank,
                int(dst),
                int(expert),
                source_row,
                target_row,
                int(sent[expert, dst]),
            )
        )
    for src, expert in zip(*np.nonzero(received)):
        begin = int(receive_begin[src, expert])
        source_row = int(source_offsets[src, expert])
        target_row = int(target_offsets[expert, rank])
        if not local_first or src != rank:
            source_row += int(kept[src, expert]) + begin - int(source_begin[src, expert])
            target_row += int(kept[rank, expert]) + begin - int(target_begin[expert, rank])
        incoming.append(
            routed_experts_provider.RouteEdge(
                int(src),
                rank,
                int(expert),
                source_row,
                target_row,
                int(received[src, expert]),
            )
        )
    active = np.flatnonzero(target[:, rank])
    return routed_experts_provider.RouteDescriptor(
        rank,
        source.shape[0],
        int(source[rank].sum()),
        int(target[:, rank].sum()),
        tuple(int(expert) for expert in active),
        tuple(int(end) for end in target[active, rank].cumsum()),
        tuple(outgoing),
        tuple(incoming),
    )


def compile_routed_rank_route(
    counts: torch.Tensor, allocation: torch.Tensor, rank: int, *, local_first: bool = False
) -> routed_experts_provider.RouteDescriptor:
    """Compile one rank's actual incoming and outgoing selection intervals.

    Args:
        counts: CPU int64 [source PE, global expert] histogram.
        allocation: CPU int64 [global expert, target PE] MoonEP allocation.
        rank: PE within the admitted expert group.
        local_first: Retain every selection that fits its source PE's assigned
            expert rows before routing the remainder; allocation stays fixed.

    Returns:
        The immutable local descriptor, with the same source ordering as the
        complete route collection. Remote-only edges are never materialized.

    Raises:
        ValueError: Invalid tables, lost selections, or a rank outside the group.
    """
    source, target = _checked_tables(counts, allocation)
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < source.shape[0]:
        raise ValueError("route rank must identify a PE in the expert group")
    return _compile_rank(source, target, rank, local_first=local_first)
