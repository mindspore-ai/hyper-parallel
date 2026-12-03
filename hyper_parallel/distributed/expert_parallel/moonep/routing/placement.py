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
"""CPU count-table expert placement; no token transport or parameter resources."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch

from .device_routing_tables import _select_tensor_allocation


def prefer_local_expert_replicas(counts: torch.Tensor, allocation: torch.Tensor) -> torch.Tensor:
    """Refine an admitted host allocation without increasing replica traffic.

    A complete remote quota may use another expert owned by the same source,
    provided that expert still has enough home rows. This keeps every expert's
    total and every rank's work unchanged. Removing the old replica before
    adding its replacement cannot increase incoming capacity or W/G copies.
    Only substitutions retaining more source-local tokens are accepted.

    Args:
        counts: Already validated CPU INT64 [rank, expert] source histogram.
        allocation: Feasible CPU INT64 [expert, rank] result of the host allocator.

    Returns:
        An independent allocation after at most eight greedy substitutions.
        The bound keeps planning cost small; global optimality is not required.
    """
    source, target = counts.numpy(), allocation.numpy().copy()
    ranks, experts = source.shape
    home_count = experts // ranks
    for _ in range(8):
        expert, peer = np.nonzero(target)
        owner = expert // home_count
        remote = peer != owner
        expert, peer, owner = expert[remote], peer[remote], owner[remote]
        if not expert.size:
            break
        amount = target[expert, peer][:, None]
        replacement = owner[:, None] * home_count + np.arange(home_count)
        home_rows = target[replacement, owner[:, None]]
        peer_rows = target[replacement, peer[:, None]]
        old_home = target[expert, owner][:, None]
        home_source = source[owner, expert][:, None]
        peer_source = source[peer, expert][:, None]
        replacement_home = source[owner[:, None], replacement]
        replacement_peer = source[peer[:, None], replacement]
        # Local-first routing retains min(source, quota) rows per expert/rank.
        # Only these four cells change, so their difference is the exact gain.
        gain = (
            np.minimum(home_source, old_home + amount) - np.minimum(home_source, old_home)
            - np.minimum(peer_source, amount)
            + np.minimum(replacement_home, home_rows - amount) - np.minimum(replacement_home, home_rows)
            + np.minimum(replacement_peer, peer_rows + amount) - np.minimum(replacement_peer, peer_rows)
        )
        gain[(replacement == expert[:, None]) | (home_rows < amount)] = -1
        edge, choice = np.unravel_index(gain.argmax(), gain.shape)
        if gain[edge, choice] <= 0:
            break
        selected, alternative = expert[edge], replacement[edge, choice]
        home, destination, rows = owner[edge], peer[edge], amount[edge, 0]
        target[selected, destination] -= rows
        target[selected, home] += rows
        target[alternative, home] -= rows
        target[alternative, destination] += rows
    return torch.from_numpy(target)


def _cpu_transfer_quotas(home_totals: np.ndarray, targets: np.ndarray, fill: bool) -> np.ndarray:
    """Preserve first-rank tie breaking without batch-index arrays inside the small greedy loop."""
    ranks = home_totals.shape[0]
    balance = (home_totals.sum(axis=1) - targets).tolist()
    quotas = np.zeros((ranks, ranks), dtype=np.int64)
    rank_ids = range(ranks)
    for _ in range(ranks - 1):
        source = max(rank_ids, key=balance.__getitem__)
        target = min(rank_ids, key=balance.__getitem__)
        amount = -balance[target] if fill else min(balance[source], -balance[target])
        quotas[source, target] += amount
        balance[source] -= amount
        balance[target] += amount
    return quotas


def _cpu_candidates(totals: np.ndarray, ranks: int, rules: tuple[bool, ...]) -> np.ndarray:
    """Generate deterministic candidates using bounded scalar rounds on the CPU small table."""
    home_count = totals.size // ranks
    rank_ids = np.arange(ranks, dtype=np.int64)
    total = int(totals.sum())
    targets = total // ranks + (rank_ids < total % ranks).astype(np.int64)
    home_totals = totals.reshape(ranks, home_count)
    expert_order = np.argsort(-home_totals.astype(np.float32), axis=1, kind='stable')
    ordered_experts = np.take_along_axis(home_totals, expert_order, axis=1)
    expert_ends = ordered_experts.cumsum(axis=1)[:, :, None]
    candidates = []
    for fill in rules:
        quotas = _cpu_transfer_quotas(home_totals, targets, fill)
        target_order = np.argsort(-quotas.astype(np.float32), axis=1, kind='stable')
        ordered_quotas = np.take_along_axis(quotas, target_order, axis=1)
        target_ends = ordered_quotas.cumsum(axis=1)[:, None, :]
        moved_ordered = np.maximum(
            np.minimum(expert_ends, target_ends)
            - np.maximum(expert_ends - ordered_experts[:, :, None], target_ends - ordered_quotas[:, None, :]),
            0,
        )
        by_expert = np.empty_like(moved_ordered)
        np.put_along_axis(by_expert, target_order[:, None, :], moved_ordered, axis=2)
        moved = np.empty_like(by_expert)
        np.put_along_axis(moved, expert_order[:, :, None], by_expert, axis=1)
        remaining = home_totals - moved.sum(axis=2)
        moved[rank_ids, :, rank_ids] += remaining
        candidates.append(moved.reshape(totals.size, ranks))
    return np.stack(candidates)


def _cpu_candidate_metrics(allocation: np.ndarray, totals: np.ndarray, capacity: int) -> np.ndarray:
    """批量验证 CPU 候选及最小迁移证书；例如两张表返回 [2,6] 指标。"""
    batches, experts, ranks = allocation.shape
    home_count = experts // ranks
    home_ids = np.arange(experts) // home_count
    remote = home_ids[:, None] != np.arange(ranks)[None, :]
    enabled = (allocation > 0) & remote
    incoming = enabled.sum(axis=1)
    outgoing = enabled.reshape(batches, ranks, home_count, ranks).sum(axis=(2, 3))
    total = int(totals.sum())
    targets = total // ranks + (np.arange(ranks) < total % ranks)
    valid = (
        (allocation >= 0).all(axis=(1, 2))
        & (totals >= 0).all()
        & (capacity >= 0)
        & (allocation.sum(axis=2) == totals).all(axis=1)
        & (allocation.sum(axis=1) == targets).all(axis=1)
        & (incoming <= capacity).all(axis=1)
    )
    moved = (allocation * remote).sum(axis=(1, 2))
    peak = np.maximum(incoming.max(axis=1), outgoing.max(axis=1))
    copies = enabled.sum(axis=(1, 2))
    lower_bound = np.maximum(totals.reshape(ranks, home_count).sum(axis=1) - targets, 0).sum()
    certificate = valid & (moved == lower_bound)
    return np.stack((valid, moved, peak, copies, np.broadcast_to(lower_bound, (batches,)), certificate), axis=1).astype(
        np.int64
    )


def _select_host_allocation(counts: torch.Tensor, capacity: int) -> tuple[torch.Tensor, torch.Tensor]:
    """在 CPU 小计数表上选可行规划，优先采用达到迁移下界的候选。

    Args:
        counts: int64[R,E] 全局源计数；每个 EP rank 从同一次 all-gather 获得。
        capacity: 每卡最多接收的不同远程专家数，默认由调用方设为 E/R。

    Returns:
        CPU INT64 分配表 [E,R] 与七项 INT64 状态；逐条路由仍留在设备。

    Raises:
        ValueError: 计数形状、数值或容量不合法。
        RuntimeError: 两个候选均不能同时满足均衡与副本容量。

    Example:
        R=4、E=8、B=2、专家总量为 [0,0,4,4,4,4,4,4] 时，
        部分填充超出副本容量，采用填满接收卡候选，迁移 12 条。
    """
    if counts.ndim != 2 or counts.dtype != torch.int64:
        raise ValueError("MoonEP计数必须是int64[R,E]")
    ranks, experts = counts.shape
    if ranks < 1 or experts < 1 or experts % ranks:
        raise ValueError("MoonEP计数的rank数和专家数必须为正，且专家数能被rank数整除")
    if isinstance(capacity, bool) or not isinstance(capacity, Integral) or capacity < 0:
        raise ValueError("MoonEP副本容量必须是非负整数")

    # This synchronous interface serves CPU/native-descriptor consumers.
    # CollectiveExpertBinding keeps its histogram on device and uses the tensor compiler.
    if counts.device.type != "cpu":
        raise ValueError("host allocation requires the admitted CPU count table")
    cpu = counts
    source_counts = cpu.numpy()
    if np.any(source_counts < 0):
        raise ValueError("MoonEP源计数必须非负")
    totals = source_counts.sum(axis=0)
    if ranks == 1:
        allocation = totals.reshape(experts, 1).copy()
        score = _cpu_candidate_metrics(allocation[None], totals, capacity)[0]
        return torch.from_numpy(allocation), torch.from_numpy(np.append(score, 0))

    # 自然路由通常由第一条候选直接获得 M=M0 证书。只在未获证书时
    # 生成填满接收卡候选，避免每层无条件构造第二张 [E,R] 小表。
    first = _cpu_candidates(totals, ranks, (False,))
    first_score = _cpu_candidate_metrics(first, totals, capacity)
    if first_score[0, 5]:
        return torch.from_numpy(first[0].copy()), torch.from_numpy(np.append(first_score[0], 0))
    if ranks == 2:
        fallback, fallback_score = first[0], first_score[0]
    else:
        second = _cpu_candidates(totals, ranks, (True,))
        fallback = second[0]
        fallback_score = _cpu_candidate_metrics(second, totals, capacity)[0]
    if not fallback_score[0]:
        raise RuntimeError(
            f"MoonEP快速规划无法满足均衡及副本容量 B={capacity}；"
            f"候选指标={[first_score[0].tolist(), fallback_score.tolist()]}"
        )
    return torch.from_numpy(fallback.copy()), torch.from_numpy(np.append(fallback_score, 1))


def select_expert_allocation(
    counts: torch.Tensor, capacity: int, *, implementation: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the existing managed allocation policy using a static execution mode.

    Args:
        counts: INT64 [rank, expert] table. Host mode requires an already admitted CPU table.
        capacity: Maximum number of distinct remote experts received per rank.
        implementation: Explicit host or tensor mode; never inferred from the input device.

    Returns:
        INT64 allocation [expert, rank] and status [valid, moved, peak, copies, lower_bound,
        certificate, fallback]. Tensor mode keeps both outputs on the input device and
        defers data-dependent invalidity to the caller's existing HostControl boundary.

    Raises:
        ValueError: Invalid static shape, dtype, capacity or implementation.
        RuntimeError: Host mode cannot produce a feasible placement.
    """
    if implementation not in ("host", "tensor"):
        raise ValueError("allocation implementation must be host or tensor")
    if counts.ndim != 2 or counts.dtype != torch.int64:
        raise ValueError("MoonEP counts must be an INT64 [rank, expert] table")
    ranks, experts = counts.shape
    if ranks < 1 or experts < 1 or experts % ranks:
        raise ValueError("expert count must be positive and divisible by the positive rank count")
    if isinstance(capacity, bool) or not isinstance(capacity, Integral) or capacity < 0:
        raise ValueError("replica capacity must be a nonnegative integer")
    if implementation == "host":
        return _select_host_allocation(counts, capacity)
    return _select_tensor_allocation(counts, capacity)



@dataclass(frozen=True)
class RoutingPlacement:
    """Logical source counts and destination quotas consumed by a physical planner."""

    counts: torch.Tensor
    allocation: torch.Tensor
    status: torch.Tensor

    @property
    def fallback(self) -> bool:
        """Read the fallback bit from an already-host-resident status tensor."""
        return bool(self.status[-1])


def plan_host_placement(counts: torch.Tensor, capacity: int, *, prefer_local: bool = False) -> RoutingPlacement:
    """Build the common host placement without choosing its wire representation."""
    allocation, status = select_expert_allocation(counts, capacity, implementation="host")
    if prefer_local:
        allocation = prefer_local_expert_replicas(counts, allocation)
    return RoutingPlacement(counts, allocation, status)
