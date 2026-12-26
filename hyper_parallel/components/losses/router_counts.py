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
"""Microbatch-scoped count reductions for eager Gate training."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.components.losses.aux_loss import (
    _local_global_counts, _local_router_stats, _normalize_scores_and_mask, _switch_scale,
)


@dataclass
class _Entry:
    """Small per-expert sufficient statistics, independent of the number of tokens."""

    counts: torch.Tensor
    probabilities: torch.Tensor | None
    metric: torch.Tensor
    top_k: int
    tracker: Any = None
    switch_scale: torch.Tensor | None = None

    @torch.no_grad()
    def finish(self, counts: torch.Tensor) -> None:
        """Finalize both the log-only scalar and the local probability derivative."""
        rows = counts.shape[0] if counts.ndim == 2 else 1
        if counts.ndim == 2:
            tokens = torch.div(counts.float().sum(), self.top_k * rows, rounding_mode="floor")
        else:
            tokens = counts.sum().float() / self.top_k
        if self.tracker is not None:
            self.tracker.global_tokens_per_expert.add_(counts)
            self.tracker.ga_steps.add_(1)
            counts = self.tracker.global_tokens_per_expert.float() / self.tracker.ga_steps.float()
        scale = _switch_scale(counts, tokens, self.top_k)
        self.metric.copy_((self.probabilities * counts).sum() * scale / rows)
        self.counts = counts
        self.switch_scale = scale
        self.probabilities = None
        self.tracker = None


class _LocalSwitch(torch.autograd.Function):
    """Route the existing auxiliary scale to the linear Switch term once counts are known."""

    @staticmethod
    def forward(ctx: Any, probabilities: torch.Tensor, entry: _Entry) -> torch.Tensor:
        """Create a gradient edge only. The detached metric is populated separately."""
        ctx.entry = entry
        return probabilities.new_zeros(())

    @staticmethod
    def backward(ctx: Any, scale: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Use the derivative of sum(local probabilities * reduced counts) times the Switch scale."""
        entry = ctx.entry
        if entry.switch_scale is None:
            raise RuntimeError("Router count reductions must complete before backward")
        # Preserve the eager loss's backward operation order, including
        # division by the physical batch size before multiplying counts.
        if entry.counts.ndim == 2:
            scale = scale / entry.counts.shape[0]
        return (scale * entry.switch_scale) * entry.counts, None


class _CountBatch:
    """Pack only entries with identical ordered reduction axes and device."""

    def __init__(self) -> None:
        self.buckets: dict[tuple, list[_Entry]] = {}

    def add(
            self, gate: Any, name: str, groups: tuple, scores: torch.Tensor, indices: torch.Tensor,
            valid: torch.Tensor | None, rows: tuple[torch.Tensor, int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Register local statistics and return the gradient carrier and detached metric."""
        if name == "global_aux_loss":
            probs, mask, experts = _normalize_scores_and_mask(scores, valid)
            counts = _local_global_counts(indices, valid, experts)
            probabilities = (probs * mask.unsqueeze(-1)).sum(dim=0)
        else:
            counts, probabilities = _local_router_stats(scores, indices, valid, *(rows or ()))
        entry = _Entry(counts, probabilities.detach(), probabilities.new_zeros(()), indices.shape[1],
                       gate if name == "global_aux_loss" else None)
        self.buckets.setdefault((tuple(groups), counts.device), []).append(entry)
        return _LocalSwitch.apply(probabilities, entry), entry.metric

    @torch.no_grad()
    def finish(self) -> None:
        """Reduce one flat count vector per compatible bucket and communication axis."""
        for (groups, _), entries in self.buckets.items():
            # A global tracker requires int64. Promote the other integral counts
            # in a mixed bucket so that large global counts stay exact.
            dtype = torch.int64 if any(e.tracker is not None for e in entries) else torch.float32
            packed = torch.cat([e.counts.reshape(-1).to(dtype) for e in entries])
            for group in groups:
                dist.all_reduce(packed, group=group)
            for entry, part in zip(entries, packed.split([e.counts.numel() for e in entries])):
                entry.finish(part.view_as(entry.counts).to(entry.counts.dtype))
        self.buckets.clear()


_ACTIVE: ContextVar[_CountBatch | None] = ContextVar("router_count_batch", default=None)


def active_router_counts() -> _CountBatch | None:
    """Return the current eager training batch, if any."""
    return _ACTIVE.get() if torch.is_grad_enabled() else None


@contextmanager
def batch_router_counts(forward_context: Any = None) -> Iterator[None]:
    """Complete counts on successful model forward exit, before logging or backward.

    Args:
        forward_context: Optional context or factory for the existing Trainer forward.
    """
    context = forward_context() if callable(forward_context) else forward_context
    batch = _CountBatch()
    with context if context is not None else nullcontext():
        token = _ACTIVE.set(batch)
        try:
            yield
        finally:
            _ACTIVE.reset(token)
    batch.finish()
