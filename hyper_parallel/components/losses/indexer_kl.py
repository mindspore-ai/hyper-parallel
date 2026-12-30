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
"""Step-scoped normalization of replicated DSA and CSA2 students."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.losses.aux_loss import aux_loss_auto_scale
from hyper_parallel.core.activation_memory.recompute_state import get_recompute_state


_CURRENT_STEP: ContextVar[IndexerKLStep | None] = ContextVar("indexer_kl_step", default=None)
_CHECKPOINT_STEP = object()


def current_indexer_kl() -> IndexerKLStep | None:
    """Recover the original microbatch's policy on checkpoint worker threads."""
    if torch.compiler.is_compiling():
        return None
    checkpoint = get_recompute_state()
    if checkpoint is None:
        return _CURRENT_STEP.get()
    return checkpoint.get_resource(_CHECKPOINT_STEP, _CURRENT_STEP.get)


def _student_parameters(model: nn.Module) -> set[int]:
    """Resolve explicit student owners and reject parameters also used by the backbone."""
    students = set()
    for layer in model.modules():
        provider = getattr(layer, "indexer_kl_student", None)
        student = provider() if callable(provider) else None
        if student is not None:
            students.add(student)
    if not students:
        raise ValueError("Indexer KL requires an enabled DSA or CSA2 Indexer")

    owned = Counter(id(p) for s in students for _, p in s.named_parameters(remove_duplicate=False))
    uses = Counter(id(p) for _, p in model.named_parameters(remove_duplicate=False) if id(p) in owned)
    if owned != uses:
        raise ValueError("Global query normalization requires KL-only parameters, found a shared student")
    return set(owned)


class IndexerKLStep:
    """Count real queries once per microbatch and measure only the actual injected objective."""

    def __init__(self, model: nn.Module, *, global_query_mean: bool, data_size: int) -> None:
        """Bind student ownership after parallelization and before the first microbatch."""
        self.global_query_mean = global_query_mean
        self.data_size = data_size
        students = _student_parameters(model)
        self.student_ids = students if global_query_mean else set()
        self.query_divisor = 1
        self.sample = False
        self.queries: torch.Tensor | None = None
        self._counted = False
        self._contributions: list[torch.Tensor] = []

    def begin(self, sample: bool) -> None:
        """Discard any incomplete step, including contributions from a failed backward."""
        self.sample = sample
        self.queries = None
        self.query_divisor = 1
        self._contributions.clear()

    @contextmanager
    def microbatch(self) -> Iterator[None]:
        """Keep one scope alive through forward, replay and backward."""
        self._counted = False
        token = _CURRENT_STEP.set(self if self.global_query_mean or self.sample else None)
        try:
            yield
            if self.global_query_mean and not self._counted:
                raise RuntimeError("No Indexer KL was attached during the microbatch")
        finally:
            _CURRENT_STEP.reset(token)

    def attach(
        self, output: torch.Tensor, loss: torch.Tensor, *, rows: int,
        valid: int | torch.Tensor | None, groups: tuple[Any, ...] = (),
    ) -> torch.Tensor:
        """Inject a coefficient-scaled KL and optionally observe its actual backward seed.

        Args:
            output: Gradient carrier returned unchanged.
            loss: Local weighted mean, including any legacy CP fraction.
            rows: Actual divisor used by the operator adapter, including masked rows.
            valid: Owner query count or physical validity mask shared by all layers.
            groups: Legacy groups for combining the task-loss multiplier.
        """
        seed = None
        if self.global_query_mean:
            if valid is None:
                raise ValueError("global_query_mean requires physical query validity from the batch runtime")
            if not self._counted:
                count = valid.sum(dtype=torch.int64) if isinstance(valid, torch.Tensor) else loss.new_tensor(
                    valid, dtype=torch.int64,
                )
                self.queries = count if self.queries is None else self.queries + count
                self._counted = True
            # Cancel the kernel mean and FSDP's DP x CP average. The full step
            # denominator is available only after the last streamed microbatch.
            seed = float(self.data_size * rows)
            groups = ()

        if self.sample and torch.is_grad_enabled() and loss.requires_grad:
            value = loss.detach().float()

            def observe(multiplier: torch.Tensor) -> None:
                """Record the actual backward seed once, including legacy CSA2's remote task count."""
                # Forward-only checkpoint invocations never run this hook.
                self._contributions.append(value * multiplier.detach().float())

            loss.register_hook(observe)
        return aux_loss_auto_scale(output, loss, scale_reduce_groups=groups, backward_scale=seed)

    def local_objective(self, reference: torch.Tensor) -> torch.Tensor:
        """Undo DP/CP compensation before the detached step SUM, including empty ranks."""
        if not self._contributions:
            return reference.new_zeros((), dtype=torch.float32)
        numerator = torch.stack(self._contributions).sum() / self.data_size
        self._contributions.clear()
        return numerator
