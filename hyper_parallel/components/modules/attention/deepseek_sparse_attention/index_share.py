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
"""Immutable DSA sharing schedules and per-invocation state for token routing."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
from torch.utils._pytree import register_dataclass


def _config_option(config: Any, name: str) -> Any:
    """Read a HyperParallel override before its model-config alias."""
    override = getattr(config, f"dsa_{name}", None)
    return getattr(config, name, None) if override is None else override


def _periodic_roles(config: Any, count: int) -> tuple[str, ...] | None:
    """Build a periodic role list when frequency or offset is supplied."""
    frequency = _config_option(config, "index_topk_freq")
    offset = _config_option(config, "index_skip_topk_offset")
    if frequency is None and offset is None:
        return None
    frequency = 4 if frequency is None else frequency
    offset = 0 if offset is None else offset
    if (
        not isinstance(frequency, int) or isinstance(frequency, bool) or frequency < 1
        or not isinstance(offset, int) or isinstance(offset, bool) or offset < 0
    ):
        raise ValueError("DSA index frequency must be a positive integer and offset a nonnegative integer")
    if not count and frequency > 1:
        raise ValueError("Indexer sharing requires num_hidden_layers")
    # Keep layer zero as the initial producer, including with an explicit zero offset.
    schedule_offset = max(offset, 1)
    return tuple("full" if max(index - schedule_offset + 1, 0) % frequency == 0 else "shared"
                 for index in range(count))


def _indexer_roles(config: Any, count: int) -> tuple[str, ...] | None:
    """Validate the explicit list before considering the periodic schedule."""
    roles = _config_option(config, "indexer_types")
    if roles is None:
        return _periodic_roles(config, count)
    if not isinstance(roles, (tuple, list)) or len(roles) != count:
        raise ValueError("dsa_indexer_types must have num_hidden_layers entries")
    if roles and (roles[0] != "full" or any(role not in ("full", "shared") for role in roles)):
        raise ValueError("dsa_indexer_types must start with 'full' and contain only 'full'/'shared'")
    return tuple(roles)


@dataclass(frozen=True)
class IndexShareState:
    """Forward-local selection with optional Indexer projections or MTP KV."""

    leader: int
    topk: torch.Tensor | None
    projections: tuple[torch.Tensor, ...]
    query_shape: tuple[int, int]
    index_topk: int
    device: torch.device
    kv_bank: tuple[torch.Tensor, ...] | None = None
    lengths: tuple[tuple[int, ...], tuple[int, ...]] | None = None

    def validate(
        self, leader: int, query: torch.Tensor,
        *, use_dense: bool, index_topk: int,
    ) -> None:
        """Check that the supplied state belongs to this layer's sharing group and stage.

        Args:
            leader: Layer number of the Full producer within this stack.
            query: Current decoder input used to check shape and device.
            use_dense: Whether the invocation uses dense warm-up.
            index_topk: Expected Top-K token budget.
        """
        if self.leader != leader:
            raise ValueError(f"Shared DSA requires state from Full layer {leader}")
        if (
            (self.topk is None) != use_dense or self.query_shape != query.shape[:2]
            or self.device != query.device or index_topk != self.index_topk
        ):
            raise ValueError("Shared DSA requires matching stage, query shape, device and Top-K size")


# Reentrant checkpoint must expose student and KV tensors to autograd across group members.
register_dataclass(IndexShareState)


@dataclass(frozen=True)
class IndexShareRole:
    """Work for one logical call. Local and CP attention use the same decisions."""

    leader: int | None = None
    shared: bool = False
    share_kv: bool = False
    project_indexer: bool = True
    # Number of teachers training this student. Zero skips KL, one is local KL.
    teachers: int = 1

    def coefficient(self, loss: float) -> float:
        """Divide a group's coefficient equally between its teachers.

        Args:
            loss: Unscaled Indexer loss coefficient.
        """
        return loss / self.teachers if self.teachers else 0.0

    def publish(
        self, hidden: torch.Tensor, topk: torch.Tensor | None, budget: int,
        projections: tuple[torch.Tensor, ...], bank: tuple[torch.Tensor, ...],
        lengths: tuple[tuple[int, ...], tuple[int, ...]] | None,
    ) -> IndexShareState | None:
        """Save only the operands needed by later calls, keeping their gradient edges.

        Args:
            hidden: Decoder activations defining the local input layout.
            topk: Discrete selection, absent during dense warm-up.
            budget: Token budget of the selection.
            projections: Indexer operands used by the group's teachers.
            bank: Post-exchange latent KV and rotary keys.
            lengths: Packed document boundaries in the owner layout.
        """
        if self.leader is None:
            return None
        return IndexShareState(
            leader=self.leader, topk=None if topk is None else topk.detach(),
            projections=projections if self.teachers > 1 else (),
            query_shape=tuple(hidden.shape[:2]), index_topk=budget, device=hidden.device,
            kv_bank=bank if self.share_kv else None, lengths=lengths,
        )


@lru_cache(maxsize=32)
def _groups(
    roles: tuple[str, ...], served: bool, share_kv: bool,
) -> tuple[IndexShareRole, ...]:
    """Compile each Full and its following Shared steps, including singleton groups."""
    starts = [i for i, role in enumerate(roles) if role == "full"]
    result = []
    for start, end in zip(starts, starts[1:] + [len(roles)]):
        size = end - start
        bank = share_kv and size > 1
        result.append(IndexShareRole(start, share_kv=bank, teachers=size if served else 1))
        consumer = IndexShareRole(start, shared=True, share_kv=bank, project_indexer=False,
                                  teachers=size if served else 0)
        result.extend([consumer] * (size - 1))
    return tuple(result)


@dataclass(frozen=True)
class IndexSharePlan:
    """Attention roles in a single stack, with optional reuse of the same physical layer."""

    initial: IndexShareRole
    steps: tuple[IndexShareRole, ...] = ()
    sparse_only: bool = False

    @property
    def owns_indexer(self) -> bool:
        """Sparse-only consumers still train their own Indexer in dense warm-up."""
        return self.initial.project_indexer or self.sparse_only

    @classmethod
    def build(cls, config: Any, layer_idx: int | None) -> IndexSharePlan:
        """Resolve the stack-local role before allocating the layer's parameters."""
        count = getattr(config, "num_hidden_layers", 0)
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("num_hidden_layers must be a nonnegative integer")
        mode = getattr(config, "dsa_index_share_loss", "served")
        if mode not in ("leader", "served"):
            raise ValueError("dsa_index_share_loss must be 'leader' or 'served'")
        roles = _indexer_roles(config, count)
        if roles is None or "shared" not in roles:
            return cls(IndexShareRole())
        if not isinstance(layer_idx, int) or isinstance(layer_idx, bool) or not 0 <= layer_idx < count:
            raise ValueError("Indexer sharing requires a zero-based global layer_idx within num_hidden_layers")
        if getattr(config, "dsa_index_share_topk_offload", False):
            raise ValueError("Indexer sharing does not yet support Top-K offload")
        share_kv = getattr(config, "dsa_index_share_kv", False)
        sparse_only = getattr(config, "dsa_index_share_sparse_only", False)
        if not isinstance(share_kv, bool) or not isinstance(sparse_only, bool):
            raise ValueError("DSA KV reuse and sparse-only sharing must be boolean")
        steps = _groups(roles, mode == "served", share_kv)
        return cls(steps[layer_idx], steps, sparse_only)

    def resolve(
        self, step: int | None, previous: IndexShareState | None, hidden: torch.Tensor, *,
        dense: bool, topk: int, lengths: tuple[tuple[int, ...], tuple[int, ...]] | None,
    ) -> tuple[IndexShareRole, IndexShareState | None]:
        """Select a role by logical call index and validate inputs before collectives."""
        role = self.initial
        if step is not None:
            if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step < len(self.steps):
                raise ValueError("index_step must identify a configured IndexShare role")
            role = self.steps[step]
            if role.project_indexer and not self.owns_indexer:
                raise ValueError("A Shared layer without an Indexer cannot serve as a Full layer")
        if self.sparse_only and dense:
            role = IndexShareRole(role.leader, shared=role.shared)
        if not role.shared:
            return role, None
        if previous is None:
            raise ValueError(f"Shared DSA requires state from Full layer {role.leader}")
        previous.validate(role.leader, hidden, use_dense=dense, index_topk=topk)
        if previous.lengths != lengths:
            raise ValueError("Shared DSA requires matching document lengths")
        if role.share_kv and previous.kv_bank is None:
            raise ValueError("Shared DSA requires the KV bank from its Full layer")
        if role.teachers > 1 and not previous.projections:
            raise ValueError("Served IndexShare requires the Full layer's Indexer projections")
        return role, previous
