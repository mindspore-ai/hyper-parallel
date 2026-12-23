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

from dataclasses import dataclass, replace
from typing import Any

import torch
from torch.utils._pytree import register_dataclass

from hyper_parallel.components.modules.common.mtp_config import MTPConfig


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
            leader: Global layer number of the required Full producer.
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


def _groups(
    roles: tuple[str, ...], offset: int, served: bool, share_kv: bool,
) -> tuple[IndexShareRole, ...]:
    """Compile each Full and its following Shared steps, including singleton groups."""
    if "shared" not in roles:
        return (IndexShareRole(),) * len(roles)
    starts = [i for i, role in enumerate(roles) if role == "full"]
    result = []
    for start, end in zip(starts, starts[1:] + [len(roles)]):
        size = end - start
        leader = offset + start
        bank = share_kv and size > 1
        result.append(IndexShareRole(leader, share_kv=bank, teachers=size if served else 1))
        consumer = IndexShareRole(leader, shared=True, share_kv=bank, project_indexer=False,
                                  teachers=size if served else 0)
        result.extend([consumer] * (size - 1))
    return tuple(result)


def _validate_mtp_roles(roles: Any, depth: int | None) -> tuple[str, ...]:
    """Require a producer before the first consumer and one role per logical prediction."""
    if not isinstance(roles, (tuple, list)) or not roles or (depth is not None and len(roles) != depth):
        raise ValueError("mtp_dsa_indexer_types must have one entry per logical step (mtp_num_layers)")
    roles = tuple(str(role).strip().lower() for role in roles)
    if roles[0] != "full" or set(roles) - {"full", "shared"}:
        raise ValueError("mtp_dsa_indexer_types must start with 'full' and contain only 'full'/'shared'")
    return roles


def _mtp_roles(
    config: Any, offset: int, served: bool, mtp: MTPConfig,
) -> tuple[tuple[IndexShareRole, ...], bool]:
    """Translate the old single-group switch and explicit depth list once at construction."""
    roles = getattr(config, "mtp_dsa_indexer_types", None)
    legacy = getattr(config, "index_share_for_mtp_iteration", False)
    share_kv = getattr(config, "mtp_share_kv_cache", legacy and roles is None)
    for name, value in (("index_share_for_mtp_iteration", legacy), ("mtp_share_kv_cache", share_kv)):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")
    if roles is None:
        if legacy:
            # The original schedule repeats its second role without requiring a depth.
            return _groups(("full", "shared"), offset, False, share_kv), True
        if share_kv:
            raise ValueError("mtp_share_kv_cache requires a Shared step in mtp_dsa_indexer_types")
        return (), False
    roles = _validate_mtp_roles(roles, mtp.num_layers)
    if share_kv and (not mtp.share_parameters or "shared" not in roles):
        raise ValueError("mtp_share_kv_cache requires mtp_share_parameters and a Shared step")
    return _groups(roles, offset, served, share_kv), False


@dataclass(frozen=True)
class IndexSharePlan:
    """Physical parameter ownership and the logical roles available on each call."""

    initial: IndexShareRole
    steps: tuple[IndexShareRole, ...] = ()
    mtp_config: MTPConfig | None = None
    legacy: bool = False

    @property
    def owns_indexer(self) -> bool:
        """Legacy decoders retain their own warm-up Indexer and checkpoint keys."""
        return self.initial.project_indexer or self.legacy

    def _role(self, step: int | None) -> IndexShareRole:
        """Select a logical role without advancing a cursor during checkpoint replay."""
        if step is None:
            return self.initial
        if isinstance(step, bool) or not isinstance(step, int) or step < 0 or not self.steps:
            raise ValueError("mtp_step must be a nonnegative logical MTP index")
        if self.legacy:
            return self.steps[min(step, 1)]
        if step >= len(self.steps):
            raise ValueError("mtp_step exceeds mtp_dsa_indexer_types")
        return self.steps[step]

    def resolve(
        self, step: int | None, previous: IndexShareState | None, hidden: torch.Tensor, *,
        dense: bool, topk: int, lengths: tuple[tuple[int, ...], tuple[int, ...]] | None,
    ) -> tuple[IndexShareRole, IndexShareState | None]:
        """Start a new group or validate its incoming state before any collective.

        Args:
            step: Logical prediction index or None for the physical layer's role.
            previous: State from the same forward, if any.
            hidden: Current local decoder activations.
            dense: Whether the current call is a dense warm-up teacher.
            topk: Expected selection budget.
            lengths: Current packed query and key boundaries.
        """
        role = self._role(step)
        if self.legacy and dense:
            # Old warm-up steps carry the group marker but train their own Indexer and KV.
            role = IndexShareRole(role.leader, shared=role.shared)
        if not role.shared:
            if self.legacy and previous is not None:
                raise ValueError("MTP step zero requires an empty index_state")
            return role, None
        if previous is None:
            source = "step zero" if self.legacy else f"Full layer {role.leader}"
            raise ValueError(f"Shared DSA requires state from {source}")
        previous.validate(role.leader, hidden, use_dense=dense, index_topk=topk)
        if previous.lengths != lengths:
            raise ValueError("Shared DSA requires matching document lengths")
        if role.share_kv and previous.kv_bank is None:
            raise ValueError("Shared DSA requires the KV bank from its Full layer")
        if role.teachers > 1 and not previous.projections:
            raise ValueError("Served IndexShare requires the Full layer's Indexer projections")
        return role, previous

    @classmethod
    def build(cls, config: Any, layer_idx: int | None) -> IndexSharePlan:
        """Resolve disjoint backbone and prediction schedules before parameter allocation.

        Args:
            config: Model configuration for backbone and prediction roles.
            layer_idx: Global layer index, with MTP layers following the backbone.
        """
        count = getattr(config, "num_hidden_layers", 0)
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError("num_hidden_layers must be a nonnegative integer")
        mode = getattr(config, "dsa_index_share_loss", "served")
        if mode not in ("leader", "served"):
            raise ValueError("dsa_index_share_loss must be 'leader' or 'served'")
        served = mode == "served"
        mtp = MTPConfig.from_model(config)
        steps, legacy = _mtp_roles(config, count, served, mtp)
        valid = isinstance(layer_idx, int) and not isinstance(layer_idx, bool) and layer_idx >= 0
        if steps and (not count or not valid):
            raise ValueError("MTP IndexShare requires num_hidden_layers and a nonnegative global layer_idx")
        if valid and layer_idx >= count and (steps or mtp.num_layers):
            return cls._prediction(config, layer_idx - count, steps, mtp, legacy)
        return cls._backbone(config, layer_idx if valid else None, count, served)

    @classmethod
    def _backbone(cls, config: Any, layer_idx: int | None, count: int, served: bool) -> IndexSharePlan:
        """Resolve the physical layer's static role for the backbone."""
        roles = _indexer_roles(config, count)
        if roles is None or "shared" not in roles:
            return cls(IndexShareRole())
        if layer_idx is None or layer_idx >= count:
            raise ValueError("Indexer sharing requires a zero-based global layer_idx within num_hidden_layers")
        _check_offload(config)
        return cls(_groups(roles, 0, served, False)[layer_idx])

    @classmethod
    def _prediction(
        cls, config: Any, step: int, roles: tuple[IndexShareRole, ...], mtp: MTPConfig, legacy: bool,
    ) -> IndexSharePlan:
        """Unconfigured predictions remain independent of any backbone sharing."""
        if not roles:
            if step >= mtp.num_layers:
                raise ValueError("MTP global layer_idx exceeds mtp_num_layers")
            return cls(IndexShareRole(), mtp_config=mtp)
        if legacy:
            step = min(step, 1)
        elif step >= len(roles):
            raise ValueError("MTP global layer_idx exceeds mtp_dsa_indexer_types")
        elif mtp.num_layers is None:
            mtp = MTPConfig(len(roles), mtp.share_parameters)
        if roles[step].leader is not None:
            _check_offload(config)
            starts = tuple(i for i, role in enumerate(roles) if not role.shared)
            mtp = replace(mtp, state_starts=starts)
        return cls(roles[step], roles, mtp, legacy)


def _check_offload(config: Any) -> None:
    if getattr(config, "dsa_index_share_topk_offload", False):
        raise ValueError("Indexer sharing does not yet support Top-K offload")
