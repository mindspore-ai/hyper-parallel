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
"""Immutable DSA sharing schedules and per-invocation state for token and pooled routing."""
from __future__ import annotations

from dataclasses import dataclass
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
    pool_size: int | None = None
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
    """One logical invocation, independent of the physical module owning the weights."""

    leader: int | None = None
    shared: bool = False
    size: int = 1
    served: bool = False
    share_kv: bool = False
    legacy: bool = False

    @property
    def owns_indexer(self) -> bool:
        """The original MTP option retains independent dense warm-up and checkpoint keys."""
        return not self.shared or self.legacy

    def coefficient(self, loss: float, *, dense: bool = False) -> float:
        """Scale each teacher by the actual number of predictions using the Indexer.

        Args:
            loss: Unscaled KL coefficient for a single Indexer.
            dense: Whether the invocation uses dense warm-up.
        """
        if self.legacy and dense:
            return loss
        if self.served:
            return loss / self.size
        return 0.0 if self.shared else loss

    def consume(
        self, previous: IndexShareState | None, hidden: torch.Tensor, *, dense: bool, topk: int,
        pool_size: int | None = None, lengths: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    ) -> IndexShareState | None:
        """Check the owner and coordinate system before projecting or exchanging keys.

        Args:
            previous: State returned by the preceding step in this forward.
            hidden: Current decoder input before projection.
            dense: Whether the invocation uses dense warm-up.
            topk: Expected token budget.
            pool_size: Expected block width, or None for token routes.
            lengths: Host query and key boundaries in the current routing layout.
        """
        if not self.shared:
            if self.legacy and previous is not None:
                raise ValueError("MTP step zero requires an empty index_state")
            return None
        if previous is None:
            source = "step zero" if self.legacy else f"Full layer {self.leader}"
            raise ValueError(f"Shared DSA requires state from {source}")
        previous.validate(self.leader, hidden, use_dense=dense, index_topk=topk)
        if previous.pool_size != pool_size or previous.lengths != lengths:
            raise ValueError("Shared DSA requires matching pool size and document lengths")
        if self.share_kv and not (dense and self.legacy) and previous.kv_bank is None:
            raise ValueError("MTP requires the KV bank from its Full layer")
        if self.served and not previous.projections:
            raise ValueError("Served IndexShare requires the Full layer's Indexer projections")
        return previous

    def publish(
        self, hidden: torch.Tensor, topk: torch.Tensor | None, budget: int,
        projections: tuple[torch.Tensor, ...], bank: tuple[torch.Tensor, ...],
        *, pool_size: int | None = None, lengths: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    ) -> IndexShareState | None:
        """Detach only the discrete selection, keeping the student and optional KV differentiable.

        Args:
            hidden: Decoder input before projection.
            topk: Token indices or block IDs, absent during warm-up.
            budget: Token budget associated with the selection.
            projections: Differentiable student operands shared by served teachers.
            bank: Post-exchange KV tensors, retained only for a KV-sharing group.
            pool_size: Block width for pooled routes, or None for token routes.
            lengths: Host query and key boundaries in the current routing layout.
        """
        if self.leader is None:
            return None
        capture = self.share_kv and not (self.legacy and topk is None)
        return IndexShareState(
            self.leader, None if topk is None else topk.detach(), projections if self.served else (),
            tuple(hidden.shape[:2]), budget, hidden.device, bank if capture else None, pool_size, lengths,
        )


def _groups(roles: tuple[str, ...], offset: int, served: bool, share_kv: bool) -> tuple[IndexShareRole, ...]:
    """Start a new group at every Full, including singletons and a short final group."""
    if "shared" not in roles:
        return (IndexShareRole(),) * len(roles)
    starts = [i for i, role in enumerate(roles) if role == "full"]
    result = []
    for start, end in zip(starts, starts[1:] + [len(roles)]):
        size = end - start
        result.extend(
            IndexShareRole(leader=offset + start, shared=step != start, size=size,
                           served=served and size > 1, share_kv=share_kv and size > 1)
            for step in range(start, end)
        )
    return tuple(result)


def _mtp_depth(config: Any) -> int | None:
    depth = getattr(config, "mtp_num_layers", None)
    if depth is None:
        depth = getattr(config, "num_nextn_predict_layers", None)
    if depth is not None and (isinstance(depth, bool) or not isinstance(depth, int) or depth < 0):
        raise ValueError("mtp_num_layers must be a nonnegative integer")
    return depth


def _mtp_roles(config: Any, offset: int, served: bool) -> tuple[IndexShareRole, ...]:
    """Parse MF logical-depth roles, with the original single-group switch as fallback."""
    roles = getattr(config, "mtp_dsa_indexer_types", None)
    legacy = getattr(config, "index_share_for_mtp_iteration", False)
    tied = getattr(config, "mtp_share_parameters", False)
    share_kv = getattr(config, "mtp_share_kv_cache", legacy and roles is None)
    for name, value in (("index_share_for_mtp_iteration", legacy), ("mtp_share_parameters", tied),
                        ("mtp_share_kv_cache", share_kv)):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")
    if roles is None:
        if legacy:
            # The old switch did not require a configured depth or tied weights.
            return tuple(IndexShareRole(offset, shared, share_kv=share_kv, legacy=True) for shared in (False, True))
        if share_kv:
            raise ValueError("mtp_share_kv_cache requires a Shared step in mtp_dsa_indexer_types")
        return ()
    depth = _mtp_depth(config)
    if not isinstance(roles, (tuple, list)) or not roles or (depth is not None and len(roles) != depth):
        raise ValueError("mtp_dsa_indexer_types must have one entry per logical step (mtp_num_layers)")
    return _explicit_mtp_groups(roles, offset, served, share_kv, tied)


def _explicit_mtp_groups(
    roles: list[str] | tuple[str, ...], offset: int, served: bool, share_kv: bool, tied: bool,
) -> tuple[IndexShareRole, ...]:
    roles = tuple(str(role).strip().lower() for role in roles)
    if roles[0] != "full" or set(roles) - {"full", "shared"}:
        raise ValueError("mtp_dsa_indexer_types must start with 'full' and contain only 'full'/'shared'")
    if share_kv and (not tied or "shared" not in roles):
        raise ValueError("mtp_share_kv_cache requires mtp_share_parameters and a Shared step")
    return _groups(roles, offset, served, share_kv)


@dataclass(frozen=True)
class IndexSharePlan:
    """Construction-time physical role plus the roles available to a recurrent MTP layer."""

    initial: IndexShareRole
    steps: tuple[IndexShareRole, ...] = ()

    def at(self, step: int | None) -> IndexShareRole:
        """Resolve the logical step without mutating the layer during checkpoint replay.

        Args:
            step: Zero-based MTP depth, or None to use the original layer role.
        """
        if step is None:
            return self.initial
        if isinstance(step, bool) or not isinstance(step, int) or step < 0 or not self.steps:
            raise ValueError("mtp_step must be a nonnegative logical MTP index")
        if self.initial.legacy:
            return self.steps[min(step, 1)]
        if step >= len(self.steps):
            raise ValueError("mtp_step exceeds mtp_dsa_indexer_types")
        return self.steps[step]

    @classmethod
    def build(cls, config: Any, layer_idx: int | None) -> IndexSharePlan:
        """Keep backbone and prediction schedules in disjoint global layer ranges.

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
        steps = _mtp_roles(config, count, served)
        valid = _valid_layer_index(layer_idx)
        if steps and (not count or not valid):
            raise ValueError("MTP IndexShare requires num_hidden_layers and a nonnegative global layer_idx")
        if valid and layer_idx >= count:
            role = _prediction_role(config, steps, layer_idx - count)
            if role is not None:
                return cls(role, steps)
        roles = _indexer_roles(config, count)
        if roles is None or "shared" not in roles:
            return cls(IndexShareRole())
        if not valid or layer_idx >= count:
            raise ValueError("Indexer sharing requires a zero-based global layer_idx within num_hidden_layers")
        _check_offload(config)
        return cls(_groups(roles, 0, served, False)[layer_idx])


def _valid_layer_index(layer_idx: int | None) -> bool:
    return isinstance(layer_idx, int) and not isinstance(layer_idx, bool) and layer_idx >= 0


def _check_offload(config: Any) -> None:
    if getattr(config, "dsa_index_share_topk_offload", False):
        raise ValueError("Indexer sharing does not yet support Top-K offload")


def _prediction_role(
    config: Any, steps: tuple[IndexShareRole, ...], step: int,
) -> IndexShareRole | None:
    """Keep unconfigured MTP layers independent even when the backbone uses IndexShare."""
    if not steps:
        depth = _mtp_depth(config)
        if not depth:
            return None
        if step >= depth:
            raise ValueError("MTP global layer_idx exceeds mtp_num_layers")
        return IndexShareRole()
    if not steps[0].legacy and step >= len(steps):
        raise ValueError("MTP global layer_idx exceeds mtp_dsa_indexer_types")
    role = steps[min(step, len(steps) - 1)]
    if role.leader is not None:
        _check_offload(config)
    return role
