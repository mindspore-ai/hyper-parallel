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
"""Configure replica deduplication and plan ownership, update stages and weight transfers."""

import hashlib
import logging
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from itertools import chain
from typing import Callable, Iterator, Literal, Optional, Sequence, Union

import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel.core.dtensor.placement_types import StridedShard
from hyper_parallel.core.optimizer.dtensor_compat import is_dtensor, to_local_if_dtensor
from hyper_parallel.core.optimizer.parameter_views import _ParameterBinding

logger = logging.getLogger(__name__)

_DEFAULT_FLAT_BUCKET_SIZE_MIB = 128
_WHOLE_BROADCAST_BYTES = 256 * 1024 ** 2
_REPLICA_DOMAINS = {"edp_replicate": "expert", "vdp_replicate": "vocab"}


class _SizeDefault(IntEnum):
    """Distinguish omitted sizes from explicit -1 across config copies and overrides."""

    AUTO = -1


@dataclass
class ReplicaDedupSizes:
    """Count ranks sharing one copy of optimizer state within each replica domain."""

    dense: int = _SizeDefault.AUTO
    expert: int = _SizeDefault.AUTO
    vocab: int = _SizeDefault.AUTO

    def __post_init__(self) -> None:
        """Validate group sizes before the actual replica meshes are available."""
        for domain, size in asdict(self).items():
            if isinstance(size, bool) or not isinstance(size, int) or (size != -1 and size <= 0):
                raise ValueError(f"replica_dedup.dedup_size.{domain} must be -1 or a positive integer, got {size!r}")

    def resolve(self, domain: str, replicas: int, *, replica_limit: Optional[int] = None) -> int:
        """Resolve the requested size against the parameter's actual replica axis.

        Explicit sizes take precedence, including -1 for the full axis.
        Only omitted domains inherit the legacy Muon limit.
        """
        size = getattr(self, domain)
        if size is _SizeDefault.AUTO and replica_limit is not None:
            return min(replica_limit, replicas)
        return replicas if size == -1 else size


@dataclass
class ReplicaDedupConfig:
    """Share optimizer updates and state across replicas of existing model shards.

    The Flat bucket limit covers the gathered output per rank, including padding.
    overlap_dedup_gather lets Flat and Whole weight transfers overlap
    later independent updates within the same optimizer step.
    """

    enabled: bool = True
    dedup_size: ReplicaDedupSizes = field(default_factory=ReplicaDedupSizes)
    overlap_dedup_gather: bool = True
    bucket_size_mib: int = _DEFAULT_FLAT_BUCKET_SIZE_MIB

    def __post_init__(self) -> None:
        """Normalize per-domain sizes and validate the Flat bucket limit."""
        if not isinstance(self.enabled, bool):
            raise ValueError("replica_dedup.enabled must be a boolean")
        if isinstance(self.dedup_size, dict):
            self.dedup_size = ReplicaDedupSizes(**dict(self.dedup_size))
        elif not isinstance(self.dedup_size, ReplicaDedupSizes):
            raise ValueError("replica_dedup.dedup_size must be a mapping or ReplicaDedupSizes")
        if not isinstance(self.overlap_dedup_gather, bool):
            raise ValueError("replica_dedup.overlap_dedup_gather must be a boolean")
        size = self.bucket_size_mib
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"replica_dedup.bucket_size_mib must be a positive integer, got {size!r}")

    @classmethod
    def from_value(cls, value: Union["ReplicaDedupConfig", dict]) -> "ReplicaDedupConfig":
        """Normalize Python options for both Trainer and independent training loops."""
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(**value)
        raise TypeError("replica_dedup must be a ReplicaDedupConfig or a mapping")

    def bucket_size_bytes(self, mode: str) -> int:
        """Return the per-rank Flat gather output limit or the Whole broadcast payload limit."""
        if mode == "whole":
            return _WHOLE_BROADCAST_BYTES
        return self.bucket_size_mib * 1024 ** 2

    def to_dict(self) -> dict:
        """Serialize only the non-default settings using the public hierarchy."""
        result = {}
        if not self.enabled:
            result["enabled"] = False
        sizes = {key: size for key, size in asdict(self.dedup_size).items() if size is not _SizeDefault.AUTO}
        if sizes:
            result["dedup_size"] = sizes
        if not self.overlap_dedup_gather:
            result["overlap_dedup_gather"] = False
        if self.bucket_size_mib != _DEFAULT_FLAT_BUCKET_SIZE_MIB:
            result["bucket_size_mib"] = self.bucket_size_mib
        return result


@dataclass(frozen=True)
class StateSpec:
    """Describe storage and optional DCP geometry for a persistent state tensor."""

    scalar: bool
    dtype: Optional[torch.dtype] = None
    device: Optional[str] = None
    allocate: Optional[Callable[["Shard"], torch.Tensor]] = None
    project: Optional[Callable[["Shard", torch.Tensor], torch.Tensor]] = None

    @classmethod
    def custom(cls, *, dtype: torch.dtype, allocate: Callable, project: Callable) -> "StateSpec":
        """Use custom local storage and a same-shape DCP view with explicit chunk metadata.

        Both callbacks receive the owner record (name, model, view, start, param).
        The projector also receives a detached local state tensor. It must preserve
        the local storage shape and provide the global coordinates of the slot.
        """
        if not callable(allocate) or not callable(project):
            raise TypeError("Custom state requires allocation and checkpoint projection callbacks")
        return cls(False, dtype, allocate=allocate, project=project)

    @classmethod
    def like_parameter(cls, dtype: Optional[torch.dtype] = None) -> "StateSpec":
        """Describe a moment with parameter geometry."""
        return cls(False, dtype)

    @classmethod
    def scalar_per_parameter(cls, dtype: torch.dtype, device: str = "cpu") -> "StateSpec":
        """Describe a replicated scalar counter."""
        return cls(True, dtype, device)


@dataclass(frozen=True)
class ShardingPolicy:
    """Describe ownership, checkpoint slots and optional independent stage workers.

    A callable schema receives the current logical parameter group. bind_stage
    runs once after worker validation. prepare_stage refreshes runtime options
    before each worker step. Both callbacks receive the logical leaf and worker.
    """

    mode: Literal["whole", "flat"]
    states: Union[dict[str, StateSpec], Callable[[dict], dict[str, StateSpec]]]
    supports_staged_step: bool = False
    group_step: bool = False
    bind_stage: Optional[Callable] = None
    prepare_stage: Optional[Callable] = None

    def __post_init__(self) -> None:
        """Validate the ownership mode and state descriptors."""
        if not isinstance(self.supports_staged_step, bool):
            raise TypeError("supports_staged_step must be a boolean")
        if self.mode not in ("whole", "flat"):
            raise ValueError(f"ShardingPolicy.mode must be 'whole' or 'flat', got {self.mode!r}")
        if not isinstance(self.group_step, bool):
            raise TypeError("group_step must be a boolean")
        for callback in (self.bind_stage, self.prepare_stage):
            if callback is not None and (not callable(callback) or not self.supports_staged_step):
                raise ValueError("Stage callbacks require supports_staged_step=True and a callable")
        if not callable(self.states):
            self._validate_schema(self.states)

    @staticmethod
    def _validate_schema(states: dict) -> None:
        """Check that every named optimizer slot has a state specification."""
        if not isinstance(states, dict) or not all(isinstance(spec, StateSpec) for spec in states.values()):
            raise TypeError("Each optimizer state must have a StateSpec")

    def state_schema(self, group: dict) -> dict[str, StateSpec]:
        """Resolve slots from group options, including options restored from a checkpoint."""
        if not callable(self.states):
            return self.states
        states = self.states(group)
        self._validate_schema(states)
        return states


@dataclass(frozen=True)
class OptimizerLeaf:
    """A factory accepting local parameter groups and an optional explicit policy."""

    factory: Callable[[list[dict]], torch.optim.Optimizer]
    groups: list[dict]
    policy: Optional[ShardingPolicy] = None


@dataclass(frozen=True)
class ReplicaDomain:
    """Process group and mapping from logical replica coordinates to global ranks."""

    group: Optional[dist.ProcessGroup]
    ranks: tuple[int, ...]
    rank: int
    gather_order: tuple[int, ...]


@dataclass(eq=False)
class Shard:
    """One logical model parameter and its optional local optimizer intersection."""

    name: str
    model: nn.Parameter
    binding: Optional[_ParameterBinding] = None
    start: int = 0
    param: Optional[nn.Parameter] = None
    keep_layout: bool = True
    flat: bool = field(default=False, init=False)
    replica_axis_size: int = 1
    dedup_size: int = 1

    @property
    def view(self) -> nn.Parameter:
        """Use the graph's valid optimizer view when one was bound."""
        return self.model if self.binding is None else self.binding.optimizer

    def shard_groups(self) -> Iterator[dist.ProcessGroup]:
        """Yield the shard groups that must agree on Whole updates."""
        if not is_dtensor(self.view):
            return
        for axis, placement in enumerate(self.view.placements):
            if placement.is_shard():
                group = self.view.device_mesh.get_group(axis)
                if group is not None:
                    yield group

    @property
    def local(self) -> torch.Tensor:
        """Return the physical model shard excluding graph padding."""
        return to_local_if_dtensor(self.view)

    def bind(self, start: int, length: int, *, flat: bool, fp32: bool) -> None:
        """Promote only the owned interval and retain layout for shard-aware updates."""
        self.start = start
        self.flat = flat
        if flat:
            source = self.local.view(-1).narrow(0, start, length)
        else:
            source = self.view if self.keep_layout else self.local
        data = source.detach()
        if fp32 and data.dtype in (torch.float16, torch.bfloat16):
            data = data.float()
        self.param = nn.Parameter(data, requires_grad=self.model.requires_grad)
        self.param.model_name = self.name


@dataclass(frozen=True)
class Segment:
    """Map an interval of the model to a rank's communication buffer."""

    shard: Shard
    start: int
    length: int
    offset: int = 0

    def model_view(self) -> torch.Tensor:
        """Return the model interval shared by packing, unpacking and direct sends."""
        return self.shard.local.view(-1).narrow(0, self.start, self.length)


@dataclass(frozen=True)
class Window:
    """A Flat gather or a Whole group split into single-source broadcasts after staging.

    Flat uses the same window for planning and execution. Whole keeps every owner
    together for stage assignment, then sets source on each outgoing broadcast.
    """

    domain: ReplicaDomain
    segments: dict[int, list[Segment]]
    width: int
    source: Optional[int] = None

    @property
    def local_parts(self) -> Sequence[Segment]:
        """Return local contributions, including empty owners of uneven windows."""
        return self.segments.get(self.domain.rank, ())

    def parts(self) -> Iterator[Segment]:
        """Iterate model intervals, excluding collective padding."""
        return chain.from_iterable(self.segments.values())

    def shards(self) -> Iterator[Shard]:
        """Iterate the logical shards touched by this window."""
        return (part.shard for part in self.parts())


def check_agreement(group: dist.ProcessGroup, signature: list, label: str) -> None:
    """Check a compact plan digest once before entering conditional collectives."""
    peers = [None] * dist.get_world_size(group)
    digest = hashlib.sha256(repr(signature).encode()).digest()
    dist.all_gather_object(peers, digest, group=group)
    if any(value != digest for value in peers):
        raise ValueError(f"Inconsistent optimizer {label} plan across ranks {dist.get_process_group_ranks(group)}")


class ReplicaPlanner:
    """Build deterministic communication windows and cache child groups per optimizer."""

    _MAX_STAGES = 4

    def __init__(self, config: ReplicaDedupConfig, fp32: bool, overrides: dict) -> None:
        """Keep subgroup caches local to the optimizer that owns the process groups."""
        self.config = config
        self.fp32 = fp32
        self.overrides = overrides
        self.domains = {}
        self.axes = {}

    def _replica_axis(self, shard: Shard) -> tuple:
        """Resolve HSDP provenance without absorbing unrelated TP/EP replication."""
        mesh = getattr(shard.view, "device_mesh", None)
        names = getattr(mesh, "mesh_dim_names", None) or ()
        if shard.model in self.overrides or shard.name in self.overrides:
            group = self.overrides.get(shard.model, self.overrides.get(shard.name))
            ranks = tuple(dist.get_process_group_ranks(group)) if group is not None else ()
            axis = getattr(shard.model, "_hsdp_replica_mesh_dim", None)
            if names and axis is not None:
                return group, ranks, _REPLICA_DOMAINS.get(names[axis], "dense")
            domain = next((_REPLICA_DOMAINS[name] for name in names if name in _REPLICA_DOMAINS), "dense")
            return group, ranks, domain
        if not is_dtensor(shard.view):
            return None, (), "dense"
        if hasattr(shard.model, "_hsdp_replica_mesh_dim"):
            axis = shard.model._hsdp_replica_mesh_dim  # pylint: disable=protected-access
            if axis is None:
                return None, (), "dense"
        else:
            axes = [i for i, p in enumerate(shard.view.placements) if p.is_replicate()]
            if len(axes) > 1:
                raise ValueError(f"{shard.name}: ambiguous replica axes, provide replica_groups")
            if not axes:
                return None, (), "dense"
            axis = axes[0]
        group = mesh.get_group(axis)
        index = list(mesh.get_coordinate())
        index[axis] = slice(None)
        ranks = tuple(mesh.mesh[tuple(index)].tolist())
        return group, ranks, _REPLICA_DOMAINS.get(names[axis] if names else None, "dense")

    def prepare(self, groups: dict, policies: dict[str, ShardingPolicy], *, overlap: bool = False,
                replica_limit: Optional[int] = None) -> None:
        """Validate replica order, split sizes and NS membership before creating subgroups."""
        replica_signatures, shard_signatures = defaultdict(list), defaultdict(list)
        for name, logical in groups.items():
            mode = policies[name].mode
            bucket_bytes = self.config.bucket_size_bytes(mode)
            for index, entries in enumerate(logical):
                for shard in entries:
                    parent, ranks, layout = self._replica_axis(shard)
                    size = self.config.dedup_size.resolve(
                        layout, len(ranks), replica_limit=replica_limit
                    ) if ranks else 1
                    shard.replica_axis_size = len(ranks) or 1
                    shard.dedup_size = size
                    self.axes[shard] = (parent, ranks, size)
                    if ranks and len(ranks) % size:
                        valid = [n for n in range(1, len(ranks) + 1) if len(ranks) % n == 0]
                        raise ValueError(
                            f"{shard.name}: replica_dedup.dedup_size.{layout} incompatible with P={len(ranks)}, "
                            f"R={size}, allowed values -1 or {valid}"
                        )
                    identity = (name, index, mode, shard.name, tuple(shard.view.shape), shard.view.dtype,
                                shard.model.requires_grad, self.fp32, bucket_bytes, size, overlap)
                    if parent is not None:
                        replica_signatures[parent].append((identity, ranks, tuple(shard.local.shape)))
                    if mode == "whole":
                        for group in shard.shard_groups():
                            coord = ranks.index(dist.get_rank()) if ranks else 0
                            shard_signatures[group].append((identity, coord))
        for pg, signature in replica_signatures.items():
            check_agreement(pg, signature, "replica")
        for pg, signature in shard_signatures.items():
            check_agreement(pg, signature, "shard")

    def _domain(self, parent: Optional[dist.ProcessGroup], ranks: tuple, size: int) -> ReplicaDomain:
        """Resolve the local replica subgroup and its physical gather order."""
        key = (parent, ranks, size)
        if key in self.domains:
            return self.domains[key]
        if parent is None:
            return ReplicaDomain(None, (0,), 0, (0,))
        coord = ranks.index(dist.get_rank())
        base = coord // size * size
        members = ranks[base:base + size]
        pg = parent
        if size == 1:
            pg = None
        elif size != len(ranks):
            pg = dist.new_group(ranks=list(members), backend=dist.get_backend(parent),
                                use_local_synchronization=True)
        actual = dist.get_process_group_ranks(pg) if pg is not None else members
        result = ReplicaDomain(pg, members, coord % size, tuple(actual.index(rank) for rank in members))
        self.domains[key] = result
        return result

    def plan(self, shards: list[Shard], mode: str) -> list[Window]:
        """Bind one logical group, preserving dtype, device and replica boundaries."""
        partitions = {}
        for shard in shards:
            if is_dtensor(shard.view) and any(p.is_partial() for p in shard.view.placements):
                raise ValueError(f"{shard.name}: partial parameters cannot be optimized")
            if any(isinstance(p, StridedShard) or getattr(p, "is_ragged_shard", lambda: False)()
                   for p in getattr(shard.view, "placements", ())):
                raise ValueError(f"{shard.name}: strided or ragged shards need an interval adapter")
            if not shard.local.is_contiguous() or not shard.local.is_floating_point():
                raise ValueError(f"{shard.name}: expected a contiguous floating-point parameter")
            partitions.setdefault((self.axes[shard], shard.local.dtype, shard.local.device), []).append(shard)
        windows = []
        for ((parent, ranks, size), _, _), entries in partitions.items():
            domain = self._domain(parent, ranks, size)
            budget = self.config.bucket_size_bytes(mode) // entries[0].local.element_size()
            if not budget or (mode == "flat" and budget < len(domain.ranks)):
                raise ValueError("Replica bucket must hold at least one model element per replica")
            build = self._whole if mode == "whole" else self._flat
            batches = build(entries, domain, budget)
            windows.extend(batches)
            logger.info("Optimizer %s P=%d R=%d mode=%s windows=%d owned_numel=%d",
                        entries[0].name, dist.get_world_size(parent) if parent is not None else 1,
                        len(domain.ranks), mode, len(batches),
                        sum(to_local_if_dtensor(s.param).numel() for s in entries if s.param is not None))
        return windows

    def _whole(self, entries: list[Shard], domain: ReplicaDomain, budget: int) -> list[Window]:
        """Balance whole matrices across owners and group their broadcasts into windows."""
        # Global costs keep the same NS participant list even on empty tail shards.
        loads = [0] * len(domain.ranks)
        windows = []
        segments = {}
        total = 0
        for shard in sorted(entries, key=lambda s: (-s.view.numel(), s.name)):
            cost = shard.view.numel()
            if total and total + cost > budget:
                windows.append(Window(domain, segments, budget))
                segments, total = {}, 0
            owner = loads.index(min(loads))
            loads[owner] += cost
            total += cost
            length = shard.local.numel()
            segments.setdefault(owner, []).append(Segment(shard, 0, length))
            if domain.rank == owner:
                shard.bind(0, length, flat=False, fp32=self.fp32)
        windows.append(Window(domain, segments, budget))
        return windows

    @staticmethod
    def _buckets(domain: ReplicaDomain, intervals: dict[int, list[Segment]], width: int,
                 source: Optional[int] = None) -> list[Window]:
        """Pack each owner's intervals in order, splitting transfers but never optimizer parameters."""
        longest = max((sum(p.length for p in parts) for parts in intervals.values()), default=0)
        windows = [Window(domain, {}, min(width, longest - i), source) for i in range(0, longest, width)]
        for owner, parts in intervals.items():
            cursor = 0
            for part in parts:
                start, end = part.start, part.start + part.length
                while start < end:
                    index, offset = divmod(cursor, width)
                    length = min(width - offset, end - start)
                    bucket = windows[index].segments.setdefault(owner, [])
                    bucket.append(Segment(part.shard, start, length, offset))
                    cursor += length
                    start += length
        return windows

    @classmethod
    def broadcasts(cls, windows: list[Window]) -> list[Window]:
        """Split Whole windows by source after staging, preserving replica order."""
        result = []
        for window in windows:
            for owner, parts in sorted(window.segments.items()):
                result.extend(cls._buckets(window.domain, {owner: parts}, window.width, owner))
        return result

    def _flat(self, entries: list[Shard], domain: ReplicaDomain, budget: int) -> list[Window]:
        """Walk the model and replica boundaries once, skipping empty owners."""
        size = len(domain.ranks)
        numel = sum(s.local.numel() for s in entries)
        intervals = defaultdict(list)
        cursor = owner = 0
        for shard in entries:
            start, end = cursor, cursor + shard.local.numel()
            while cursor < end:
                boundary = (owner + 1) * numel // size
                if cursor == boundary:
                    owner += 1
                    continue
                length = min(boundary, end) - cursor
                intervals[owner].append(Segment(shard, cursor - start, length))
                if owner == domain.rank:
                    shard.bind(cursor - start, length, flat=True, fp32=self.fp32)
                cursor += length
        return self._buckets(domain, intervals, budget // size)

    @classmethod
    def _partition_whole(cls, windows: list[Window], groups: list[list[Shard]]) -> list[list[Window]]:
        """Keep owner assignments and broadcast boundaries intact on uneven shard axes."""
        order = {shard: i for i, shard in enumerate(chain.from_iterable(groups))}
        ordered = sorted(windows, key=lambda w: min(order[s] for s in w.shards()))
        costs = [sum(s.view.numel() for s in w.shards()) for w in ordered]
        total = sum(costs)
        # Start a stage when the next window's midpoint passes the target cut.
        limit = min(cls._MAX_STAGES, len(ordered))
        stages = [[]]
        prefix = 0
        for window, cost in zip(ordered, costs):
            if stages[-1] and len(stages) < limit and (2 * prefix + cost) * limit > 2 * total * len(stages):
                stages.append([])
            stages[-1].append(window)
            prefix += cost
        return stages

    @staticmethod
    def _verify_stages(groups: list[list[Shard]], stages: list[list[Window]]) -> None:
        """Validate NS collective boundaries before constructing stage-local Muon caches."""
        indices = {s: i for i, stage in enumerate(stages) for w in stage for s in w.shards()}
        signatures = defaultdict(list)
        for shard in chain.from_iterable(groups):
            for pg in shard.shard_groups():
                signatures[pg].append((shard.name, len(stages), indices[shard]))
        for pg, signature in signatures.items():
            check_agreement(pg, signature, "optimizer stage")

    @classmethod
    def _partition_flat(cls, windows: list[Window]) -> list[list[Window]]:
        """A local interval is updated at its first transfer, even when it spans buckets."""
        stages = []
        seen = set()
        for window in windows:
            keys = {(owner, part.shard) for owner, parts in window.segments.items() for part in parts}
            if keys - seen or not stages:
                stages.append([])
            stages[-1].append(window)
            seen.update(keys)
        if len(stages) <= cls._MAX_STAGES:
            return stages
        buckets = [[] for _ in range(cls._MAX_STAGES)]
        for i, stage in enumerate(stages):
            buckets[i * cls._MAX_STAGES // len(stages)].extend(stage)
        return buckets

    @classmethod
    def plan_stages(cls, windows: list[Window], groups: list[list[Shard]], mode: str,
                    enabled: bool) -> list[list[Window]]:
        """Keep transfer order identical across ranks, independent of their assigned work.

        Args:
            windows: Ordered model synchronization windows.
            groups: Logical shard groups before local ownership filtering.
            mode: Whole matrix or flat interval planning mode.
            enabled: Whether the optimizer can use independent staged updates.

        Returns:
            Lists of windows in collective submission order.
        """
        active = enabled and len(windows) > 1 and any(w.domain.group is not None for w in windows)
        if mode == "whole":
            stages = cls._partition_whole(windows, groups) if active else [windows]
            cls._verify_stages(groups, stages)
            return stages
        return cls._partition_flat(windows) if active else [windows]

    @staticmethod
    def stage_parameters(stages: list[list[Window]]) -> list[set[torch.nn.Parameter]]:
        """Select each owned parameter at its first local send, without splitting optimizer state.

        Args:
            stages: Globally ordered stages containing synchronization windows.

        Returns:
            Disjoint local parameter sets, including empty stages.
        """
        seen = set()
        result = []
        for windows in stages:
            owned = {part.shard.param for window in windows for part in window.local_parts}
            result.append(owned - seen)
            seen.update(owned)
        return result
