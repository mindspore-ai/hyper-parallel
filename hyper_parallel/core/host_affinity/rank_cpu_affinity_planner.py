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
"""Plan a worker's initial CPU budget before distributed initialization."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .npu_cpu_topology import resolve_domains, worker_devices
from .local_rank_cpu_masks import peer_masks
from .cpu_numa_topology import discover_nodes, parse_cpus, ranked_l3_domains

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class AffinityPlan:
    """A CPU-only fallback never provides evidence for host memory placement."""

    rank: int
    device: int
    node: int
    cpus: frozenset[int]
    groups: tuple[frozenset[int], ...]
    device_domain: frozenset[int] | None
    launch_cpus: frozenset[int] = frozenset()


def _physical_cores(groups: tuple[frozenset[int], ...], root: Path) -> list[frozenset[int]]:
    """Count only eligible physical cores, preserving the caller's cache order."""
    cores = []
    used = set()
    for group in groups:
        for cpu in sorted(group):
            if cpu in used:
                continue
            path = root / f"cpu/cpu{cpu}/topology/thread_siblings_list"
            siblings = parse_cpus(path.read_text(encoding="utf-8").strip()) if path.exists() else frozenset({cpu})
            if cpu not in siblings or siblings & used:
                raise ValueError("Inconsistent SMT topology")
            used.update(siblings)
            cores.append(siblings & group)
    return cores


def _partition(groups: tuple[frozenset[int], ...], index: int, count: int, root: Path) -> frozenset[int]:
    """Pack whole physical cores in L3 order, giving earlier ranks the remainder."""
    cores = _physical_cores(groups, root)
    width, extra = divmod(len(cores), count)
    if not width:
        raise ValueError("Fewer available CPU cores than local workers in domain")
    start = index * width + min(index, extra)
    return frozenset().union(*cores[start:start + width + int(index < extra)])


def rank_partition(
    pools: list[frozenset[int]], rank: int, root: Path = Path("/sys/devices/system")
) -> tuple[frozenset[int], tuple[frozenset[int], ...]]:
    """Partition identical pools while preserving disjoint, already allocated pools."""
    occupied = set()
    for available in set(pools):
        if not available or occupied & available:
            raise ValueError("Empty or partially overlapping worker CPU pools")
        occupied.update(available)
    pool = pools[rank]
    peers = [i for i, other in enumerate(pools) if other == pool]
    try:
        groups = ranked_l3_domains(pool, pool, root)
    except (OSError, ValueError) as error:
        _LOG.warning("L3 topology unavailable, using rank scope: %s", error)
        groups = (pool,)
    cpus = _partition(groups, peers.index(rank), len(peers), root)
    slices = tuple(sorted((g & cpus for g in groups if g & cpus), key=lambda g: (-len(g), min(g))))
    return cpus, slices


def _socket_pool(nodes: dict[int, frozenset[int]], node: int, root: Path) -> frozenset[int]:
    """Require an unambiguous physical package for every online NUMA node."""
    packages = {}
    for index, cpus in nodes.items():
        ids = {int((root / f"cpu/cpu{cpu}/topology/physical_package_id").read_text(encoding="utf-8")) for cpu in cpus}
        if len(ids) != 1 or min(ids) < 0:
            raise ValueError(f"Unknown or ambiguous physical package for NUMA node {index}")
        packages[index] = ids.pop()
    return frozenset().union(*(pool for i, pool in nodes.items() if packages[i] == packages[node]))


def _shared_pool(mode: str, nodes: dict[int, frozenset[int]], node: int, allowed: frozenset[int],
                 domains: list[frozenset[int]], rank: int, root: Path) -> frozenset[int]:
    """Select a topology unit without subdividing it among local ranks."""
    if mode not in ("node", "socket", "core-complex"):
        raise ValueError(f"Unknown automatic CPU mode: {mode}")
    scope = _socket_pool(nodes, node, root) if mode == "socket" else nodes[node]
    cpus = scope & allowed
    if not cpus:
        raise ValueError(f"No available CPUs for {mode} on node {node}")
    if mode == "core-complex":
        caches = sorted(ranked_l3_domains(cpus, cpus, root), key=min)
        peers = [i for i, area in enumerate(domains) if area <= nodes[node]]
        cpus = caches[peers.index(rank) % len(caches)]
    return cpus


def plan_worker(
    env: Mapping[str, str], root: Path = Path("/sys/devices/system"), *,
    mode: str = "exclusive", phase: str = "initial"
) -> AffinityPlan:
    """Plan a rank mask while keeping the device memory domain independent of the CPU pool.

    Args:
        env: Local rank, visible devices and topology overrides.
        root: Linux system topology directory.
        mode: Automatic rank placement policy.
        phase: Separate launcher snapshots from in-process planning.
    """
    rank, devices = worker_devices(env)
    nodes = discover_nodes(root)
    reserved = env.get("HP_CPU_AFFINITY_RESERVED", "")
    allowed = frozenset(os.sched_getaffinity(os.getpid())) - (parse_cpus(reserved) if reserved else set())
    masks = peer_masks(env, allowed, phase) if mode == "exclusive" else None
    domains = resolve_domains(
        devices, nodes, env.get("HP_CPU_AFFINITY_MAP", ""), env.get("HP_CPU_AFFINITY_PROFILE", "")
    )
    domain = domains[rank]
    node = next((key for key, pool in nodes.items() if domain and domain <= pool), None)
    if node is None or any(other != domain and other & domain for other in domains):
        raise ValueError("Ambiguous or overlapping device domains")
    if mode == "exclusive":
        if masks:
            pools = [frozenset(mask & area) for mask, area in zip(masks, domains)]
        else:
            pools = [area & allowed if area == domain else area for area in domains]
        cpus, groups = rank_partition(pools, rank, root)
    else:
        cpus = _shared_pool(mode, nodes, node, allowed, domains, rank, root)
        groups = (cpus,)
    return AffinityPlan(rank, devices[rank], node, cpus, groups, domain, allowed)
