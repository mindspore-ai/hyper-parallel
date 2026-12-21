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
"""Best-effort first-touch locality for host offload allocations."""

import logging
import os
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Iterator

from .config import affinity_from_env
from .npu_topology import resolve_domains, worker_devices
from .topology import discover_nodes, parse_cpus

_LOG = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _allocation_cpus(pid: int) -> frozenset[int]:
    """Cache topology per worker, independent of subsequent CPU affinity repair."""
    try:
        rank, devices = worker_devices(os.environ)
        reserved = os.getenv("HP_CPU_AFFINITY_RESERVED", "")
        excluded = parse_cpus(reserved) if reserved else frozenset()
        topology = discover_nodes()
        domains = resolve_domains(
            devices, topology, os.getenv("HP_CPU_AFFINITY_MAP", ""), os.getenv("HP_CPU_AFFINITY_PROFILE", "")
        )
        domain = domains[rank]
        nodes = [node for node, cpus in topology.items() if domain and domain <= cpus]
        if len(nodes) != 1:
            raise ValueError("Expected a single NUMA domain for the worker")
        status = Path("/proc/thread-self/status").read_text().splitlines()
        allowed = next((line.split()[-1] for line in status if line.startswith("Mems_allowed_list:")), "")
        if nodes[0] not in parse_cpus(allowed):
            raise ValueError("Worker cannot allocate memory on the target node")
        target = domain - excluded
        if not target:
            raise ValueError("All allocation CPUs are reserved")
        _LOG.info("Host allocation target local_rank=%d node=%d cpus=%s", rank, nodes[0], sorted(target))
        return target
    except (OSError, ValueError, AttributeError) as error:
        _LOG.warning("Skipping host allocation affinity: %s", error)
        return frozenset()


@contextmanager
def _on_local_cpus(domain: frozenset[int]) -> Iterator[None]:
    changed = False
    try:
        previous = os.sched_getaffinity(0)
        target = previous & domain
        if target and target != previous:
            os.sched_setaffinity(0, target)
            changed = True
    except OSError as error:
        _LOG.warning("Unable to narrow allocation thread affinity: %s", error)
    try:
        yield
    finally:
        if changed:
            if os.sched_getaffinity(0) == target:
                os.sched_setaffinity(0, previous)
            else:
                _LOG.warning("Allocation thread affinity changed during allocation, preserving the newer mask")


def host_allocation() -> AbstractContextManager:
    """Temporarily narrow the calling thread for new host buffers when explicitly enabled.

    Existing allocator blocks keep their page placement. The kernel may fall back
    to other nodes under memory pressure. Never expand a caller's CPU budget.
    """
    if affinity_from_env(os.environ).memory_local:
        domain = _allocation_cpus(os.getpid())
        if domain:
            return _on_local_cpus(domain)
    return nullcontext()
