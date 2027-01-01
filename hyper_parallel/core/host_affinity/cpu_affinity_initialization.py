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
"""Start an in-process affinity session before the NPU runtime creates threads."""

from __future__ import annotations

import json
import logging
import os

from .host_affinity_configuration import CPU_MODES
from .manual_cpu_affinity import ManualConfig, load_manual
from .npu_cpu_topology import worker_devices
from .rank_cpu_affinity_planner import AffinityPlan, plan_worker, rank_partition
from .cpu_numa_topology import discover_nodes, parse_cpus
from .thread_affinity_repair import NativeCpuAffinityRepair

_LOG = logging.getLogger(__name__)


def autonomous(mode: str | None) -> bool:
    """Respect existing TorchNPU policies and leave legacy repair-only switches unchanged.

    Args:
        mode: Normalized CPU policy.
    """
    return (mode in CPU_MODES and "HP_AFFINITY_CONF" in os.environ
            and os.getenv("CPU_AFFINITY_CONF", "") in ("", "0"))


def manual_plan(manual: ManualConfig) -> AffinityPlan:
    """Validate the local manual rank without inferring device locality from CPU placement."""
    pool = manual.budgets[manual.rank]
    node = next((n for n, group in discover_nodes().items() if pool <= group), None)
    if node is None:
        raise ValueError("Manual CPU budget no longer belongs to a single online NUMA node")
    _, groups = rank_partition([pool], 0)
    return AffinityPlan(manual.rank, -1, node, pool, groups, None)


def record_launch_plan(mode: str, plan: AffinityPlan) -> None:
    """Pass the verified automatic budget across exec without sharing it with other PIDs."""
    os.environ["_HP_LAUNCH_AFFINITY"] = json.dumps({
        "pid": os.getpid(), "mode": mode, "rank": plan.rank, "device": plan.device,
        "node": plan.node, "cpus": sorted(plan.cpus), "domain": sorted(plan.device_domain),
    })


def _launch_plan(mode: str) -> AffinityPlan | None:
    """Reuse a taskset mask instead of subdividing the same rank a second time."""
    raw = os.getenv("_HP_LAUNCH_AFFINITY")
    if not raw:
        return None
    data = json.loads(raw)
    if data["pid"] != os.getpid() or data["mode"] != mode:
        return None
    rank, devices = worker_devices(os.environ)
    if data["rank"] != rank or data["device"] != devices[rank]:
        raise ValueError("Worker device mapping changed after taskset")
    cpus = frozenset(data["cpus"])
    reserved = os.getenv("HP_CPU_AFFINITY_RESERVED")
    if not cpus or not cpus <= os.sched_getaffinity(0) or (reserved and cpus & parse_cpus(reserved)):
        raise ValueError("Worker CPU budget changed after taskset")
    return AffinityPlan(data["rank"], data["device"], data["node"], cpus, (cpus,),
                        frozenset(data["domain"]), cpus)


def initialize_affinity(mode: str) -> NativeCpuAffinityRepair | None:
    """Return a live controller, rolling back partial assignments on failure.

    Args:
        mode: Normalized CPU policy selected for this worker.
    """
    manual = load_manual(os.environ) if mode == "manual" else None
    if not autonomous(mode):
        if mode in ("node", "socket", "core-complex"):
            raise ValueError(f"cpu:{mode} requires CPU_AFFINITY_CONF unset or 0")
        return None
    try:
        if manual:
            plan = manual_plan(manual)
        else:
            plan = _launch_plan(mode) or plan_worker(os.environ, mode=mode)
        session = NativeCpuAffinityRepair(os.getpid(), numa=True)
        if manual:
            session.configure_manual(manual, plan.cpus)
        session.apply_plan(plan)
        return session
    except (OSError, ValueError, RuntimeError) as error:
        if manual:
            raise
        _LOG.warning("Skipping HP CPU initialization for %s: %s", mode, error)
        return None
