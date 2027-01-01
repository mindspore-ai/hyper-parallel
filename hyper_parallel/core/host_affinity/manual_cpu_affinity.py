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
"""Validated, rank-relative thread rules for manual CPU affinity."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from .linux_worker_threads import Task
from .cpu_numa_topology import discover_nodes, parse_cpus

_BUILTINS = {"main", "acl", "autograd_local", "recycle", "release"}


class _UniqueLoader(yaml.SafeLoader):
    """Reject duplicate keys rather than silently changing a CPU assignment."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        """Construct a YAML mapping with unique keys.

        Args:
            node: Parsed YAML mapping.
            deep: Whether to construct nested entries immediately.
        """
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError("Duplicate affinity YAML key")
        return result


@dataclass(frozen=True)
class Rule:
    """Absolute CPUs after validating and resolving relative indices."""

    cpus: frozenset[int]
    spread: bool


def _indices(value: str) -> list[int]:
    if not isinstance(value, str) or not value:
        raise ValueError("Expected a quoted CPU list")
    cpus = set()
    for part in value.split(","):
        block = parse_cpus(part)
        if block & cpus:
            raise ValueError(f"Duplicate CPU in {value}")
        cpus.update(block)
    return sorted(cpus)


def _rule(name: str, value, budget: list[int]) -> Rule:
    if not isinstance(name, str) or not (
        name in _BUILTINS or name == "default" or re.fullmatch(r"(role|name):[^:\s]+", name)
    ):
        raise ValueError(f"Invalid thread selector {name!r}")
    if name.startswith("role:") and name[5:] in _BUILTINS:
        raise ValueError(f"Reserved role {name}")
    if name.startswith("name:") and len(name[5:].encode()) > 15:
        raise ValueError("Linux comm names cannot exceed 15 bytes")
    spread = isinstance(value, dict)
    if spread:
        if set(value) != {"cpus", "policy"} or value["policy"] != "spread_l3":
            raise ValueError(f"Expected cpus and policy: spread_l3 for {name}")
        value = value["cpus"]
    indices = _indices(value)
    if indices[-1] >= len(budget):
        raise ValueError(f"Relative CPU index exceeds rank budget for {name}")
    return Rule(frozenset(budget[i] for i in indices), spread)


@dataclass(frozen=True)
class ManualConfig:
    """Configuration shared by startup validation and native mask discovery."""

    rank: int
    size: int
    budgets: dict[int, frozenset[int]]
    threads: dict
    reserved: frozenset[int]

    def resolve(self, rank: int, budget: frozenset[int]) -> dict[str, Rule]:
        """Validate every relative index before assigning any thread."""
        if not budget or budget & self.reserved:
            raise ValueError(f"Empty or reserved CPU budget for local rank {rank}")
        ordered = sorted(budget)
        return {name: _rule(name, value, ordered) for name, value in self.threads.items()}


def _integer(value: object) -> bool:
    """Exclude YAML booleans that compare equal to integer rank IDs."""
    return isinstance(value, int) and not isinstance(value, bool)


def _read_cpu_config(path: str | None) -> dict:
    """Validate the schema before interpreting rank or role settings."""
    if not path:
        raise ValueError("Manual affinity requires HP_AFFINITY_CONFIG_PATH")
    try:
        data = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_UniqueLoader)
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"Invalid affinity file {path}: {error}") from error
    if not isinstance(data, dict) or set(data) != {"version", "cpu"}:
        raise ValueError("Expected version: 1 and cpu in affinity YAML")
    if not _integer(data["version"]) or data["version"] != 1:
        raise ValueError("Expected version: 1 and cpu in affinity YAML")
    cpu = data["cpu"]
    if not isinstance(cpu, dict) or set(cpu) - {"rank_cpus", "threads"}:
        raise ValueError("Expected rank_cpus and optional threads")
    return cpu


def _validate_budgets(config: ManualConfig, raw: dict, native: str) -> None:
    """Resolve all local rank tables before applying the current worker's mask."""
    size, rank, budgets = config.size, config.rank, config.budgets
    if not isinstance(raw, dict) or any(not _integer(k) for k in raw) or set(raw) != set(range(size)):
        raise ValueError("rank_cpus must cover all LOCAL_RANK indices")
    nodes = discover_nodes()
    used = set()
    for index, value in raw.items():
        mask = frozenset(_indices(value))
        if mask & used or not any(mask <= node for node in nodes.values()):
            raise ValueError(f"Overlapping, offline or cross-NUMA rank budget {index}")
        config.resolve(index, mask)
        budgets[index] = mask
        used.update(mask)
    if native != "1" and not budgets[rank] <= os.sched_getaffinity(os.getpid()):
        raise ValueError("Explicit rank CPUs outside launch mask")


def load_manual(env: Mapping[str, str]) -> ManualConfig:
    """Parse one local configuration. Reject unknown fields and partial assignments.

    Args:
        env: Worker environment.
    """
    native = env.get("CPU_AFFINITY_CONF", "").partition(",")[0]
    if native != "1" and env.get("CPU_AFFINITY_CONF", "") not in ("", "0"):
        raise ValueError("Manual affinity requires CPU_AFFINITY_CONF unset, 0 or 1")
    cpu = _read_cpu_config(env.get("HP_AFFINITY_CONFIG_PATH"))
    rank, size = int(env.get("LOCAL_RANK", "0")), int(env.get("LOCAL_WORLD_SIZE", "1"))
    threads = cpu.get("threads", {})
    if not 0 <= rank < size <= 1024 or not isinstance(threads, dict):
        raise ValueError("Invalid local rank, size or thread mapping")
    reserved = env.get("HP_CPU_AFFINITY_RESERVED")
    raw = cpu.get("rank_cpus", "native")
    budgets = {}
    config = ManualConfig(rank, size, budgets, threads, parse_cpus(reserved) if reserved else frozenset())
    if raw == "native":
        if native != "1":
            raise ValueError("rank_cpus: native requires CPU_AFFINITY_CONF=1")
        return config
    _validate_budgets(config, raw, native)
    return config


def builtin(task: Task, rank: int) -> str | None:
    """Map known worker names without claiming other devices' autograd threads.

    Args:
        task: Linux worker thread identity.
        rank: Local rank of the current worker.
    """
    if task.tid == task.pid:
        return "main"
    if task.name.startswith("acl_thread"):
        return "acl"
    if task.name.startswith("RT_RECYCLE"):
        return "recycle"
    if task.name == "release_thread":
        return "release"
    if task.name == f"pt_autograd_{rank}":
        return "autograd_local"
    return None
