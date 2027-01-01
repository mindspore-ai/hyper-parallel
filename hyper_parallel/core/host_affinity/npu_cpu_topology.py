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
"""Resolve Ascend runtime device IDs to host CPU affinity domains."""

import json
import logging
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path

from .cpu_numa_topology import parse_cpus

_LOG = logging.getLogger(__name__)


class UnknownDeviceLocality(ValueError):
    """No NPU-to-CPU locality was reported for a visible device."""


def worker_devices(env: Mapping[str, str]) -> tuple[int, list[int]]:
    """Resolve a worker to its visible logical Ascend device list."""
    rank = int(env.get("LOCAL_RANK", "-1"))
    size = int(env.get("LOCAL_WORLD_SIZE", "0"))
    if not 0 <= rank < size <= 1024:
        raise ValueError("Missing or inconsistent LOCAL_RANK and LOCAL_WORLD_SIZE")
    visible = env.get("ASCEND_RT_VISIBLE_DEVICES")
    ids = list(range(size)) if visible is None else [int(item) for item in visible.split(",")]
    if len(ids) < size or min(ids) < 0 or len(set(ids)) != len(ids):
        raise ValueError("Invalid or per-worker device remapping")
    return rank, ids[:size]


def _smi(*args: str) -> str:
    try:
        return subprocess.check_output(["npu-smi", "info", *args], timeout=15, text=True)
    except (OSError, subprocess.SubprocessError) as error:
        _LOG.debug("npu-smi probe failed: %s", error)
        return ""


def _affinity_rows(table: str) -> dict[tuple[str, int], frozenset[int]]:
    rows = {}
    for line in table.splitlines():
        match = re.match(r"^\s*(NPU|Phy-ID)\s*(\d+)\s+.*?\s+([\d,-]+)\s*$", line)
        if match:
            name, index, mask = match.groups()
            # A bare number can be a NUMA ID or a link distance, not an affinity mask.
            if mask.isdigit() or not mask[0].isdigit():
                continue
            key = (name, int(index))
            if key in rows:
                raise ValueError("Ambiguous NPU affinity table")
            rows[key] = parse_cpus(mask)
    return rows


def _pci_domain(bdf: str, nodes: dict[int, frozenset[int]], root: Path) -> frozenset[int]:
    device = root / bdf.lower()
    try:
        node = int((device / "numa_node").read_text())
        if node in nodes:
            return nodes[node]
    except (OSError, ValueError):
        pass
    try:
        local = parse_cpus((device / "local_cpulist").read_text().strip())
        if local in nodes.values():
            return local
    except (OSError, ValueError):
        pass
    return frozenset()


def _configured(value: str, devices: list[int]) -> list[frozenset[int]]:
    mapping = json.loads(value)
    if not isinstance(mapping, dict) or not all(isinstance(mapping.get(str(i)), str) for i in devices):
        raise ValueError("Expected JSON mapping from every selected device ID to a CPU list")
    return [parse_cpus(mapping[str(i)]) for i in devices]


def resolve_domains(devices: list[int], nodes: dict[int, frozenset[int]], override: str = "",
                    profile: str = "", pci: Path = Path("/sys/bus/pci/devices")) -> list[frozenset[int]]:
    """Resolve the host CPU domain of each logical device before visibility remapping."""
    if override:
        return _configured(override, devices)
    rows = _affinity_rows(_smi("-t", "topo"))
    info = _smi()
    chips = {}
    for line in _smi("-m").splitlines():
        fields = line.split()
        if len(fields) >= 4 and all(field.isdigit() for field in fields[:4]):
            card, _, logical, physical = map(int, fields[:4])
            if logical in chips:
                raise ValueError("Duplicate NPU logical ID")
            chips[logical] = (card, physical)
    buses = {int(phy): bdf for phy, bdf in re.findall(
        r"\|\s*\d+\s+(\d+)\s*\|\s*([\da-fA-F]{4}:[\da-fA-F]{2}:[\da-fA-F]{2}\.\d)", info)}
    domains = []
    online = frozenset().union(*nodes.values())
    for device in devices:
        if chips and device not in chips:
            raise ValueError(f"Unknown logical device {device}")
        card, physical = chips.get(device, (device, device))
        domain = rows.get(("Phy-ID", physical)) if chips else None
        if not domain and (chips or not any(kind == "Phy-ID" for kind, _ in rows)):
            domain = rows.get(("NPU", card))
        if not domain or (len(nodes) > 1 and domain == online):
            domain = _pci_domain(buses[physical], nodes, pci) if chips and physical in buses else frozenset()
        if not domain:
            if profile:
                _LOG.info("Using operator-supplied machine profile for all ranks")
                return _configured(profile, devices)
            raise UnknownDeviceLocality(f"No reliable NPU CPU affinity for logical device {device}")
        domains.append(domain)
    return domains
