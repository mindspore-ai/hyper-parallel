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
"""Linux CPU domains visible to the target worker."""

import re
from pathlib import Path


def parse_cpus(value: str) -> frozenset[int]:
    """Parse Linux CPU list syntax, including disjoint ranges."""
    cpus = set()
    for part in value.split(","):
        if not re.fullmatch(r"[0-9]+(-[0-9]+)?", part):
            raise ValueError(f"Invalid CPU list: {value}")
        bounds = part.split("-")
        first, last = int(bounds[0]), int(bounds[-1])
        if first > last or last > 65535:
            raise ValueError(f"Invalid CPU range: {part}")
        cpus.update(range(first, last + 1))
    return frozenset(cpus)


def discover_nodes(root: Path = Path("/sys/devices/system")) -> dict[int, frozenset[int]]:
    """Read the complete partition of online CPUs without applying a thread mask."""
    online = parse_cpus((root / "cpu/online").read_text().strip())
    nodes = {}
    for path in (root / "node").glob("node[0-9]*/cpulist"):
        value = path.read_text().strip()
        if value:
            nodes[int(path.parent.name[4:])] = parse_cpus(value) & online
    if not nodes or frozenset().union(*nodes.values()) != online or sum(map(len, nodes.values())) != len(online):
        raise ValueError("Incomplete NUMA topology")
    return nodes


def _l3_groups(base: Path) -> set[frozenset[int]]:
    """Read cache sharing masks without assuming a cache index or contiguous CPU IDs."""
    return {
        parse_cpus((entry / "shared_cpu_list").read_text().strip())
        for entry in (base / "cache").glob("index*")
        if (entry / "level").read_text().strip() == "3"
    }


def ranked_l3_domains(
    node: frozenset[int], rank: frozenset[int], root: Path = Path("/sys/devices/system")
) -> tuple[frozenset[int], ...]:
    """Order local L3 groups by native overlap and then CPU ID for per-thread tie breaks."""
    if not rank or not rank <= node:
        raise ValueError("Expected a nonempty rank on one NUMA node")
    groups = set()
    covered = set()
    for cpu in sorted(node):
        masks = _l3_groups(root / f"cpu/cpu{cpu}")
        if len(masks) != 1:
            raise ValueError(f"Missing or ambiguous L3 topology for CPU {cpu}")
        group = masks.pop() & node
        if cpu not in group or (group not in groups and covered.intersection(group)):
            raise ValueError(f"Inconsistent L3 topology for CPU {cpu}")
        groups.add(group)
        covered.update(group)
    return tuple(sorted(groups, key=lambda group: (-len(group & rank), min(group))))
