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
"""Read-only per-node memory snapshots for Linux host affinity diagnostics."""

import os
from pathlib import Path

_MIB = 1024 * 1024


def _normal_blocks(node: int, buddy: Path) -> int | None:
    """Sum bytes in free Normal-zone blocks of at least 2 MiB, across all orders."""
    page = os.sysconf("SC_PAGE_SIZE")
    if page <= 0:
        return None
    with buddy.open(encoding="ascii") as stream:
        for line in stream:
            fields = line.split()
            if fields[:4] != ["Node", f"{node},", "zone", "Normal"]:
                continue
            counts = [int(value) for value in fields[4:]]
            if not counts or min(counts) < 0:
                return None
            return sum(count * (page << order) for order, count in enumerate(counts)
                       if (page << order) >= 2 * _MIB)
    return None


def _free_bytes(node: int, root: Path) -> int | None:
    with (root / f"node{node}/meminfo").open(encoding="ascii") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) == 5 and fields[:3] == ["Node", str(node), "MemFree:"] and fields[4] == "kB":
                size = int(fields[3])
                return size * 1024 if size >= 0 else None
    return None


def memory_snapshot(
    node: int, root: Path = Path("/sys/devices/system/node"), buddy: Path = Path("/proc/buddyinfo")
) -> str:
    """Report independent, best-effort observations without predicting allocation success."""

    def mib(value: int | None) -> str:
        return "unknown" if value is None else f"{value / _MIB:.2f}"

    try:
        free = _free_bytes(node, root)
    except (OSError, ValueError):
        free = None
    try:
        large = _normal_blocks(node, buddy)
    except (OSError, ValueError, AttributeError):
        large = None
    return f"node={node} free_mib={mib(free)} normal_free_ge_2m_mib={mib(large)}"
