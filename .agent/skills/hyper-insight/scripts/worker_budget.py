# Copyright 2026 HyperInsight contributors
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
"""Conservative per-rank concurrency, selected without an agent or GPU runtime."""

import os
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

GIB = 1024**3


def _adjust_concurrency(pressure, workers, active, good, limit):
    """Adjust concurrency."""
    if pressure:
        target = min(workers, pressure["io"], pressure["idle"] + len(active))
        good = good + 1 if target > limit else 0
        limit = min(limit, target)
        if good >= 3:
            limit += 1
            good = 0
    return good, limit


def _dispatch_fixed(function, tasks, workers):
    """Dispatch fixed."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(function, tasks)


def _text(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def resources():
    """Read available host and container resource limits."""
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1

    def _read_limits():
        nonlocal cores
        quota = _text("/sys/fs/cgroup/cpu.max")
        if quota:
            q, period = quota.split()
            if q != "max":
                cores = min(cores, max(1, int(q) // int(period)))
        else:
            for folder in ("cpu", "cpu,cpuacct"):
                q = _text("/sys/fs/cgroup/" + folder + "/cpu.cfs_quota_us")
                period = _text("/sys/fs/cgroup/" + folder + "/cpu.cfs_period_us")
                if q and period:
                    if int(q) > 0:
                        cores = min(cores, max(1, int(q) // int(period)))
                    break
        available = None
        text = _text("/proc/meminfo") or ""
        for line in text.splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
        for limit_path, used_path, stat_path, field in [
            (
                "/sys/fs/cgroup/memory.max",
                "/sys/fs/cgroup/memory.current",
                "/sys/fs/cgroup/memory.stat",
                "inactive_file",
            ),
            (
                "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                "/sys/fs/cgroup/memory/memory.usage_in_bytes",
                "/sys/fs/cgroup/memory/memory.stat",
                "total_inactive_file",
            ),
        ]:
            limit, used = _text(limit_path), _text(used_path)
            if limit and used and limit != "max":
                stats = dict(
                    line.split() for line in (_text(stat_path) or "").splitlines() if len(line.split()) == 2
                )
                reclaimable = min(int(used), int(stats.get(field, 0)))
                remaining = max(0, int(limit) - int(used) + reclaimable)
                available = remaining if available is None else min(available, remaining)
        return max(1, cores), available

    return _read_limits()


def calculate(rank_count, max_trace_bytes, cores, available_bytes, requested=None):
    ranks = max(1, rank_count)
    estimate = GIB + 6 * max_trace_bytes
    memory_cap = 2 if available_bytes is None else max(1, available_bytes // estimate)
    chosen = min(ranks, requested) if requested is not None else min(ranks, max(1, cores), 8, memory_cap)
    if chosen < 1:
        raise ValueError("workers必须大于0")
    return {
        "mode": "manual" if requested is not None else "auto",
        "requested": requested,
        "workers": int(chosen),
        "rank_count": rank_count,
        "cpu_budget": cores,
        "available_memory_bytes": available_bytes,
        "estimated_worker_bytes": estimate,
        "auto_worker_limit": 8,
        "max_trace_bytes": max_trace_bytes,
        "note": "逐卡内存按1GiB+6倍最大trace估计；主进程汇总仍需额外内存，手动workers可覆盖自动预算。",
    }


def choose(probe, requested=None):
    """Select a worker budget for the current capture."""
    rows = (probe or {}).get("ranks", [])
    sizes = []
    for row in rows:
        path = Path(row["trace"])
        if path.is_file():
            sizes.append(path.stat().st_size)
    cores, available = resources()
    fallback = calculate(len(rows), max(sizes, default=0), cores, available, requested)
    if not enabled("ADAPTIVE") or not sizes or available is None:
        return fallback
    previous = sample()
    time.sleep(0.1)
    pressure = capacity(previous, sample(), cores)
    if not pressure:
        return fallback
    reserve = 2 * GIB + sum(sizes)
    estimates = sorted((GIB + 6 * size for size in sizes), reverse=True)
    memory = available - reserve
    count = 0
    for estimate in estimates:
        if estimate > memory:
            break
        memory -= estimate
        count += 1
    limits = {
        "memory": count,
        "tasks": len(sizes),
        "cpu": pressure["idle"],
        "io": pressure["io"],
        "requested": requested or len(sizes),
    }
    workers = min(limits.values())
    return {
        **fallback,
        "mode": "adaptive" if requested is None else "manual",
        "workers": max(1, workers),
        "auto_worker_limit": None,
        "reserve_bytes": reserve,
        "rank_bytes": sizes,
        "limits": limits,
        "note": ",".join(key for key, value in limits.items() if value == workers),
        "sample": pressure,
    }


def enabled(name):
    return os.environ.get("OFFICE_FEATURE_09_" + name, "1") == "1"


def sample():
    """Sample system load when runtime counters are available."""
    try:
        ticks = list(map(int, (_text("/proc/stat") or "").splitlines()[0].split()[1:9]))
        stat = dict(
            line.split()
            for line in (_text("/sys/fs/cgroup/cpu.stat") or "").splitlines()
            if len(line.split()) == 2
        )
        used = (
            int(stat["usage_usec"]) * 1000
            if "usage_usec" in stat
            else int(_text("/sys/fs/cgroup/cpuacct/cpuacct.usage") or 0)
        )
        return sum(ticks), ticks[3], ticks[4], used, time.monotonic_ns()
    except (ValueError, IndexError):
        return None


def capacity(previous, current, cores):
    if not previous or not current:
        return None
    total, idle, blocked, used, duration = [new - old for new, old in zip(current, previous)]
    if total <= 0 or duration <= 0:
        return None
    available = max(1, int(min(cores * idle / total, cores - used / duration)))
    return {"idle": available, "io": 1 if blocked / total > 0.15 else cores, "iowait": blocked / total}


def dispatch(function, tasks, workers, size, reserve=0):
    """Schedule rank tasks within the current resource budget."""
    if not tasks:
        return
    if not enabled("ADAPTIVE"):
        yield from _dispatch_fixed(function, tasks, workers)
        return
    pending = list(reversed(tasks))
    active = {}
    limit = workers
    good = 0
    stalled = None
    previous = sample()
    ratio = 6
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while pending or active:
            cores, memory = resources()
            current = sample()
            pressure = capacity(previous, current, cores)
            previous = current
            good, limit = _adjust_concurrency(pressure, workers, active, good, limit)
            free = None if memory is None else memory - reserve - sum(active.values())
            while pending and len(active) < limit:
                estimate = GIB + int(size(pending[-1]) * ratio)
                if free is not None and free < estimate:
                    break
                active[pool.submit(function, pending.pop())] = estimate
                if free is not None:
                    free -= estimate
            if not active:
                stalled = stalled or time.monotonic()
                if time.monotonic() - stalled >= 60:
                    raise MemoryError(f"需要至少 {estimate + reserve} 字节，资源恢复后使用原输出目录续跑")
                time.sleep(2)
                continue
            stalled = None
            done, _ = wait(active, timeout=2, return_when=FIRST_COMPLETED)
            for future in done:
                active.pop(future)
                result = future.result()
                if result.get("peak_bytes") and result.get("trace_bytes"):
                    ratio = max(ratio, 1.15 * result["peak_bytes"] / result["trace_bytes"])
                yield result
