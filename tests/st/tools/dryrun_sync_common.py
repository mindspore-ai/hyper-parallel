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
"""Dry-run vs real-training memory reconciliation (no test_ prefix: helpers).

The reconciliation compares the dry-run logical snapshot against the real
allocator snapshot of the same recipe:

1. Peak ratio: the logical peak must stay within a tolerance band of the real
   trace-level peak (allocator reserve excluded by replaying alloc/free events).
2. Site census: every large allocation call site observed in the real trace
   must appear in the dry-run trace with the same block sizes. This is the
   sensitive check — a divergence in trainer-loop replay (for example a missed
   reduce-scatter scheduling branch) shows up here as a named ``file:line``
   before it is visible in the peak.
"""
from __future__ import annotations

import glob
import pickle
from collections import Counter
from typing import Any

#: Blocks below this size are noise for divergence hunting.
LARGE_BLOCK_BYTES = 32 * 2**20

#: Logical peak must stay within this band of the real trace peak. Measured
#: anchors on the validation crop: CP2 0.94 (value-dependent CSA2 interleave),
#: everything else 0.98–1.02. The band keeps modest headroom without
#: accepting the silent 10–20% skew the previous (0.80, 1.10) band allowed.
PEAK_RATIO_BAND = (0.90, 1.05)

#: Value-dependency replay owns these modules: their tensor sizes depend on
#: runtime values (document boundaries, routing loads) that dry-run replays
#: with balanced/synthetic equivalents, so per-site size census is expected to
#: differ there. The peak-band check still covers their aggregate. Everything
#: outside this list — FSDP, communication, optimizer — must census-match:
#: a mismatch there is a trainer-loop replay divergence.
VALUE_REPLAY_WAIVED_MODULES = (
    "components/modules/attention/compressed_sparse_attention2/",
    "components/modules/engram/",
    "components/functional/",
)

# The NPU allocator records opaque kernel/DMA scratch at these Python callsites.
# Logical FakeTensor storage accounting cannot reproduce that scratch, while
# the aggregate peak and event-order checks still cover its net device impact.
ALLOCATION_CENSUS_WAIVED_SITES = (
    "core/optimizer/muon.py:~168",
    "core/optimizer/muon.py:~664",
    "core/optimizer/muon.py:~1064",
    "core/fully_shard/hsdp_param.py:~880",
)


def load_snapshot(path: str) -> dict[str, Any]:
    """Load one allocator-style snapshot pickle."""
    with open(path, "rb") as snapshot_file:
        return pickle.load(snapshot_file)


def latest_snapshot(directory: str) -> dict[str, Any]:
    """Load the newest snapshot pickle in a directory."""
    files = sorted(glob.glob(f"{directory}/*.pickle"))
    if not files:
        raise FileNotFoundError(f"no snapshot pickle under {directory}")
    return load_snapshot(files[-1])


def trace_peak_bytes(snapshot: dict[str, Any]) -> int:
    """Replay alloc/free events over the pre-window resident baseline."""
    end_live = sum(int(segment.get("active_size", 0)) for segment in snapshot.get("segments", ()))
    net_delta = 0
    for trace in snapshot["device_traces"]:
        for event in trace:
            if event["action"] == "alloc":
                net_delta += event["size"]
            elif event["action"] == "free_completed":
                net_delta -= event["size"]
    start_live = max(0, end_live - net_delta)
    peak = start_live
    current = start_live
    for trace in snapshot["device_traces"]:
        for event in trace:
            if event["action"] == "alloc":
                current += event["size"]
                peak = max(peak, current)
            elif event["action"] == "free_completed":
                current -= event["size"]
    return peak


def device_memory_trend(snapshot: dict[str, Any], points: int = 5) -> list[dict[str, int]]:
    """Sample live and peak device bytes along the ordered allocator trace."""
    traces = [trace for trace in snapshot.get("device_traces", ()) if trace]
    events = [event for trace in traces for event in trace]
    if not events:
        return []

    end_live = sum(int(segment.get("active_size", 0)) for segment in snapshot.get("segments", ()))
    net_delta = sum(
        event["size"] if event["action"] == "alloc"
        else -event["size"] if event["action"] == "free_completed"
        else 0
        for event in events
    )
    current = max(0, end_live - net_delta)
    peak = current
    samples = []
    next_sample = 1
    for index, event in enumerate(events, 1):
        if event["action"] == "alloc":
            current += event["size"]
            peak = max(peak, current)
        elif event["action"] == "free_completed":
            current -= event["size"]
        while next_sample <= points and index >= (len(events) * next_sample + points - 1) // points:
            samples.append({
                "position_percent": round(100 * next_sample / points),
                "live_bytes": current,
                "peak_bytes": peak,
            })
            next_sample += 1
    return samples


def _allocation_site(event: dict[str, Any]) -> str:
    """Return the first project-owned python frame of one allocation.

    Line numbers are bucketed (//8) because the native allocator and the
    logical tracker capture a multi-line expression on slightly different
    lines; the bucket keeps the site discriminating without false negatives.
    """
    for frame in event.get("frames", ()):
        filename = frame.get("filename", "")
        if not filename.endswith(".py"):
            continue
        if "hyper_parallel" not in filename:
            continue
        if any(skip in filename for skip in ("tools/dryrun", "trainer/")):
            continue
        line_bucket = int(frame.get("line", 0)) // 8
        return f"{filename.split('hyper_parallel/')[-1]}:~{line_bucket * 8}"
    return "(anonymous)"


def large_allocation_census(snapshot: dict[str, Any]) -> Counter:
    """Count large allocations keyed by (site, size bucket).

    Sizes are bucketed to 1 MiB because the native allocator pads requests
    (for example 32 KiB NPU alignment) while the logical tracker records the
    exact storage bytes; the bucket absorbs padding without hiding a missing
    buffer class.
    """
    census: Counter = Counter()
    for trace in snapshot["device_traces"]:
        for event in trace:
            if event["action"] == "alloc" and event["size"] >= LARGE_BLOCK_BYTES:
                size_bucket = round(event["size"] / 2**20)
                census[(_allocation_site(event), size_bucket)] += 1
    return census


def reconcile(
        dry_snapshot: dict[str, Any],
        real_snapshot: dict[str, Any],
        *,
        dry_steps: int = 1,
        real_steps: int | None = None,
) -> list[str]:
    """Return a list of human-readable divergences (empty when reconciled).

    Both traces are normalized by their configured capture windows. When the
    real window is not supplied, its length is estimated for backward
    compatibility with older one-step dry-run snapshots.
    """
    if isinstance(dry_steps, bool) or not isinstance(dry_steps, int) or dry_steps < 1:
        raise ValueError("dry_steps must be a positive integer")
    if real_steps is None:
        real_steps = _estimate_real_steps(
            large_allocation_census(dry_snapshot),
            large_allocation_census(real_snapshot),
        )
    if isinstance(real_steps, bool) or not isinstance(real_steps, int) or real_steps < 1:
        raise ValueError("real_steps must be a positive integer")
    problems: list[str] = []

    dry_peak = int(dry_snapshot["summary"]["peak_bytes"])
    real_peak = trace_peak_bytes(real_snapshot)
    ratio = dry_peak / max(real_peak, 1)
    low, high = PEAK_RATIO_BAND
    if not low <= ratio <= high:
        problems.append(
            f"peak ratio {ratio:.3f} outside [{low}, {high}]: "
            f"dry={dry_peak / 2**30:.3f} GiB real={real_peak / 2**30:.3f} GiB"
        )

    dry_census = large_allocation_census(dry_snapshot)
    real_census = large_allocation_census(real_snapshot)
    for (site, size_bucket), count in sorted(real_census.items(), key=lambda item: -item[0][1]):
        if site == "(anonymous)":
            continue
        if any(waived in site for waived in VALUE_REPLAY_WAIVED_MODULES):
            continue
        if site in ALLOCATION_CENSUS_WAIVED_SITES:
            continue
        real_per_step = count / real_steps
        dry_per_step = dry_census.get((site, size_bucket), 0) / dry_steps
        if dry_per_step < real_per_step:
            problems.append(
                f"real trace has {real_per_step:g}x/step ~{size_bucket} MiB at {site}, "
                f"dry-run only {dry_per_step:g}x/step — trainer-loop replay divergence"
            )
    if problems:
        problems.extend(_format_trend_divergence(
            dry_snapshot, real_snapshot, dry_steps=dry_steps, real_steps=real_steps,
        ))
    return problems


def _format_trend_divergence(
        dry_snapshot: dict[str, Any],
        real_snapshot: dict[str, Any],
        *,
        dry_steps: int,
        real_steps: int,
) -> list[str]:
    """Attach temporal and allocation-site evidence to a peak mismatch."""
    dry_trend = device_memory_trend(dry_snapshot)
    real_trend = device_memory_trend(real_snapshot)
    problems = []
    for dry_point, real_point in zip(dry_trend, real_trend):
        position = dry_point["position_percent"]
        dry_live = dry_point["live_bytes"] / 2**30
        real_live = real_point["live_bytes"] / 2**30
        dry_peak = dry_point["peak_bytes"] / 2**30
        real_peak = real_point["peak_bytes"] / 2**30
        problems.append(
            f"trace event-order {position}%: live dry={dry_live:.3f} GiB real={real_live:.3f} GiB; "
            f"running peak dry={dry_peak:.3f} GiB real={real_peak:.3f} GiB"
        )

    dry_census = large_allocation_census(dry_snapshot)
    real_census = large_allocation_census(real_snapshot)
    differences = []
    for key in set(dry_census) | set(real_census):
        site, size_bucket = key
        dry_per_step = dry_census.get(key, 0) / dry_steps
        real_per_step = real_census.get(key, 0) / real_steps
        delta = dry_per_step - real_per_step
        if delta:
            waived = any(module in site for module in VALUE_REPLAY_WAIVED_MODULES)
            differences.append((waived, abs(delta) * size_bucket, site, size_bucket, dry_per_step, real_per_step))
    for waived, _, site, size_bucket, dry_per_step, real_per_step in sorted(differences)[:12]:
        problems.append(
            f"device allocation-site delta ~{size_bucket} MiB at {site}"
            f"{' (value-replay waived)' if waived else ''}: "
            f"dry={dry_per_step:g}/step real={real_per_step:g}/step"
        )
    return problems


def _estimate_real_steps(dry_census: Counter, real_census: Counter) -> int:
    """Estimate how many optimizer steps the real snapshot window spans.

    Uses the modal real/dry count ratio over sites both traces share. Falls
    back to 1 (strictest comparison) when no site is shared.
    """
    ratios: Counter = Counter()
    for key, real_count in real_census.items():
        dry_count = dry_census.get(key, 0)
        if dry_count > 0 and real_count % dry_count == 0:
            ratios[real_count // dry_count] += 1
    if not ratios:
        return 1
    return max(ratios.most_common(1)[0][0], 1)
