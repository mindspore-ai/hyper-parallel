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
"""Explain every rank/Step Free difference using the original per-rank Step boundaries."""

import argparse
import csv
from collections import defaultdict
from decimal import Decimal as D, InvalidOperation
from pathlib import Path
import ijson
from workflow_support import load_json, write_json


def _sub_nanosecond_difference(cut, raw, reason, target):
    """Sub nanosecond difference."""
    return (
        reason == "unexplained_difference"
        and target is not None
        and (cut is not None)
        and (min(abs(raw - target), abs(cut - target)) < D("0.0005"))
    )


def analyze(output_dir):
    """Derive uncovered intervals and their boundary evidence."""
    out = Path(output_dir)
    pp = load_json(out / "report.json")
    origin = D(pp["time_origin_us"])
    bounds = {}
    expected = {}
    observed = defaultdict(D)
    clipped = defaultdict(D)
    examples = defaultdict(list)
    for path in sorted((out / "cache").glob("rank_*.json")):
        row = load_json(path)
        rank = int(row["rank"])
        for step in row["steps"]:
            left = D(step["absolute_start_us"]) - origin
            bounds[(rank, str(step["step"]))] = (left, left + D(step["duration_us"]))
    for src in pp["sources"]:
        path = Path(src["trace"]).parent / "step_trace_time.csv"
        if path.exists():
            with path.open(encoding="utf-8-sig") as handle:
                for row in csv.DictReader(handle):
                    step = (row.get("Step") or "").strip()
                    try:
                        value = D(row.get("Free") or "")
                    except InvalidOperation:
                        continue
                    if step and value.is_finite() and value >= 0:
                        expected.setdefault((int(src["rank"]), step), value)
    stream_path = out / "streams/report.json"
    if not stream_path.exists():
        result = {"status": "not_requested", "checks": [], "reason": "本次没有设备流报告。"}
        write_json(out / "free_boundaries.json", result)
        return result
    with stream_path.open("rb") as handle:
        for event in ijson.items(handle, "events.item"):
            if event["kind"] != "free":
                continue
            scope = (int(event["rank"]), str(event["step"]))
            start, end = D(event["start_us"]), D(event["end_us"])
            observed[scope] += end - start
            if scope not in bounds:
                continue
            left, right = bounds[scope]
            duration = max(D(0), min(end, right) - max(start, left))
            clipped[scope] += duration
            if duration != end - start:
                examples[scope].append(
                    {
                        "event_id": event["event_id"],
                        "source_ordinal": event["source_ordinal"],
                        "start_us": str(start),
                        "end_us": str(end),
                        "step_start_us": str(left),
                        "step_end_us": str(right),
                        "outside_step_us": str(end - start - duration),
                    }
                )
    checks = []

    def _collect_boundaries():
        nonlocal rank, result, scope, step
        for rank, step in sorted(set(expected) | set(observed)):
            scope = (rank, step)
            raw = observed[scope]
            target = expected.get(scope)
            cut = clipped[scope] if scope in bounds else None
            reason = (
                "missing_source_csv"
                if target is None
                else "missing_step_bounds"
                if cut is None
                else "exact"
                if raw == target
                else "step_boundary_clipping"
                if cut == target
                else "unexplained_difference"
            )
            if _sub_nanosecond_difference(cut, raw, reason, target):
                reason = "sub_ns_rounding"
            if scope not in observed and target not in (None, D(0)):
                reason = "missing_overlap_free"
            checks.append(
                {
                    "rank": rank,
                    "step": step,
                    "overlap_free_us": str(raw),
                    "step_clipped_free_us": str(cut) if cut is not None else None,
                    "csv_free_us": str(target) if target is not None else None,
                    "difference_us": str(raw - target) if target is not None else None,
                    "explanation": reason,
                    "passed": reason in ("exact", "step_boundary_clipping", "sub_ns_rounding"),
                    "crossing_events": examples[scope],
                }
            )
        result = {
            "status": "complete"
            if checks and all(c["passed"] for c in checks if c["step"] != "unassigned")
            else "partial",
            "checks": checks,
            "policy": "图表保留原始完整Overlap色块；仅对比CSV时按各卡Step裁剪，不改写原始事件。",
        }
        write_json(out / "free_boundaries.json", result)
        return result

    return _collect_boundaries()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    print(analyze(a.output_dir))
