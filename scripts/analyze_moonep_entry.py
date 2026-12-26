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
"""Measure host submission and device entry skew for one clock-aligned EP group.

Use the profile directory of a single benchmark microbatch. Pass --ranks for
a subset of global ranks, e.g. one EP group in a larger job. All selected
profilers must share a clock and record the same ordered MegaMoE calls.
"""
import argparse
import csv
from pathlib import Path
import sqlite3
import sys
from contextlib import closing


def read_calls(path):
    """Match one rank's ordered ACL submissions and compute tasks."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        ranks = db.execute("SELECT DISTINCT rankId FROM RANK_DEVICE_MAP").fetchall()
        if len(ranks) != 1:
            raise ValueError(f"Expected one rank in {path}")
        host = db.execute("""
            SELECT CAST(p.startNs AS INTEGER), s.value
            FROM PYTORCH_API p JOIN STRING_IDS s ON s.id = p.name
            WHERE s.value LIKE 'aclnnHyperMegaMoe%' ORDER BY 1
        """).fetchall()
        tasks = db.execute("""
            SELECT CAST(t.startNs AS INTEGER), CAST(t.endNs AS INTEGER), s.value
            FROM COMPUTE_TASK_INFO c JOIN TASK t USING(globalTaskId)
            JOIN STRING_IDS s ON s.id = c.name
            WHERE s.value LIKE 'HyperMegaMoe%' OR s.value LIKE 'aclnnHyperMegaMoe%' ORDER BY 1
        """).fetchall()
    if not host or len(host) != len(tasks):
        raise ValueError(f"Incomplete MegaMoE trace in {path}: {len(host)} launches, {len(tasks)} tasks")
    calls = []
    for (submit, api), (start, end, kernel) in zip(host, tasks):
        if kernel.removeprefix("aclnn").split("_", 1)[0] != api.removeprefix("aclnn") or start < submit or end < start:
            raise ValueError(f"Cannot match {api} to {kernel} in {path}")
        calls.append((api, submit, start, end))
    return ranks[0][0], calls


def compare(runs):
    """Return one record per invocation. All durations are in milliseconds."""
    if len(runs) < 2:
        raise ValueError("Need profiles from at least two ranks")
    reference = [call[0] for call in next(iter(runs.values()))]
    if any([call[0] for call in calls] != reference for calls in runs.values()):
        raise ValueError("MegaMoE call order differs between ranks")
    for index, api in enumerate(reference):
        submit = {r: calls[index][1] for r, calls in runs.items()}
        start = {r: calls[index][2] for r, calls in runs.items()}
        end = {r: calls[index][3] for r, calls in runs.items()}
        first = min(start, key=start.get)
        last = max(start, key=start.get)
        skew = start[last] - start[first]
        host_delta = submit[last] - submit[first]
        yield dict(invocation=index, api=api, first_rank=first, last_rank=last,
                   entry_skew_ms=skew / 1e6, host_delta_ms=host_delta / 1e6,
                   queue_delta_ms=(skew - host_delta) / 1e6,
                   last_submit_to_entry_ms=(start[last] - submit[last]) / 1e6,
                   after_last_entry_ms=(max(end.values()) - start[last]) / 1e6)


def main():
    """Write CSV to stdout. Signed host and queue deltas sum to entry skew."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--ranks", nargs="+", type=int)
    args = parser.parse_args()
    runs = {}
    for path in sorted(args.profile.rglob("ascend_pytorch_profiler_*.db")):
        rank, calls = read_calls(path)
        if args.ranks and rank not in args.ranks:
            continue
        if rank in runs:
            raise ValueError(f"Duplicate profile for rank {rank}")
        runs[rank] = calls
    if args.ranks and set(args.ranks) != set(runs):
        raise ValueError(f"Missing ranks {set(args.ranks) - set(runs)}")
    rows = list(compare(runs))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
