#!/usr/bin/env python3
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
"""Single original-trace pass for the independently maintained feature consumers.

Each rank writes only into this run's output tree. Existing source fingerprints
are checked by each normal feature entrypoint; no global/development cache exists.
"""

from importlib import import_module
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
PARALLEL = SCRIPTS / "features/parallel/script"
OVERVIEW = SCRIPTS / "features/overview/script"
if not PARALLEL.is_dir():
    PARALLEL = SCRIPTS.parent / "功能02_5D并行通信图/script"
    OVERVIEW = SCRIPTS.parent / "功能01_每卡Step耗时统计/script"


def prepare_rank(task):
    """Prepare cached trace records for one rank."""
    enabled = gc.isenabled()
    try:
        if enabled:
            gc.disable()
        return _prepare_rank(task)
    except (OSError, ValueError) as error:
        return {"rank": task[0], "warning": f"rank {task[0]} 未建立共享索引：{error}"}
    finally:
        if enabled:
            gc.enable()


def _prepare_rank(task):
    """Prepare cached trace records for one rank."""
    rank, source, out, overview = task
    out = Path(out)
    sys.path.insert(0, str(PARALLEL))
    parallel_domain_split_module = import_module("parallel_domain_split")
    read_rank = parallel_domain_split_module.read_rank
    fingerprint = parallel_domain_split_module.fingerprint
    dump_json = parallel_domain_split_module.dump_json
    timeline_streams_module = import_module("timeline_streams")
    scan_collector = timeline_streams_module.ScanCollector
    write_scan_cache = timeline_streams_module.write_scan_cache

    sources = {key: Path(value) for key, value in source.items()}
    trace = sources["trace"]
    signature = fingerprint([sources[key] for key in ("trace", "metadata", "info")])
    index = scan_collector(Decimal(0))
    first = None
    if overview:
        spec = importlib.util.spec_from_file_location(
            "_overview_ingest", OVERVIEW / "overview_communication.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        first = module.TraceCollector(
            trace, json.loads(sources["metadata"].read_text(encoding="utf-8")), rank
        )

    def feed(event, ordinal):
        index.feed(event, ordinal)
        if first is not None:
            first.feed(event, ordinal)
        if ordinal and ordinal % 250000 == 0:
            print(
                json.dumps(
                    {"event": "ingest_progress", "rank": rank, "events_seen": ordinal + 1},
                    ensure_ascii=False,
                ),
                flush=True,
            )

    start = time.perf_counter()
    row, _ = read_rank(
        rank, sources, out / "parallel/cache" / f"rank_{rank}.json", refresh=True, observer=feed
    )
    scan_seconds = time.perf_counter() - start
    targets = {int(e["ordinal"]) for e in row["events"]}
    result = index.finish(targets)
    index.pending.clear()
    write_scan_cache(
        out / "parallel/timeline_cache" / f"raw_rank_{rank}.json.gz",
        result,
        timeline_streams_module.trace_signature([trace]),
        Decimal(0),
        targets,
    )
    if first is not None:
        data = first.finish()
        data.update(version=module.VERSION, fingerprint=signature)
        dump_json(out / "overview/cache" / f"communication_rank_{rank}.json", data)
    if fingerprint([sources[key] for key in ("trace", "metadata", "info")]) != signature:
        raise ValueError(f"rank {rank} source changed during ingest")
    stats = {
        "rank": rank,
        "trace_bytes": trace.stat().st_size,
        "trace_passes": 1,
        "source_cache_hit": False,
        "events_seen": row["trace_event_count"],
        "scan_seconds": round(scan_seconds, 3),
        "total_seconds": round(time.perf_counter() - start, 3),
    }
    dump_json(out / "ingest_ranks" / f"rank_{rank}.json", stats)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiling", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--overview", action="store_true")
    args = p.parse_args()
    sys.path.insert(0, str(PARALLEL))
    parallel_domain_split_module = import_module("parallel_domain_split")
    discover = parallel_domain_split_module.discover
    dump_json = parallel_domain_split_module.dump_json

    sources = discover(args.profiling, True)
    start = time.perf_counter()
    tasks = [
        (
            rank,
            {key: str(value) for key, value in source.items()},
            str(args.output_dir.resolve()),
            args.overview,
        )
        for rank, source in sorted(sources.items())
    ]
    print(
        json.dumps(
            {"event": "ingest_start", "ranks": len(tasks), "workers": args.workers}, ensure_ascii=False
        ),
        flush=True,
    )
    rows = []
    warnings = []

    def record(result):
        if "warning" in result:
            warnings.append(result["warning"])
            print(f"WARNING {result['warning']}", file=sys.stderr, flush=True)
        else:
            rows.append(result)
            print(json.dumps({"event": "rank_ingested", **result}, ensure_ascii=False), flush=True)

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(tasks)))) as pool:
            for row in pool.map(prepare_rank, tasks):
                record(row)
    else:
        for task in tasks:
            record(prepare_rank(task))
    report = {
        "mode": "single_pass",
        "workers": args.workers,
        "wall_seconds": round(time.perf_counter() - start, 3),
        "trace_bytes": sum(row["trace_bytes"] for row in rows),
        "trace_passes_per_rank": 1,
        "ranks": rows,
        "warnings": warnings,
    }
    dump_json(args.output_dir / "ingest.json", report)
    print(
        json.dumps(
            {"event": "ingest_complete", **{k: v for k, v in report.items() if k != "ranks"}},
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 2 if warnings else 0


if __name__ == "__main__":
    raise SystemExit(main())
