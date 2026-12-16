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
"""Bounded, production per-rank scheduling; workers publish caches atomically."""

from importlib import import_module
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import hashlib
import json
import time
from pathlib import Path


def _rank_input(task):
    read_rank = import_module("parallel_domain_split").read_rank

    rank, source, out, refresh = task
    try:
        row, hit = read_rank(rank, source, Path(out) / "cache" / f"rank_{rank}.json", refresh)
    except (OSError, ValueError):
        # The coordinator handles unreadable ranks and records their failures.
        return {"rank": rank, "cache_hit": False}
    return {"rank": rank, "cache_hit": hit, "events": len(row["events"])}


def prepare_rank_inputs(sources, out, workers, refresh=False):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(
            pool.map(_rank_input, [(rank, src, str(out), refresh) for rank, src in sorted(sources.items())])
        )


def _stream_input(task):
    """Resolve the input stream for a single rank."""
    started = time.perf_counter()
    print(json.dumps({"event": "stream_rank_start", "rank": task[0]}), flush=True)
    timeline_streams_module = import_module("timeline_streams")
    rank_report = timeline_streams_module.rank_report
    write_gzip = timeline_streams_module.write_gzip
    read_gzip_json = timeline_streams_module.read_gzip_json
    version = timeline_streams_module.VERSION
    adapter_aliases = timeline_streams_module.ADAPTER_ALIASES
    load_json = import_module("workflow_support").load_json

    rank, out = task
    out = Path(out)
    row = load_json(out / f"cache/rank_{rank}.json")
    pp = load_json(out / "report.json")
    source = next(s for s in pp["sources"] if int(s["rank"]) == rank)
    trace = Path(source["trace"])
    signature = timeline_streams_module.trace_signature([trace, Path(source["metadata"])])
    origin = Decimal(pp["time_origin_us"])
    stage = pp.get("rank_stages", {}).get(str(rank))
    if stage is None:
        stage = next(
            (g["members"].index(rank) for g in pp["groups"] if g["kind"] == "pp" and rank in g["members"]),
            None,
        )
    if row.get("metadata", {}).get("distributed_args", {}).get("pipeline_model_parallel_size") == 1:
        stage = 0
    key = hashlib.sha256(
        json.dumps(
            {
                "stage": stage,
                "communication_ordinals": sorted(int(e["ordinal"]) for e in row["events"]),
                "micro_sources": [
                    (r["region_id"], r.get("source_ordinal"), r.get("source_name"))
                    for r in pp["compute_regions"]
                    if int(r["rank"]) == rank
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode()
    ).hexdigest()
    path = out / f"timeline_cache/rank_{rank}.json.gz"
    if path.exists():
        cached = read_gzip_json(path)
        if (
            cached.get("version") == version
            and cached.get("fingerprint") == signature
            and cached.get("input_key") == key
            and cached.get("time_origin_us") == str(origin)
            and cached.get("adapter_aliases") == list(adapter_aliases)
        ):
            return {"rank": rank, "cache_hit": True}
    data = rank_report(
        row, trace, origin, stage, pp, scan_cache=out / f"timeline_cache/raw_rank_{rank}.json.gz"
    )
    if timeline_streams_module.trace_signature([trace, Path(source["metadata"])]) != signature:
        raise ValueError("Source changed during worker extraction")
    write_gzip(
        path,
        {
            "version": version,
            "fingerprint": signature,
            "time_origin_us": str(origin),
            "adapter_aliases": list(adapter_aliases),
            "input_key": key,
            "data": data,
        },
    )
    result = {
        "rank": rank,
        "cache_hit": False,
        "events": len(data["events"]),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    print(json.dumps({"event": "stream_rank_complete", **result}), flush=True)
    return result


def prepare_stream_inputs(ranks, pp, out, workers):
    dump_json = import_module("parallel_domain_split").dump_json

    dump_json(Path(out) / "report.json", pp)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_stream_input, [(int(r["rank"]), str(out)) for r in ranks]))
