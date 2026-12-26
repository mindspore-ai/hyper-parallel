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
"""Adam device envelopes and independent checkpoint layer replay segments.

Uses fingerprint-validated device/Python/flow indices from timeline_streams.
The CLI refreshes annotations from existing parse products without rescanning traces.
"""

from importlib import import_module
from collections import Counter, defaultdict
from decimal import Decimal as D
import gzip
import gc
import json
from pathlib import Path
import re

CHECKPOINT_BACKWARD = re.compile(r"(?:tensor_parallel/random|utils/checkpoint)\.py\(\d+\):\s*backward$")
REPLAY_FORWARD = re.compile(r"(?:transformer_block|transformer_layer)\.py\(\d+\):\s*custom_forward$")
ADAM = re.compile("adam", re.I)


def _load_transfer_proof(packed, pp_report, rank, load_proof):
    """Load transfer proof."""
    if packed and any(
        event["rank"] == rank
        and re.fullmatch(r"(?:hcom|hccl)_(?:send|receive)__\d+_\d+_\d+", event["name"], re.I)
        for event in pp_report["events"]
    ):
        load_proof()


def _ensure_replay_witnesses(packed, host_replays, data, load_proof):
    """Ensure replay witnesses."""
    if packed and host_replays and "witnesses" not in data:
        load_proof()
    witnesses = data.get("witnesses", {})
    return witnesses


def _skip_backward_index(packed, regions):
    """Skip backward index."""
    return packed and not any(region["phase"] == "b" for region in regions)


def _layer_marks(marks):
    """Layer marks."""
    layers = [
        mark
        for mark in marks
        if re.search(r"(?:^|\.)layer\.\d+$", mark["name"]) and ".teacher." not in mark["name"]
    ]
    return layers


def _explicit_replay(mark, explicit, backward, origin, layers):
    """Explicit replay."""
    begin, end = D(mark["begin"]), D(mark["end"])
    parents = [
        region
        for region in backward.values()
        if region["micro"] == int(explicit[1])
        and D(region["framework_start_us"])
        <= begin - origin
        < end - origin
        <= D(region["framework_end_us"])
    ]
    scopes = [
        layer
        for layer in layers
        if layer["tid"] == mark["tid"]
        and layer["pid"] == mark["pid"]
        and D(layer["begin"]) <= begin < end <= D(layer["end"])
    ]
    if _has_single_parent(parents, scopes):
        layer = scopes[0]
        yield dict(
            mark,
            start_us=str(begin - origin),
            end_us=str(end - origin),
            parent_region_id=parents[0]["region_id"],
            recorded_layer=int(layer["name"].split(".")[-1]),
            checkpoint_parent=dict(
                layer,
                start_us=str(D(layer["begin"]) - origin),
                end_us=str(D(layer["end"]) - origin),
            ),
        )


def _clip_replays(pp_report, recompute):
    """Clip replays."""
    parent_map = {region["region_id"]: region for region in pp_report["compute_regions"]}
    for replay in recompute:
        parent = parent_map[replay["parent_region_id"]]
        left = max(D(replay["start_us"]), D(parent["display_start_us"]))
        right = min(D(replay["end_us"]), D(parent["display_end_us"]))
        replay.update(
            display_start_us=str(left),
            display_end_us=str(max(left, right)),
            displayable=parent.get("displayable", True) and right > left,
        )


def _backward_index(regions):
    """Backward index."""
    backward = {str(r["source_ordinal"]): r for r in regions if r["phase"] == "b"}
    return backward


def _region_index(regions):
    """Region index."""
    region_map = {r["region_id"]: r for r in regions}
    return region_map


def _collect_optimizer_windows(pp_report, rank, adam_by_step, marks, origin, data, markers, streams):
    """Collect optimizer windows."""
    for step, bounds in pp_report["steps"].items():
        if adam_by_step.get(str(step)):
            continue
        candidates = [
            mark
            for mark in marks
            if mark["name"].startswith("Optimizer.step#")
            and D(bounds["start_us"])
            <= D(mark["begin"]) - origin
            < D(mark["end"]) - origin
            <= D(bounds["end_us"])
        ]
        if not candidates:
            candidates = [
                mark
                for mark in marks
                if re.search(r"(?:^|\.)optimizer$", mark["name"])
                and D(bounds["start_us"])
                <= D(mark["begin"]) - origin
                < D(mark["end"]) - origin
                <= D(bounds["end_us"])
            ]
        if len(candidates) != 1:
            continue
        marker = candidates[0]
        start, end = D(marker["begin"]) - origin, D(marker["end"]) - origin
        launches = data.get("launches", {})
        updates = [
            event
            for event in data["events"]
            if event["kind"] == "compute"
            and str(event["step"]) == str(step)
            and marker["ordinal"] in launches.get(event["event_id"], {}).get("scope_ordinals", [])
        ]
        left = min((D(event["start_us"]) for event in updates), default=start)
        right = max((D(event["end_us"]) for event in updates), default=end)
        markers.append(
            {
                "region_id": f"opt:{rank}:{step}:framework",
                "rank": rank,
                "stage": streams["rank_info"][str(rank)].get("stage"),
                "step": step,
                "phase": "opt",
                "label": "opt" if updates else "opt (CPU)",
                "start_us": str(start),
                "end_us": str(end),
                "duration_us": str(end - start),
                "display_start_us": str(left),
                "display_end_us": str(right),
                "source_name": marker["name"],
                "source_ordinal": marker["ordinal"],
                "display_basis": "优化器作用域内下发的设备计算首尾" if updates else "仅框架区间",
                "source_pid": marker["pid"],
                "source_tid": marker["tid"],
                "event_ids": [],
                "kernel_count": 0,
                "kernel_duration_us": "0",
                "evidence_level": "framework_optimizer",
                "basis": "显式 Optimizer.step 框架区间，非异步设备执行包络",
            }
        )


def _add_recorded_replays(output_dir, rank, pp_report, host_replays, backward):
    """Add recorded replays."""
    rank_cache = output_dir / f"cache/rank_{rank}.json"
    marks = (
        json.loads(rank_cache.read_text(encoding="utf-8"))["enrichment"].get("training_marks", [])
        if rank_cache.exists()
        else []
    )
    origin = D(pp_report["time_origin_us"])
    for host in annotated_replays(marks, backward, origin):
        host_replays[str(host["ordinal"])] = host
    return marks, origin


def _has_single_parent(parents, scopes):
    """Has single parent."""
    return len(parents) == len(scopes) == 1


def _has_one_layer(enclosing, parents):
    """Has one layer."""
    return len(enclosing) != 1 or len(parents) != 1


def _is_verified_replay(layers, proven):
    """Is verified replay."""
    return proven and isinstance(layers, list)


def annotate_layer_numbers(markers, report, evidence=None):
    """Name proven per-layer block replay segments in reverse local-layer order."""
    model_evidence = import_module("mindspeed_domains").model_evidence

    evidence = evidence or model_evidence(report["profiling_path"], report.get("model_log_dir"))
    config = evidence["values"]
    replays = defaultdict(list)
    for replay in markers.get("recompute_regions", []):
        replays[replay["parent_region_id"]].append(replay)
    counts = config.get("recompute_num_layers")
    layers = config.get("num_layer_list")
    valid = config.get("recompute_method") == "block" and config.get(
        "virtual_pipeline_model_parallel_size"
    ) in (None, 1)

    def _annotate_replays():
        nonlocal replay
        for records in replays.values():
            stage = records[0].get("stage")
            expected = (
                counts[stage]
                if isinstance(counts, list) and isinstance(stage, int) and stage < len(counts)
                else counts
            )
            total = (
                layers[stage]
                if isinstance(layers, list) and isinstance(stage, int) and stage < len(layers)
                else None
            )
            proven = (
                valid
                and isinstance(expected, int)
                and expected > 0
                and len(records) == expected
                and (total is None or expected <= total)
            )
            for index, replay in enumerate(sorted(records, key=lambda value: D(value["display_start_us"]))):
                actual = replay["framework_replays"][0].get("recorded_layer")
                if actual is not None:
                    replay.update(
                        global_layer_number=actual,
                        layer_number=actual,
                        label=f"L{actual}r",
                        layer_number_basis="重执行区间内唯一的显式全局层标记",
                    )
                    continue
                number = expected - index if proven else None
                replay.update(
                    layer_number=number,
                    label=f"L{number}r" if number is not None else "L?r",
                    layer_number_basis="block重算前K个本地层；完整K段证据按设备显示时间逆序编号"
                    if proven
                    else "层号证据不足，不按不完整片段补造",
                )
                if _is_verified_replay(layers, proven):
                    replay["global_layer_number"] = sum(layers[:stage]) + number

    _annotate_replays()
    markers["layer_configuration"] = {
        "values": {
            key: config.get(key) for key in ("num_layer_list", "recompute_num_layers", "recompute_method")
        },
        "sources": evidence["sources"],
    }
    return markers


def _read_index(path):
    # These acyclic JSON indices contain many tiny lists; avoid repeated GC scans.
    """Load the cached rank event index."""
    enabled = gc.isenabled()
    try:
        if enabled:
            gc.disable()
        with gzip.open(path, "rt") as handle:
            return json.load(handle)
    finally:
        if enabled:
            gc.enable()


def annotated_replays(marks, backward, origin):
    """Yield recompute intervals with unambiguous backward parents."""
    hooks = [mark for mark in marks if mark["name"].endswith(": unpack_hook")]
    layers = _layer_marks(marks)
    for mark in marks:
        explicit = re.search(r"(?:^|\.)R\.micro\.(\d+)$", mark["name"])
        if explicit:
            yield from _explicit_replay(mark, explicit, backward, origin, layers)
            continue
        if not mark["name"].endswith(": recompute_fn"):
            continue
        begin, end = D(mark["begin"]), D(mark["end"])
        enclosing = [
            hook
            for hook in hooks
            if hook["tid"] == mark["tid"]
            and hook["pid"] == mark["pid"]
            and D(hook["begin"]) <= begin < end <= D(hook["end"])
        ]
        parents = [
            region
            for region in backward.values()
            if D(region["framework_start_us"])
            <= begin - origin
            < end - origin
            <= D(region["framework_end_us"])
        ]
        if _has_one_layer(enclosing, parents):
            continue
        hook = enclosing[0]
        indices = {
            int(layer["name"].split(".")[-1])
            for layer in layers
            if layer["tid"] == mark["tid"] and begin <= D(layer["begin"]) < D(layer["end"]) <= end
        }
        yield dict(
            mark,
            start_us=str(begin - origin),
            end_us=str(end - origin),
            parent_region_id=parents[0]["region_id"],
            recorded_layer=next(iter(indices), None) if len(indices) == 1 else None,
            checkpoint_parent=dict(
                hook, start_us=str(D(hook["begin"]) - origin), end_us=str(D(hook["end"]) - origin)
            ),
        )


def collect_phase_markers(pp_report, streams, output_dir, ranks=None):
    """Combine framework markers with device execution intervals."""

    align_micro_windows = import_module("pp_flow").align_micro_windows
    device_windows = import_module("pp_flow").device_windows
    enrich_micro_flows = import_module("pp_flow").enrich_micro_flows
    scheduler_witnesses = import_module("pp_flow").scheduler_witnesses

    output_dir = Path(output_dir)
    markers, recompute, sources = [], [], []
    windows = {}
    by_rank = defaultdict(list)

    def _collect_regions():
        nonlocal rank, region
        for region in pp_report["compute_regions"]:
            if str(region["step"]) in pp_report["steps"]:
                by_rank[int(region["rank"])].append(region)
        for rank in streams["rank_info"]:
            by_rank.setdefault(int(rank), [])
        stream_sources = {int(s["rank"]): s for s in streams["sources"]}
        return stream_sources

    stream_sources = _collect_regions()

    def _read_events(regions):
        nonlocal end, event, events, start
        for event in data["events"]:
            if (
                event["kind"] == "compute"
                and ADAM.search(event["name"])
                and str(event["step"]) in pp_report["steps"]
            ):
                adam_by_step[str(event["step"])].append(event)
        for step, events in sorted(adam_by_step.items()):
            start, end = min(D(e["start_us"]) for e in events), max(D(e["end_us"]) for e in events)
            first = min(events, key=lambda e: D(e["start_us"]))
            markers.append(
                {
                    "region_id": f"opt:{rank}:{step}:adam",
                    "rank": rank,
                    "stage": streams["rank_info"][str(rank)].get("stage"),
                    "step": step,
                    "phase": "opt",
                    "label": "opt",
                    "start_us": str(start),
                    "end_us": str(end),
                    "duration_us": str(end - start),
                    "display_start_us": str(start),
                    "display_end_us": str(end),
                    "source_name": first["name"],
                    "source_ordinal": first["source_ordinal"],
                    "source_pid": first["pid"],
                    "source_tid": first["tid"],
                    "event_ids": [e["event_id"] for e in events],
                    "kernel_count": len(events),
                    "kernel_duration_us": str(sum((D(e["duration_us"]) for e in events), D(0))),
                    "evidence_level": "device_adam",
                    "basis": "主计算流中名称含Adam的真实设备算子，从首个开始到末个结束；包络包含间隙，不等于Adam算子时长之和",
                    **{
                        key: first[key]
                        for key in ("stack_status", "stack_id", "stack_reason")
                        if key in first
                    },
                }
            )
        raw_path = cache / f"raw_rank_{rank}.json.gz"
        compact = cache / f"python_rank_{rank}.json.gz"
        raw = None
        if _skip_backward_index(packed, regions):
            raw_index_version = import_module("timeline_streams").RAW_INDEX_VERSION
            trace_signature = import_module("timeline_streams").trace_signature

            raw = {
                "tracks": [],
                "names": [],
                "version": raw_index_version,
                "origin": "0",
                "fingerprint": trace_signature([Path(source["trace"])]),
            }
        elif compact.exists():
            signature = import_module("timeline_streams").trace_signature

            candidate = _read_index(compact)
            if candidate.get("source_index_state") == signature([raw_path]):
                raw = candidate
        if raw is None:
            raw = _read_index(raw_path)
        if raw["fingerprint"] != [
            s for s in derived["fingerprint"] if Path(s["path"]).name == "trace_view.json"
        ]:
            raise ValueError(f"Rank {rank}: Python source index does not match current profiling")
        return raw

    def _select_replays():
        nonlocal parents, row
        for row in replays if phases else ():
            parents = [p for p in checkpoints if D(p[1]) <= D(row[1]) < D(row[2]) <= D(p[2])]
            phase = [p for p in phases if D(p[1]) <= D(row[1]) < D(row[2]) <= D(p[2])]
            if not parents or len(phase) != 1:
                continue
            checkpoint = min(parents, key=lambda p: D(p[2]) - D(p[1]))
            # Deduplicate wrappers of ONE checkpoint, never merge separate layers.
            wrappers = [
                p
                for p in replays
                if D(checkpoint[1]) <= D(p[1]) <= D(row[1])
                and D(row[2]) <= D(p[2]) <= D(checkpoint[2])
                and (D(p[1]) < D(row[1]) or D(row[2]) < D(p[2]))
            ]
            if wrappers:
                continue
            host_replays[str(row[0])] = {
                "ordinal": row[0],
                "pid": track["pid"],
                "tid": track["tid"],
                "start_us": raw_time(row[1]),
                "end_us": raw_time(row[2]),
                "name": names[row[3]],
                "category": "python_function",
                "checkpoint_parent": {
                    "ordinal": checkpoint[0],
                    "name": names[checkpoint[3]],
                    "start_us": raw_time(checkpoint[1]),
                    "end_us": raw_time(checkpoint[2]),
                },
                "parent_region_id": backward[str(phase[0][0])]["region_id"],
            }

    def _add_recompute():
        recompute.append(
            {
                "region_id": f"recompute:{region['region_id']}:{ordinal}",
                "parent_region_id": region["region_id"],
                "rank": rank,
                "stage": region["stage"],
                "step": region["step"],
                "micro": region["micro"],
                "phase": "r",
                "label": str(region["micro"]) + "r",
                "layer_replay_index": layer_numbers[region["region_id"]],
                "start_us": str(start),
                "end_us": str(end),
                "duration_us": str(end - start),
                "kernel_count": len(events),
                "kernel_duration_us": str(sum((D(e["duration_us"]) for e in events), D(0))),
                "evidence_level": "device_flow" if events else "framework_nested",
                "framework_replay_count": 1,
                "framework_replays": [host],
                "event_ids": [e["event_id"] for e in events],
                "source_python_events": [host],
                "basis": (
                    "同一checkpoint层重执行经因果flow关联的设备计算包络"
                    if events
                    else "唯一反向阶段内 checkpoint 重执行；缺少设备关联，保留框架时间"
                )
                + "；按层独立分段并与父b显示区间取交集，不跨层填平间隔",
            }
        )

    def _find_phases():
        nonlocal phases
        phases = [backward[str(n["ordinal"])] for n in parents if str(n["ordinal"]) in backward]
        matches = [host_replays[str(n["ordinal"])] for n in parents if str(n["ordinal"]) in host_replays]
        if len(matches) == 1 and matches[0]["name"].endswith(": recompute_fn") and not phases:
            verified[str(matches[0]["ordinal"])].append(event)
        elif (
            len(phases) == 1
            and len(matches) == 1
            and matches[0]["parent_region_id"] == phases[0]["region_id"]
        ):
            verified[str(matches[0]["ordinal"])].append(event)

    def _match_parent():
        if [public_source_state(item) for item in derived["fingerprint"]] != source[
            "fingerprint"
        ] or derived["time_origin_us"] != pp_report["time_origin_us"]:
            raise ValueError(f"Rank {rank}: phase marker cache does not match current profiling")

    def _classify_checkpoint():
        if CHECKPOINT_BACKWARD.search(name):
            checkpoints.append(row)
        elif REPLAY_FORWARD.search(name):
            replays.append(row)

    def _check_sources(rank):
        for item in derived["fingerprint"]:
            if source_state(Path(item["path"])) != item:
                raise ValueError(f"Rank {rank}: source changed; run the full workflow")

    for rank, regions in sorted(by_rank.items()):
        cache = output_dir / "timeline_cache"
        derived_path = import_module("timeline_streams").derived_path
        evidence_part = import_module("timeline_streams").evidence_part
        source_state = import_module("timeline_streams").source_state
        read_gzip_json = import_module("timeline_streams").read_gzip_json
        public_source_state = import_module("trace_records").public_source_state

        path = derived_path(cache, rank)
        derived = read_gzip_json(path, verify_derived=True)
        source = stream_sources[rank]
        _check_sources(rank)
        _match_parent()
        data = derived["data"]
        packed = evidence_part(path, rank, data)

        def load_proof(packed=packed, data=data):
            acyclic_gc_scope = import_module("timeline_streams").acyclic_gc_scope

            with acyclic_gc_scope():
                proof_data = json.loads(gzip.decompress(packed))
            for field in ("associations", "witnesses"):
                data[field] = proof_data[field]

        _load_transfer_proof(packed, pp_report, rank, load_proof)
        scheduler_witnesses(pp_report, rank, data)
        windows.update(device_windows(regions, data))
        # CPU optimizer.step and asynchronous Adam device execution have different times.
        adam_by_step = defaultdict(list)
        raw = _read_events(regions)
        # Shared ingestion stores exact absolute ns; convert only display times.
        # Containment tests stay in one unchanged raw-index coordinate system.
        shift = (D(raw["origin"]) - D(pp_report["time_origin_us"])) * 1000

        def raw_time(value, shift=shift):
            tick = D(value) + shift
            if tick == tick.to_integral_value():
                tick = int(tick)
            return str(D(tick) / 1000)

        names = raw["names"]
        backward = _backward_index(regions)
        host_replays = {}
        for track in raw["tracks"]:
            checkpoints, replays, phases = [], [], []
            for row in track["nodes"]:
                if row[4] != "python_function":
                    continue
                name = names[row[3]]
                _classify_checkpoint()
                if str(row[0]) in backward:
                    phases.append(row)
            _select_replays()
        marks, origin = _add_recorded_replays(output_dir, rank, pp_report, host_replays, backward)
        _collect_optimizer_windows(pp_report, rank, adam_by_step, marks, origin, data, markers, streams)
        verified = defaultdict(list)
        witnesses = _ensure_replay_witnesses(packed, host_replays, data, load_proof)
        for event in data["events"] if host_replays else ():
            if event["kind"] != "compute":
                continue
            proof = data["associations"].get(event["event_id"])
            if not proof:
                continue
            parents = [witnesses[str(ordinal)] for ordinal in proof["python_ordinals"]]
            _find_phases()
        region_map = _region_index(regions)
        layer_numbers = Counter()
        for ordinal, host in sorted(
            host_replays.items(), key=lambda item: (item[1]["parent_region_id"], D(item[1]["start_us"]))
        ):
            region = region_map[host["parent_region_id"]]
            events = verified.get(ordinal, [])
            start = min(D(e["start_us"]) for e in events) if events else D(host["start_us"])
            end = max(D(e["end_us"]) for e in events) if events else D(host["end_us"])
            layer_numbers[region["region_id"]] += 1
            _add_recompute()
        sources.append(
            {
                "rank": rank,
                "trace": source["trace"],
                "fingerprint": source["fingerprint"],
                "raw_index_version": raw["version"],
                "association_version": derived["version"],
            }
        )
    if ranks is not None and any(event.get("scheduler_call") for event in pp_report["events"]):
        enrich_micro_flows(pp_report, ranks)
    align_micro_windows(pp_report, windows)
    _clip_replays(pp_report, recompute)

    def _group_recompute():
        nonlocal by_rank, parents, rank
        parents = {r["parent_region_id"] for r in recompute}
        proven = {r["parent_region_id"] for r in recompute if r["kernel_count"]}
        by_rank = Counter()
        for rank, _ in {(r["rank"], r["parent_region_id"]) for r in recompute}:
            by_rank[str(rank)] += 1
        result = {
            "schema_version": 2,
            "time_origin_us": pp_report["time_origin_us"],
            "optimizer_regions": markers,
            "recompute_regions": recompute,
            "sources": sources,
            "stats": {
                "optimizer_count": len(markers),
                "optimizer_adam_kernels": sum(r["kernel_count"] for r in markers),
                "recompute_micro_count": len(parents),
                "recompute_by_rank": dict(by_rank),
                "recompute_segment_count": len(recompute),
                "displayable_recompute_segments": sum(r["displayable"] for r in recompute),
                "framework_only_micro_count": len(parents - proven),
                "framework_only_segment_count": sum(not r["kernel_count"] for r in recompute),
                "proven_recompute_kernels": sum(r["kernel_count"] for r in recompute),
            },
            "notes": [
                "opt 优先使用 Adam 设备算子；仅有 Optimizer.step 时单独标为框架区间。",
                "r按checkpoint层重执行独立分段；缺少flow的段标明框架证据，未确认部分不按配置补画。",
            ],
        }
        annotate_layer_numbers(result, pp_report)
        (output_dir / "phase_markers.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return result

    return _group_recompute()


def refresh_annotations(output_dir):
    """Rebuild only annotations/colors from existing, validated parse products."""
    workflow_support_module = import_module("workflow_support")
    load_json = workflow_support_module.load_json
    write_json = workflow_support_module.write_json
    color_config = import_module("timeline_colors").color_config

    out = Path(output_dir)
    pp, streams = load_json(out / "report.json"), load_json(out / "streams/report.json")
    report = load_json(out / "unified_report.json")
    if report["time_origin_us"] != pp["time_origin_us"] or report["profiling_path"] != pp["profiling_path"]:
        raise ValueError("Unified report and parsed streams belong to different inputs")
    markers = collect_phase_markers(pp, streams, out)
    updated = {region["region_id"]: region for region in pp["compute_regions"]}
    for region in report["compute_regions"]:
        region.update(
            {key: value for key, value in updated[region["region_id"]].items() if key != "segments"}
        )
    write_json(out / "report.json", pp)
    write_json(out / "domains/PP/report.json", pp)
    write_json(out / "compute_regions.json", pp["compute_regions"])
    report.update(
        optimizer_regions=markers["optimizer_regions"],
        recompute_regions=markers["recompute_regions"],
        phase_marker_stats=markers["stats"],
        color_config=color_config(),
    )
    report["stats"]["phase_markers"] = markers["stats"]
    report["notes"] = [
        n for n in report.get("notes", []) if not n.startswith(("opt为", "r仅标记", "r按checkpoint"))
    ] + markers["notes"]
    write_json(out / "unified_report.json", report)
    summary = load_json(out / "unified_summary.json")
    summary.update(stats=report["stats"], notes=report["notes"])
    write_json(out / "unified_summary.json", summary)
    record_state = import_module("refresh_domains").record_state

    record_state(out)
    return markers["stats"]


if __name__ == "__main__":
    argparse = import_module("argparse")

    lock_file = import_module("workflow_support").lock_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with lock_file(args.output_dir / ".workflow.lock"):
        print(json.dumps(refresh_annotations(args.output_dir), ensure_ascii=False))
