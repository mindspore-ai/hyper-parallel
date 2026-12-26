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
"""Verify device-lane extraction, CSV Free closure and every available stack."""

from importlib import import_module
from collections import Counter, defaultdict
from decimal import Decimal
import argparse
import csv
import gzip
import json
from pathlib import Path
import re
import struct


def _contains(outer, inner):
    return Decimal(outer["start_us"]) <= Decimal(inner["start_us"]) and Decimal(outer["end_us"]) >= Decimal(
        inner["end_us"]
    )


def verify(output_dir):
    """Verify."""
    ijson = import_module("ijson")

    output_dir = Path(output_dir)

    def _load_indexes():
        nonlocal rank, stream
        analyze = import_module("free_boundaries").analyze

        free_checks = {(str(r["rank"]), r["step"]): r for r in analyze(output_dir)["checks"]}
        report = json.loads((output_dir / "streams/report.json").read_text(encoding="utf-8"))
        pp = json.loads((output_dir / "report.json").read_text(encoding="utf-8"))
        raw_ranks = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((output_dir / "cache").glob("rank_*.json"))
        ]
        cache_versions = {}
        for rank in (row["rank"] for row in raw_ranks):
            versions = {}
            for prefix, expected in [("rank", 4), ("raw_rank", 1)]:
                with gzip.open(output_dir / f"timeline_cache/{prefix}_{rank}.json.gz", "rb") as stream:
                    version = next(ijson.items(stream, "version"))
                assert version == expected
                versions[prefix] = version
            cache_versions[str(rank)] = versions
        raw_comm = {f"{r['rank']}:{e['ordinal']}" for r in raw_ranks for e in r["events"]}
        micro = {r["region_id"]: r for r in pp.get("compute_regions", [])}
        assert set(report["communication_stacks"]) == raw_comm
        assert set(report["micro_stacks"]) == set(micro)
        ids = [e["event_id"] for e in report["events"]]
        assert len(ids) == len(set(ids))
        event_by_id = {e["event_id"]: e for e in report["events"]}
        return cache_versions, event_by_id, free_checks, micro, raw_comm, raw_ranks, report

    cache_versions, event_by_id, free_checks, micro, raw_comm, raw_ranks, report = _load_indexes()
    by_rank = defaultdict(list)
    free = defaultdict(Decimal)
    available = {}

    def _record_event():
        by_rank[str(event["rank"])].append(event)
        assert event["kind"] in ("compute", "copy", "free", "uncovered_communication")
        assert event["event_id"] == f"{event['kind']}:{event['rank']}:{event['source_ordinal']}"
        assert Decimal(event["absolute_start_us"]) - Decimal(report["time_origin_us"]) == Decimal(
            event["start_us"]
        )
        assert Decimal(event["end_us"]) - Decimal(event["start_us"]) == Decimal(event["duration_us"])
        assert Decimal(event["duration_us"]) >= 0
        if event["kind"] == "free":
            assert event["stack_status"] == "not_applicable"
            free[(str(event["rank"]), event["step"])] += Decimal(event["duration_us"])
        elif event["kind"] == "uncovered_communication":
            assert event["stack_status"] == "not_applicable"
        else:
            assert event["stack_status"] in ("available", "sequence_matched", "unavailable")
            if event["stack_status"] == "available":
                available[event["event_id"]] = event["stack_id"]
            elif event["stack_status"] == "sequence_matched":
                assert (
                    event["association_type"] == "sequence_match" and event["stack_id"] in report["stacks"]
                )
                assert event["stack_evidence"]["matching_operators"] >= 5
            else:
                assert event.get("stack_reason")

    for event in report["events"]:
        _record_event()

    def _check_proofs():
        nonlocal identity, item
        for identity, item in report[collection].items():
            assert item["status"] in ("available", "sequence_matched", "unavailable")
            if item["status"] == "available":
                available[identity] = item["stack_id"]
            elif item["status"] == "sequence_matched":
                assert collection == "communication_stacks" and item["association_type"] == "sequence_match"
                assert (
                    item["stack_id"] in report["stacks"]
                    and item["stack_evidence"]["matching_operators"] >= 5
                )
            else:
                assert item.get("reason")

    for collection in ("communication_stacks", "micro_stacks"):
        _check_proofs()

    def _validate_stacks():
        nonlocal identity
        for identity, stack_id in available.items():
            assert stack_id in report["stacks"]
        checked = set()
        partial_checked = set()
        return checked, partial_checked

    checked, partial_checked = _validate_stacks()

    def _initialize_indexes():
        path_categories = Counter()
        stack_boundaries = Counter()
        processes_by_rank = {}
        tlv_checked = 0
        return path_categories, processes_by_rank, stack_boundaries, tlv_checked

    path_categories, processes_by_rank, stack_boundaries, tlv_checked = _initialize_indexes()

    def _validate_boundary():
        nonlocal event, name, raw
        if identity in event_by_id:
            event = event_by_id[identity]
            assert target["ordinal"] == event["source_ordinal"]
            assert target["pid"] == event["pid"] and target["tid"] == event["tid"]
        if identity in micro:
            assert target["ordinal"] == micro[identity]["source_ordinal"]
            assert target["name"] == micro[identity]["source_name"]
        if proof.get("explicit_callstack"):
            raw = proof["explicit_callstack"]["value"]
            frames = (
                raw if isinstance(raw, list) else [f.strip() for f in re.split(r"\n|;", raw) if f.strip()]
            )
        else:
            parents = [nodes[key] for key in proof["python_ordinals"]]
            assert parents
            for parent in parents:
                assert parent["category"] == "python_function"
                assert (parent["pid"], parent["tid"]) == (origin["pid"], origin["tid"])
                assert _contains(parent, origin)
                if origin.get("source_type") == "flow_source_point":
                    assert (
                        Decimal(parent["start_us"])
                        <= Decimal(origin["start_us"])
                        < Decimal(parent["end_us"])
                    )
                    assert origin["start_us"] == origin["end_us"]
            for parent, child in zip(parents, parents[1:]):
                assert _contains(parent, child)
                assert (parent["start_us"], parent["end_us"]) != (
                    child["start_us"],
                    child["end_us"],
                )
            frames = [n["name"] for n in parents]
        boundary = proof["adapter_boundary"]
        cut = len(frames)
        for i, name in enumerate(frames):
            if any(
                re.search(r"(?:^|[/\\])" + re.escape(alias) + r"(?:[/\\]|\.)", name, re.I)
                for alias in boundary["aliases"]
            ):
                cut = i
                break
        assert report["stacks"][proof["stack_id"]]["frames"] == frames[:cut]
        assert boundary["trimmed"] == (cut < len(frames))
        if boundary["trimmed"]:
            assert boundary["first_adapter_frame"] == frames[cut]
        stack_boundaries[
            "trimmed" if boundary["trimmed"] else "no_adapter_boundary_in_recorded_parent_chain"
        ] += 1
        return boundary

    def _check_launch():
        nonlocal contained, node, point
        if edge["category"] == "MindSporeLaunchContainsCANNAPI":
            assert destination["ordinal"] == downstream["ordinal"]
            assert source["tid"] == destination["tid"] == edge["same_os_thread"]
            assert metadata["processes"][source["pid"]].casefold() == "mindspore"
            assert metadata["processes"][destination["pid"]].casefold() == "cann"
            assert "KernelLaunch" in source["name"] or "LaunchTask" in source["name"]
            assert _contains(source, destination)
        else:
            assert edge["category"] in (
                "HostToDevice",
                "async_npu",
                "async_mindspore",
                "async_task_queue",
            )
            contained = nodes[edge["contained_target_node"]]
            assert contained["ordinal"] == downstream["ordinal"]
            assert (contained["pid"], contained["tid"]) == (
                destination["pid"],
                destination["tid"],
            )
            assert _contains(destination, contained)
            for point, node in [
                (edge["source_point"], source),
                (edge["target_point"], destination),
            ]:
                assert (point[1], point[2]) == (node["pid"], node["tid"])
                assert (
                    Decimal(node["start_us"]) * 1000
                    <= Decimal(str(point[3]))
                    <= Decimal(node["end_us"]) * 1000
                )
            if edge["target_mapping"] == "unique original torch_to_npu endpoint on exact device start":
                recorded = data["torch_dispatch"][identity]
                assert edge["category"] == "async_npu" and edge["flow_id"] == recorded["flow_id"]
                assert (
                    edge["source_point"] == recorded["source_point"]
                    and edge["target_point"] == recorded["target_point"]
                )
                assert Decimal(destination["start_us"]) * 1000 == Decimal(str(edge["target_point"][3]))
            else:
                assert Decimal(str(edge["source_point"][3])) <= Decimal(str(edge["target_point"][3]))
            if "connection_id" in edge:
                assert str(source.get("correlation", {}).get("connection_id")) == str(edge["connection_id"])
                assert str(destination.get("correlation", {}).get("connection_id")) == str(
                    edge["connection_id"]
                )
            if source.get("source_type") == "flow_source_point":
                assert source["ordinal"] == edge["source_point"][4]
                assert source["flow_category"] == edge["category"] and source["flow_id"] == edge["flow_id"]
                assert source["phase"] == edge["source_point"][0]

    def _check_raw_event():
        assert item and item["status"] in ("unavailable", "sequence_matched") and identity not in available

    def _check_communication():
        nonlocal edge, name
        if identity in raw_comm:
            assert downstream["ordinal"] == int(identity.split(":")[1])
            expected_names = [downstream["name"]]
            for edge in proof["flow_path"]:
                name = nodes[edge["source_node"]]["name"]
                if expected_names[-1] != name:
                    expected_names.append(name)
            assert item["partial_chain"] == expected_names

    def _check_sample(confirmed, raw):
        raw.seek(confirmed["sample"]["offset"])
        _, length = struct.unpack("<HI", raw.read(6))
        assert length >= 54
        fixed = struct.unpack("<5Qi3Hb3?", raw.read(54))
        assert fixed[1] == (1 << 64) - 1 and fixed[6] == 3 and fixed[7] == 32

    def _validate_connection():
        if "connection_id" in edge:
            assert str(source.get("correlation", {}).get("connection_id")) == str(edge["connection_id"])
            assert str(destination.get("correlation", {}).get("connection_id")) == str(
                edge["connection_id"]
            )

    def _check_destination():
        assert destination["ordinal"] == downstream["ordinal"]
        assert source["tid"] == destination["tid"] == edge["same_os_thread"]
        assert metadata["processes"][source["pid"]].casefold() == "mindspore"
        assert metadata["processes"][destination["pid"]].casefold() == "cann"
        assert "KernelLaunch" in source["name"] or "LaunchTask" in source["name"]
        assert _contains(source, destination)

    def _check_track(contained):
        assert (contained["pid"], contained["tid"]) == (
            destination["pid"],
            destination["tid"],
        )

    def _check_timing(node, point):
        assert Decimal(node["start_us"]) * 1000 <= Decimal(str(point[3])) <= Decimal(node["end_us"]) * 1000

    def _check_flow_path():
        nonlocal destination, downstream, edge, source
        for edge in proof["flow_path"]:
            path_categories[edge["category"]] += 1
            source, destination = nodes[edge["source_node"]], nodes[edge["target_node"]]
            _check_launch()
            downstream = source

    def _validate_event():
        _check_raw_event()
        if item["status"] == "unavailable":
            assert "stack_id" not in item
        assert item.get("known_flow_hops", 0) == len(proof["flow_path"])

    def _validate_sample(diagnosis, name, confirmed):
        assert confirmed["valid_count"] == 0 and confirmed["invalid_count"] > 0
        assert confirmed["invalid_count"] == diagnosis["trace_launch_counts"][name]
        assert confirmed["invalid_count"] == diagnosis["counts"][name]["invalid"]
        assert diagnosis["counts"][name].get("valid", 0) == 0

    def _validate_edge():
        nonlocal boundary, downstream
        boundary = _validate_boundary()
        downstream = target
        _check_flow_path()
        assert downstream["ordinal"] == origin["ordinal"]

    boundary = None
    with gzip.open(output_dir / "streams/associations.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            data = json.loads(line)
            rank = str(data["rank"])
            nodes = data["witnesses"]
            metadata = data["process_metadata"]
            processes_by_rank[rank] = metadata
            for identity, proof in data["associations"].items():
                assert available[identity] == proof["stack_id"]
                assert identity not in checked
                checked.add(identity)
                target = nodes[proof["target_node"]]
                origin = nodes[proof["origin_node"]]
                _validate_edge()
            for identity, proof in data.get("unavailable_associations", {}).items():
                item = report["communication_stacks"].get(identity, report["micro_stacks"].get(identity))
                _validate_event()
                downstream = nodes[proof["target_node"]]
                _check_communication()
                for edge in proof["flow_path"]:
                    source, destination = nodes[edge["source_node"]], nodes[edge["target_node"]]
                    if edge["category"] == "MindSporeLaunchContainsCANNAPI":
                        _check_destination()
                    else:
                        contained = nodes[edge["contained_target_node"]]
                        assert contained["ordinal"] == downstream["ordinal"]
                        _check_track(contained)
                        assert _contains(destination, contained)
                        for point, node in [
                            (edge["source_point"], source),
                            (edge["target_point"], destination),
                        ]:
                            assert (point[1], point[2]) == (node["pid"], node["tid"])
                            _check_timing(node, point)
                        _validate_connection()
                    downstream = source
                if item.get("tlv_confirmed_invalid_flow"):
                    diagnostic = proof["tlv_diagnostic"]
                    name = diagnostic["name"]
                    diagnosis = report["rank_info"][rank]["distcomm_tlv_diagnostics"]
                    assert diagnosis["malformed"] is None and diagnosis["ms_version"] == "2.10.0"
                    assert diagnostic["file"] == diagnosis["file"]
                    confirmed = diagnosis["verified_names"][name]
                    _validate_sample(diagnosis, name, confirmed)
                    with Path(diagnostic["file"]).open("rb") as raw:
                        _check_sample(confirmed, raw)
                    tlv_checked += 1
                partial_checked.add(identity)
    assert checked == set(available), "Every available stack requires complete saved evidence"
    csv_checks = []
    rank_summaries = {}

    def _select_main():
        nonlocal event
        main = next(
            s
            for s in info["hardware_streams"]
            if s["pid"] == info["compute_pid"] and s["tid"] == info["compute_tid"]
        )
        assert metadata["processes"][main["pid"]] == "Ascend Hardware"
        assert main["kernel_count"] == max(s["kernel_count"] for s in info["hardware_streams"])
        kernels = [e for e in by_rank[rank] if e["kind"] == "compute"]
        copies = [e for e in by_rank[rank] if e["kind"] == "copy"]
        assert len(kernels) == main["kernel_count"]
        assert all(e["pid"] == main["pid"] and e["tid"] == main["tid"] for e in kernels)
        assert len(copies) == sum(s["copy_count"] for s in info["hardware_streams"])
        for event in copies:
            assert metadata["processes"][event["pid"]] == "Ascend Hardware"
            task = str(event.get("args", {}).get("Task Type", "")).upper()
            assert not re.search(r"AI[_ ]?CORE|AI[_ ]?VECTOR|AI[_ ]?CPU|MIX[_ ]?AI|AIC|AIV", task)
        for event in by_rank[rank]:
            if event["kind"] == "free":
                assert metadata["processes"][event["pid"]] == "Overlap Analysis"
                assert (
                    event["name"] == "Free"
                    or metadata["threads"][event["pid"] + ":" + event["tid"]] == "Free"
                )
            elif event["kind"] == "uncovered_communication":
                assert metadata["processes"][event["pid"]] == "Overlap Analysis"
                track = metadata["threads"].get(event["pid"] + ":" + event["tid"]) or event["name"]
                assert track.casefold() == "communication(not overlapped)"
        return copies, kernels, main

    def _summarize_rank():
        rank_summaries[rank] = {
            "main_stream": main["label"],
            "compute_count": len(kernels),
            "copy_count": len(copies),
            "copy_same_stream": sum(e["tid"] == main["tid"] for e in copies),
            "copy_other_streams": sum(e["tid"] != main["tid"] for e in copies),
            "free_count": sum(e["kind"] == "free" for e in by_rank[rank]),
            "copy_operations": info["copy_operation_counts"],
        }

    def _check_csv(rank, step, measured, csv_row, boundary):
        csv_checks.append(
            {
                "rank": int(rank),
                "step": step,
                "Free_us": str(measured),
                "original_csv_Free_us": csv_row["Free"],
                "comparison": boundary["explanation"],
                "step_clipped_Free_us": boundary["step_clipped_free_us"],
                "passed": True,
            }
        )

    def _check_overlap(stream, rank, info):
        nonlocal boundary
        for csv_row in csv.DictReader(stream):
            step = csv_row["Step"]
            measured = free[(rank, step)]
            boundary = free_checks[(rank, step)]
            assert boundary["passed"], (rank, step, boundary)
            overlap = info["overlap_summary_us"].get(step, {})
            for key in ("Computing", "Communication", "Communication(Not Overlapped)"):
                assert Decimal(overlap.get(key, 0)) == Decimal(csv_row[key]), (rank, step, key)
            _check_csv(rank, step, measured, csv_row, boundary)

    for row in raw_ranks:
        rank = str(row["rank"])
        info = report["rank_info"][rank]
        metadata = processes_by_rank[rank]
        copies, kernels, main = _select_main()
        trace = next(
            Path(p["path"]) for p in row["fingerprint"] if Path(p["path"]).name == "trace_view.json"
        )
        with (trace.parent / "step_trace_time.csv").open(encoding="utf-8-sig", newline="") as stream:
            _check_overlap(stream, rank, info)
        _summarize_rank()

    def _summarize_checks():
        return {
            "passed": True,
            "stats": report["stats"],
            "rank_summary": rank_summaries,
            "cache_versions": cache_versions,
            "free_original_csv_checks": csv_checks,
            "available_associations_checked": len(checked),
            "unavailable_partial_associations_checked": len(partial_checked),
            "communication_invalid_flow_tlv_diagnostics_checked": tlv_checked,
            "causal_edge_categories": dict(path_categories),
            "adapter_boundaries": dict(stack_boundaries),
            "checks": [
                "Real Ascend Hardware main stream, never CANN host API lane",
                "Copies from every hardware stream; AI compute kernels named MemSet remain compute",
                "Original Overlap Analysis and Free durations exactly match independently generated step CSV",
                "Every available stack has saved flow/nesting evidence with original ordinals",
                "Every Python parent fully contains its source on the identical process/thread",
                "CANN bridge requires a unique recorded MindSpore launch and full same-OS-thread containment",
                "Adapter cutoff reproduces the exact prefix before the first recorded msadapter frame",
                "All original communication events and PP micro regions have an explicit stack status",
            ],
        }

    return _summarize_checks()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "output")
    parser.add_argument(
        "--cli_result",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "validation/timeline_streams_verification.json",
    )
    cli_args = parser.parse_args()
    cli_data = verify(cli_args.output_dir)
    cli_args.result.parent.mkdir(parents=True, exist_ok=True)
    cli_args.result.write_text(json.dumps(cli_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cli_data, ensure_ascii=False))
