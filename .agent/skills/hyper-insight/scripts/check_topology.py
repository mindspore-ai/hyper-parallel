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
"""Offline topology regression checks; optionally verify fresh, unannotated reports."""

from importlib import import_module
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

from training_log import resolve_training, SUMMARY_KEYS

sys.path.insert(0, str(Path(__file__).parent / "features/parallel/script"))
construction_schedule = import_module("mindspeed_domains").construction_schedule
parallel_domains_module = import_module("parallel_domains")
resolve_topology = parallel_domains_module.resolve_topology
corroborated_pipeline = parallel_domains_module.corroborated_pipeline
check_consistency = import_module("run_analysis").check_consistency


def exercise(root, dimensions):
    """Check one synthetic topology against the resolved domains."""
    world = dimensions["PP"] * dimensions["TP"] * dimensions["DP"] * dimensions["CP"]
    summary = dict(dimensions, profiling_ranks=world, GBS=8 * dimensions["DP"], MBS=2)
    lines = [f"  {field} .... {summary[key]}" for key, field in SUMMARY_KEYS.items()]
    lines.append("  use_tp_pp_dp_mapping .... False")
    log = root / "worker_0.log"
    log.write_text("\n".join(lines))
    rows: list[dict] = [{"rank": rank, "metadata": {"parallel_group_info": {}}} for rank in range(world)]
    schedule, _ = construction_schedule(dict(dimensions, post_groups_possible=True))
    for alias, entry in schedule.items():
        for rank in entry["members"]:
            rows[rank]["metadata"]["parallel_group_info"]["comm-" + alias] = {
                "group_name": alias,
                "global_ranks": entry["members"],
            }
    for row in rows:
        row["metadata"]["parallel_group_info"]["world"] = {
            "group_name": "hccl_world_group",
            "global_ranks": list(range(world)),
        }
    training = resolve_training(rows, root)
    assert training["summary"] == dict(summary, MBN=4)
    _, topology = resolve_topology(root / "profiling", rows, training, root)
    assert topology["initialization"]["status"] == "verified"
    assert topology["roles"]["world"] == "GLOBAL"
    assert sum(role == "TP" for role in topology["roles"].values()) == world // dimensions["TP"]
    assert sum(role == "PP" for role in topology["roles"].values()) == world // dimensions["PP"]
    assert all("distributed_args" not in row["metadata"] for row in rows)
    if dimensions["PP"] > 1:
        members = list(range(0, world, world // dimensions["PP"]))
        assert corroborated_pipeline(members, summary, ["hcom_batchSendRecv__0"])
        assert not corroborated_pipeline(members[::-1], summary, ["hcom_batchSendRecv__0"])
        assert not corroborated_pipeline(members, summary, ["hcom_allreduce__0"])
        target = next(alias for alias, group in schedule.items() if group["family"] == "pp")
        detail = rows[schedule[target]["members"][0]]["metadata"]["parallel_group_info"]["comm-" + target]
        detail["global_ranks"] = detail["global_ranks"][::-1]
        altered = resolve_topology(root / "profiling", rows, training, root)[1]
        assert altered["initialization"]["status"] == "unavailable"
        assert altered["roles"]["comm-" + target] == "unresolved"
        detail["global_ranks"] = detail["global_ranks"][::-1]
    partial = resolve_training(rows[:1], root)
    assert partial["summary"]["profiling_ranks"] == world
    rows[0]["metadata"]["parallel_group_info"]["world"]["global_ranks"] = [0]
    assert (
        resolve_topology(root / "profiling", rows[:1], partial, root)[1]["roles"]["world"] == "unresolved"
    )
    rows[0]["metadata"]["distributed_args"] = {"world_size": world + 1}
    conflict = resolve_training(rows, root)
    assert conflict["summary"]["profiling_ranks"] is None
    assert (
        resolve_topology(root / "profiling", rows, conflict, root)[1]["initialization"]["status"]
        == "unavailable"
    )
    rows[0]["metadata"].pop("distributed_args")
    log.write_text("\n".join(lines + ["  rampup_batch_size .... [8, 16, 64]"]))
    assert resolve_training(rows, root)["summary"]["MBN"] is None
    log.write_text("")
    unknown = resolve_training(rows, root)
    assert not any(unknown["summary"].values())
    assert set(resolve_topology(root / "profiling", rows, unknown, root)[1]["roles"].values()) == {
        "unresolved"
    }
    print("PASS synthetic", dimensions)


def check_explicit_mesh():
    """Verify explicit pipeline groups and stage assignments."""
    mesh = import_module("hyper_evidence").mesh
    observations = import_module("hyper_evidence").observations

    rows: list[dict] = []
    for rank in (0, 1):
        distributed = {"rank": rank, "world_size": 2, "pp_size": 2, "groups": {"pp": [1, 0]}}
        phases = [{"kind": kind, "explicit_micro": 1, "step": "2"} for kind in ("f", "b")]
        event = {
            "group_id": "pair",
            "name": "hcom_send__1" if rank else "hcom_receive__1",
            "args": {"rank_size": 2},
        }
        rows.append(
            {
                "rank": rank,
                "metadata": {"distributed_args": distributed},
                "events": [event],
                "steps": [{"step": "2", "absolute_start_us": "0", "duration_us": "10"}],
                "enrichment": {"phases": phases, "training_marks": []},
            }
        )
    result = mesh(rows)
    assert result["roles"]["pair"]["members"] == [1, 0] and result["stages"] == {"0": 1, "1": 0}
    observations(rows, result)
    assert result["profile"]["MBN"] == 1 and not result["external"]
    rows[0]["enrichment"]["phases"].pop()
    incomplete = mesh(rows)
    observations(rows, incomplete)
    assert "MBN" not in incomplete["profile"]
    assert not mesh(rows[:1])["roles"]
    rows[1]["metadata"]["distributed_args"]["groups"]["pp"].reverse()
    assert not mesh(rows)["roles"]
    print("PASS explicit mesh, ordered PP, incomplete ranks, conflicting metadata, unpaired phases")


def check_adapters():
    """Exercise framework detection and communication evidence."""
    arguments = import_module("framework_inputs").arguments
    detect = import_module("framework_inputs").detect
    classify_call = import_module("communication_rules").classify_call
    paired_calls = import_module("pp_flow").paired_calls
    phase_candidates = import_module("sequence_stacks").phase_candidates

    hyper = {"enrichment": {"frameworks": ["hyper-parallel"]}}
    xy = {"enrichment": {"frameworks": ["xy-runtime", "megatron"]}}
    assert detect([hyper], "auto")["selected"] == "hyper-parallel"
    assert detect([xy], "auto")["selected"] == "xy-train"
    assert detect([], "auto")["selected"] == "generic"
    for rows, choice in (([hyper, xy], "auto"), ([xy], "hyper-parallel")):
        try:
            detect(rows, choice)
        except ValueError:
            continue
        raise AssertionError("mixed/conflicting framework accepted")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        (root / "job.json").write_text('{"train":{"micro_batch_size":2}}')
        warnings: list[str] = []
        parsed = list(
            arguments(
                'CFG=job.json\nmsrun train.py --config "$CFG" --tensor-model-parallel-size=4'
                " --config ../job.json --config $(id)",
                root,
                warnings,
            )
        )
        assert parsed == [("MBS", 2, "launch_config"), ("TP", 4, "launch_argument")] and len(warnings) == 2
    event = {"domain": "EP", "name": "hcom_alltoall__1"}
    assert classify_call(event, ["moe/token_dispatcher.py(10)"], {})[0] == "EP 交换"
    assert classify_call(event, [], {})[0] == "用途未确认"
    assert classify_call(dict(event, domain="CP"), ["moe/token_dispatcher.py(10)"], {})[0] == "用途未确认"
    group = {"pipe": {"kind": "pp", "members": [3, 1, 2, 0]}}
    regions = []
    events = []
    for stage, rank in enumerate(group["pipe"]["members"]):
        regions.append(
            {
                "rank": rank,
                "stage": stage,
                "phase": "f",
                "micro": 1,
                "group_id": "pipe",
                "step": "0",
                "region_id": str(rank),
                "framework_start_us": "5",
                "framework_end_us": "7",
            }
        )
        for direction in ("send", "recv"):
            if (direction == "recv" and stage == 0) or (direction == "send" and stage == 3):
                continue
            call = {
                "name": direction + "_fwd",
                "start_us": "8" if direction == "send" else "2",
                "end_us": "9" if direction == "send" else "4",
            }
            events.append(
                {
                    "rank": rank,
                    "group_id": "pipe",
                    "step": "0",
                    "scheduler_call": call,
                    "name": "hcom_" + direction + "__1",
                    "args": {"data_type": "bf16", "count": 256},
                    "ordinal": rank,
                    "event_id": str(rank) + direction,
                }
            )
    report = {"events": events, "compute_regions": regions}
    assert len(list(paired_calls(report, group))) == 3
    regions[1]["micro"] = 2
    assert len(list(paired_calls(report, group))) == 1

    def sequence(phase):
        return {
            "phase": phase,
            "region_id": phase,
            "rows": [
                {"event_id": phase + str(index), "stack_id": "anchor", "token": [phase, index]}
                for index in range(6)
            ],
        }

    refs = [sequence("f"), sequence("b")]
    targets = sequence("f")["rows"]
    stacks = {"anchor": {"frames": ["forward"]}}
    assert len(phase_candidates(refs, targets, stacks, stacks)) == 6
    assert not phase_candidates(refs + [sequence("f")], targets, stacks, stacks)
    assert not phase_candidates(refs, targets, stacks, {"anchor": {"frames": ["other"]}})
    assert not phase_candidates(refs, [dict(row, stack_id=None) for row in targets], stacks, stacks)
    print("PASS adapters, bounded configuration, communication, PP4 pairs, unique phase anchors")


def check_device_windows():
    """Verify device windows and pipeline boundaries."""
    align_micro_windows = import_module("pp_flow").align_micro_windows
    device_windows = import_module("pp_flow").device_windows

    forward: dict = {
        "region_id": "forward",
        "rank": 8,
        "step": "0",
        "group_id": "pipe",
        "micro": 1,
        "phase": "f",
        "framework_start_us": "2",
        "framework_end_us": "6",
        "recorded_layers": [{"ordinal": 7}],
    }
    backward = {
        "region_id": "backward",
        "rank": 8,
        "step": "0",
        "group_id": "pipe",
        "micro": 1,
        "phase": "b",
        "framework_start_us": "6",
        "framework_end_us": "22",
    }
    regions = [forward, backward]
    kernels = [
        {
            "event_id": str(start),
            "kind": "compute",
            "step": "0",
            "start_us": str(start),
            "end_us": str(start + 1),
        }
        for start in [3, 9, 12, 15, 19, 21]
    ]
    transfers = [
        {
            "event_id": identity,
            "end_us": end,
            "transfers": [
                {
                    "direction": "recv",
                    "target_region_id": "forward",
                    "target_event_id": identity,
                    "compute_evidence": "paired",
                }
            ],
        }
        for identity, end in [("a", "8"), ("b", "11")]
    ]
    transfers.append(
        {
            "event_id": "send",
            "start_us": "20",
            "transfers": [
                {
                    "direction": "send",
                    "source_region_id": "backward",
                    "source_event_id": "send",
                    "compute_evidence": "paired",
                }
            ],
        }
    )
    data = {
        "events": kernels,
        "launches": {
            "12": {"source_us": "3", "scope_ordinals": [7]},
            "15": {"source_us": "7", "scope_ordinals": []},
        },
    }
    report = {"events": transfers, "compute_regions": regions}
    align_micro_windows(report, device_windows(regions, data))
    assert (forward["display_start_us"], forward["display_end_us"], backward["display_start_us"]) == (
        "12",
        "13",
        "15",
    )
    assert forward["recorded_layers"][0]["device_start_us"] == "12"
    forward["framework_end_us"] = "14"
    align_micro_windows(report, device_windows(regions, {"events": kernels}))
    assert forward["display_start_us"] == "12" and backward["display_end_us"] == "20"
    transfers[1]["end_us"] = "14"
    align_micro_windows(report, device_windows(regions, {"events": kernels}))
    assert not forward["displayable"]
    print("PASS multiple receives, delayed dispatch, constrained fallback, missing device window")


def verify_report(root):
    """Cross-check topology metadata in a generated report."""

    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    assert not check_consistency(root)
    assert read("overview/validation.json")["passed"] and read("parallel/validation.json")["passed"]
    audit = read("parallel/domains/audit.json")
    assert not audit["overrides"] and not read("overview/configuration.json")["communication_group_roles"]
    assert not audit["assigned_event_counts"].get("unresolved")
    pp = read("parallel/report.json")
    summary = pp["training_configuration"]["summary"]
    assert all(summary.values())
    stages = read("parallel/domains/TP/report.json")["rank_stages"]
    assert set(stages.values()) == set(range(summary["PP"]))
    assert len(stages) == summary["profiling_ranks"]
    assert {region["micro"] for region in pp["compute_regions"]} == set(range(1, summary["MBN"] + 1))
    regions = {region["region_id"]: region for region in pp["compute_regions"]}
    for event in pp["events"]:
        for edge in event.get("transfers", []):
            if not edge.get("compute_evidence"):
                continue
            if edge["direction"] == "recv":
                target = regions[edge["target_region_id"]]
                assert target["displayable"] and float(target["display_start_us"]) >= float(event["end_us"])
            else:
                source = regions[edge["source_region_id"]]
                assert source["displayable"] and float(source["display_end_us"]) <= float(event["start_us"])
    assert read("parallel/domains/initialization_evidence.json")["status"] == "verified"
    assert sum(audit["assigned_event_counts"].values()) == len(audit["events"])
    print(
        "PASS",
        root.name,
        "stages",
        dict(Counter(stages.values())),
        "events",
        len(audit["events"]),
        pp["flow_stats"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "outputs", nargs="*", type=Path, help="Full, all-stage MindSpeed regression outputs"
    )
    args = parser.parse_args()
    check_explicit_mesh()
    check_adapters()
    check_device_windows()
    for config in [
        {"TP": 2, "CP": 1, "EP": 1, "DP": 2, "PP": 1},
        {"TP": 1, "CP": 2, "EP": 2, "DP": 2, "PP": 2},
        {"TP": 2, "CP": 1, "EP": 2, "DP": 2, "PP": 4},
    ]:
        with tempfile.TemporaryDirectory() as folder:
            exercise(Path(folder), config)
    for output in args.outputs:
        verify_report(output)
