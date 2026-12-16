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
"""Map verified PP payloads to micro compute blocks and forward/backward paths.

Host scheduling can enter the next forward call before the preceding payload is
sent. Source attribution therefore uses a completed framework phase at the real
payload launch, plus the receiving operator's enclosing phase on its own rank.
"""

from bisect import bisect_left
from collections import defaultdict
from decimal import Decimal
import re

D = Decimal
EPS = D(".001")


def _select_call_endpoint(report, event, call, direction, phase, peer, stage, sequence, args, pairs):
    """Select call endpoint."""
    scopes = [
        region
        for region in report["compute_regions"]
        if region["group_id"] == event["group_id"]
        and region["rank"] == event["rank"]
        and region["phase"] == phase
        and region["step"] == event["step"]
        and region.get("micro") is not None
    ]
    if direction == "send":
        candidates = [region for region in scopes if D(region["framework_end_us"]) <= D(call["start_us"])]
        region = max(candidates, key=lambda item: D(item["framework_end_us"])) if candidates else None
    else:
        candidates = [region for region in scopes if D(region["framework_start_us"]) >= D(call["end_us"])]
        region = min(candidates, key=lambda item: D(item["framework_start_us"])) if candidates else None
    if region:
        pairs[
            event["group_id"],
            event["step"],
            min(stage, peer),
            phase,
            sequence,
            args["data_type"],
            args["count"],
        ].append((direction, event, region))


def _index_paired_calls(report, groups, pairs):
    """Index paired calls."""
    for event in report["events"]:
        call = event.get("scheduler_call")
        group = groups[event["group_id"]]
        if not call or group["kind"] != "pp" or event["rank"] not in group["members"]:
            continue
        operation, sequence = event["name"].lower().split("__")
        args = event["args"]
        if not args.get("data_type") or not str(args.get("count", "")).isdigit():
            continue
        direction = "send" if operation.endswith("_send") else "recv"
        stage = group["members"].index(event["rank"])
        phase = "f" if call["name"].endswith("_fwd") else "b"
        if not call["name"].endswith(direction + "_" + phase + "wd"):
            continue
        peer = stage + (1 if (direction == "send") == (phase == "f") else -1)
        if not 0 <= peer < len(group["members"]):
            continue
        _select_call_endpoint(report, event, call, direction, phase, peer, stage, sequence, args, pairs)


def _adjacent_region(direction, regions, parent, origin):
    """Adjacent region."""
    if direction == "send":
        region = max(
            (item for item in regions if D(item["framework_end_us"]) <= D(parent["begin"]) - origin),
            key=lambda item: D(item["framework_end_us"]),
            default=None,
        )
    else:
        following = [item for item in regions if D(item["framework_start_us"]) >= D(parent["end"]) - origin]
        region = min(following, key=lambda item: D(item["framework_start_us"])) if following else None
    return region


def _pair_batch_endpoints(parent, event, rank, step, stage, members, report, origin, args, pairs, call):
    """Pair batch endpoints."""
    for direction, phase in re.findall(r"(send|recv)_(f|b)", parent["name"].split(":")[-1]):
        peer = stage + (1 if (direction == "send") == (phase == "f") else -1)
        if not 0 <= peer < len(members):
            continue
        regions = [
            region
            for region in report["compute_regions"]
            if region["rank"] == rank
            and region["group_id"] == event["group_id"]
            and region["step"] == step
            and region["phase"] == phase
            and region.get("micro") is not None
        ]
        region = _adjacent_region(direction, regions, parent, origin)
        if region:
            key = (
                event["group_id"],
                step,
                event["name"],
                min(stage, peer),
                phase,
                args["data_type"],
                args["count"],
            )
            pairs[key].append((direction, event, region, call["ordinal"]))


def _match_batch_calls(calls, events, scopes, rank, step, stage, members, report, origin, pairs):
    """Match batch calls."""
    for call, event in zip(calls, events):
        parents = [
            scope
            for scope in scopes
            if scope["pid"] == call["pid"]
            and scope["tid"] == call["tid"]
            and D(scope["begin"]) <= D(call["begin"]) < D(call["end"]) <= D(scope["end"])
        ]
        if len(parents) != 1:
            continue
        args = event["args"]
        if not args.get("data_type") or not str(args.get("count", "")).isdigit():
            continue
        parent = parents[0]
        _pair_batch_endpoints(parent, event, rank, step, stage, members, report, origin, args, pairs, call)


def _index_batch_events(by_rank, raw, groups, report, origin, pairs):
    """Index batch events."""
    for (rank, step), events in by_rank.items():
        if step not in raw[rank].get("noninterleaved_steps", []):
            continue
        if len({event["group_id"] for event in events}) != 1:
            continue
        group = groups[events[0]["group_id"]]
        members = group["members"]
        stage = members.index(rank)
        bounds = report["steps"][step]
        marks = [
            mark
            for mark in raw[rank]["training_marks"]
            if D(bounds["start_us"]) <= D(mark["begin"]) - origin < D(bounds["end_us"])
        ]
        calls = sorted(
            (mark for mark in marks if mark["name"].endswith(":batch_isend_irecv")),
            key=lambda mark: D(mark["begin"]),
        )
        scopes = [mark for mark in marks if "/p2p_communication.py(" in mark["name"]]
        events = sorted(events, key=lambda item: D(item["absolute_start_us"]))
        if not calls or len(calls) != len(events):
            continue
        sequences = [event["name"].split("__")[-1].split("_") for event in events]
        if not all(len(parts) == 3 and parts[1].isdigit() for parts in sequences):
            continue
        if [int(parts[1]) for parts in sequences] != list(
            range(int(sequences[0][1]), int(sequences[0][1]) + len(calls))
        ):
            continue
        _match_batch_calls(calls, events, scopes, rank, step, stage, members, report, origin, pairs)


def _missing_window(dispatched, identity, inbound, outbound):
    """Missing window."""
    return not inbound[identity] and (not outbound[identity]) and (not dispatched)


def _ambiguous_source(attributed, raw, source_ids):
    """Ambiguous source."""
    return len(source_ids) != 1 or attributed != len(raw)


def _ambiguous_target(paired, targets):
    """Ambiguous target."""
    return len(targets) != 1 or len(paired) != 1


def device_windows(regions, data):
    """Index measured device endpoints by dispatch source, never by host overlap alone."""

    kernels = defaultdict(list)
    dispatched = defaultdict(list)
    for event in data["events"]:
        if event["kind"] != "compute":
            continue
        interval = D(event["start_us"]), D(event["end_us"]), event["event_id"]
        kernels[event["step"]].append(interval)
        launch = data.get("launches", {}).get(event["event_id"])
        if launch and launch.get("source_us") is not None:
            dispatched[event["step"]].append((D(launch["source_us"]), interval, launch["scope_ordinals"]))
    for intervals in kernels.values():
        intervals.sort()
    for items in dispatched.values():
        items.sort()
    result = {}
    for region in regions:
        if region.get("micro") is None:
            continue
        step = region["step"]
        first, last = D(region["framework_start_us"]), D(region["framework_end_us"])
        items = dispatched[step]
        selected = items[bisect_left(items, (first,)) : bisect_left(items, (last,))]
        scopes = defaultdict(list)
        for _, interval, ordinals in selected:
            for ordinal in ordinals:
                scopes[ordinal].append(interval)
        for layer in region.get("recorded_layers", []):
            hits = sorted(scopes.get(layer["ordinal"], []))
            if hits:
                layer.update(
                    device_start_us=str(hits[0][0]),
                    device_end_us=str(max(hit[1] for hit in hits)),
                    event_ids=[hit[2] for hit in hits],
                )
        result[region["region_id"]] = (sorted(item[1] for item in selected), kernels[step])
    return result


def align_micro_windows(report, windows):
    """Use the local end of every verified input and the first local output as fences."""

    inbound: dict[str, list[dict]] = defaultdict(list)
    outbound: dict[str, list[dict]] = defaultdict(list)
    for event in report["events"]:
        for edge in event.get("transfers", []):
            if not edge.get("compute_evidence"):
                continue
            receive = edge["direction"] == "recv"
            side = "target" if receive else "source"
            if edge.get(side + "_event_id") != event["event_id"]:
                continue
            lookup = inbound if receive else outbound
            lookup[edge[side + "_region_id"]].append(event)
    previous: dict[tuple, Decimal] = {}
    for region in sorted(report["compute_regions"], key=lambda row: D(row["framework_start_us"])):
        identity = region["region_id"]
        if identity not in windows:
            continue
        dispatched, kernels = windows[identity]
        if _missing_window(dispatched, identity, inbound, outbound):
            continue
        key = region["group_id"], region["rank"], region["step"]
        lower = max(
            [previous.get(key, D("-Infinity")), *(D(event["end_us"]) for event in inbound[identity])]
        )
        upper = min((D(event["start_us"]) for event in outbound[identity]), default=D("Infinity"))
        if dispatched:
            candidates = dispatched
            basis = "同卡下发时刻落在本微批内，按 torch_to_npu 关联的设备计算首尾显示"
        else:
            lower = max(lower, D(region["framework_start_us"]))
            upper = min(upper, D(region["framework_end_us"]))
            candidates = kernels[bisect_left(kernels, (lower,)) : bisect_left(kernels, (upper,))]
            basis = "缺少完整下发链，按框架区间和 PP 收发约束内的主流设备计算首尾显示，非逐算子因果归属"
        hits = [item for item in candidates if lower <= item[0] < item[1] <= upper]
        region["receive_event_ids"] = [event["event_id"] for event in inbound[identity]]
        region["send_event_ids"] = [event["event_id"] for event in outbound[identity]]
        region["displayable"] = bool(hits)
        if not hits:
            region["display_basis"] = "收发约束内无可验证的设备区间，不绘制微批"
            continue
        start = hits[0]
        end = max(hits, key=lambda item: item[1])
        previous[key] = end[1]
        region.update(
            display_start_us=str(start[0]),
            display_end_us=str(end[1]),
            display_event_ids=[start[2], end[2]],
            display_basis=basis,
            display_evidence="dispatch" if dispatched else "bounded_compute",
        )


def scheduler_witnesses(report, rank, data):
    """Attach scheduling witnesses to pipeline events."""
    for event in report["events"]:
        if event["rank"] != rank or not re.fullmatch(
            r"(?:hcom|hccl)_(?:send|receive)__\d+_\d+_\d+", event["name"], re.I
        ):
            continue
        association = data["associations"].get(event["event_id"], {})
        frames = [data["witnesses"][str(ordinal)] for ordinal in association.get("python_ordinals", [])]
        calls = [
            frame
            for frame in frames
            if re.search(
                r"hyper_parallel/core/pipeline_parallel/scheduler\.py\(\d+\): (?:send|recv)_(?:fwd|bwd)$",
                frame["name"].replace("\\", "/"),
            )
        ]
        if len(calls) == 1:
            event["scheduler_call"] = calls[0]


def paired_calls(report, groups):
    """Match complementary pipeline calls by stage."""
    pairs = defaultdict(list)
    _index_paired_calls(report, groups, pairs)
    for pair in pairs.values():
        if len(pair) != 2 or {item[0] for item in pair} != {"send", "recv"}:
            continue
        (_, recv, target), (_, send, source) = sorted(pair, key=lambda item: item[0])
        if (
            source["rank"] == target["rank"]
            or source["micro"] != target["micro"]
            or source["phase"] != target["phase"]
        ):
            continue
        reason = "两端同组同序号 Send/Receive、类型与元素数一致，异步调用链对应调度器收发，前后相邻同向显式微批编号相同"
        proof = {
            "source_region_id": source["region_id"],
            "target_region_id": target["region_id"],
            "phase": source["phase"],
            "source_event_id": send["event_id"],
            "target_event_id": recv["event_id"],
            "evidence": reason,
        }
        for event, direction, peer in ((send, "send", target), (recv, "recv", source)):
            event["transfers"] = [
                dict(
                    proof,
                    direction=direction,
                    peer_rank=peer["rank"],
                    peer_stage=peer["stage"],
                    source_rank=source["rank"],
                    micro=source["micro"],
                    compute_evidence=reason,
                    task_count=1,
                    source_ordinals=[send["ordinal"]],
                    raw_peer_fields=[],
                    matched_waits=[],
                    payload_bytes=None,
                )
            ]
        yield proof


def batch_pairs(report, groups, ranks):
    """Match batched transfers between pipeline stages."""
    origin = D(report["time_origin_us"])
    by_rank = defaultdict(list)
    for event in report["events"]:
        if "batchsendrecv__" in event["name"].lower() and groups[event["group_id"]]["kind"] == "pp":
            by_rank[event["rank"], event["step"]].append(event)
    raw = {row["rank"]: row["enrichment"] for row in ranks}
    pairs = defaultdict(list)
    _index_batch_events(by_rank, raw, groups, report, origin, pairs)
    for entries in pairs.values():
        if len(entries) != 2 or {entry[0] for entry in entries} != {"send", "recv"}:
            continue
        (_, recv, target, receive_call), (_, send, source, send_call) = sorted(
            entries, key=lambda entry: entry[0]
        )
        if source["micro"] != target["micro"] or source["rank"] == target["rank"]:
            continue
        reason = (
            "非交错 PP 两端批量调用与设备序号一一对应；嵌套收发方向、相邻 Stage、微批、类型和元素数吻合"
        )
        proof = {
            "source_region_id": source["region_id"],
            "target_region_id": target["region_id"],
            "phase": source["phase"],
            "source_event_id": send["event_id"],
            "target_event_id": recv["event_id"],
            "evidence": reason,
        }
        for event, direction, peer in ((send, "send", target), (recv, "recv", source)):
            event["transfers"] = [
                edge
                for edge in event["transfers"]
                if (edge["direction"], edge["peer_rank"]) != (direction, peer["rank"])
            ]
            event["transfers"].append(
                dict(
                    proof,
                    direction=direction,
                    peer_rank=peer["rank"],
                    peer_stage=peer["stage"],
                    source_rank=source["rank"],
                    micro=source["micro"],
                    compute_evidence=reason,
                    task_count=1,
                    source_ordinals=[send_call],
                    receive_call=receive_call,
                    raw_peer_fields=[],
                    matched_waits=[],
                    payload_bytes=None,
                )
            )
        yield proof


def _outside_receive_window(recv, target):
    """Outside receive window."""
    return not (
        D(target["framework_start_us"]) - EPS <= D(recv["start_us"])
        and D(recv["end_us"]) <= D(target["framework_end_us"]) + EPS
        and (D(recv["end_us"]) <= D(target["display_start_us"]) + EPS)
    )


def _outside_group(event, group):
    """Outside group."""
    return group["kind"] != "pp" or event["rank"] not in group["members"]


def _unpaired_transfer(edge, members):
    """Unpaired transfer."""
    return edge["direction"] != "send" or edge["peer_rank"] not in members


def enrich_micro_flows(report, ranks):
    """Connect microbatch phases across pipeline stages."""
    origin = D(report["time_origin_us"])
    regions = report.get("compute_regions", [])
    groups = {g["group_id"]: g for g in report["groups"]}

    def _index_tasks():
        tasks = {
            r["rank"]: {t["source_ordinal"]: t for t in r.get("enrichment", {}).get("protocol_tasks", [])}
            for r in ranks
        }
        return tasks

    tasks = _index_tasks()
    index = defaultdict(list)
    receivers = defaultdict(list)
    proofs = {}
    warnings = []
    for r in regions:
        index[(r["group_id"], r["step"], r["rank"], r["phase"], r["micro"])].append(r)

    def _add_edges():
        nonlocal edge
        for edge in event.get("transfers", []):
            for field in [
                "source_region_id",
                "target_region_id",
                "target_event_id",
                "micro",
                "phase",
                "compute_evidence",
            ]:
                edge.pop(field, None)
            if edge["direction"] == "recv":
                endpoint = (
                    edge["source_event_id"],
                    edge["source_rank"],
                    event["rank"],
                    tuple(sorted(edge["source_ordinals"])),
                )
                receivers[endpoint].append((event, edge))

    for event in report["events"]:
        _add_edges()

    def _attribute_launch():
        nonlocal attributed
        launch = D(t["start_us"]) - origin
        candidates = [
            r
            for r in regions
            if r["group_id"] == event["group_id"]
            and r["step"] == event["step"]
            and r["rank"] == event["rank"]
            and r["phase"] == phase
            and D(r["framework_end_us"]) <= launch + EPS
        ]
        if candidates:
            latest = max(D(r["framework_end_us"]) for r in candidates)
            latest_regions = [r for r in candidates if D(r["framework_end_us"]) == latest]
            if len(latest_regions) == 1:
                source_ids.add(latest_regions[0]["region_id"])
                attributed += 1

    def _match_transfers():
        source = next(r for r in regions if r["region_id"] in source_ids)
        targets = index[(event["group_id"], event["step"], edge["peer_rank"], phase, source["micro"])]
        receive_key = (
            event["event_id"],
            event["rank"],
            edge["peer_rank"],
            tuple(sorted(edge["source_ordinals"])),
        )
        paired = receivers[receive_key]
        return paired, source, targets

    for event in report["events"]:
        group = groups[event["group_id"]]
        if _outside_group(event, group):
            continue
        members = group["members"]
        stage = members.index(event["rank"])
        for edge in event.get("transfers", []):
            if _unpaired_transfer(edge, members):
                continue
            target_stage = members.index(edge["peer_rank"])
            if abs(stage - target_stage) != 1:
                continue
            phase = "f" if target_stage > stage else "b"
            raw = [tasks.get(event["rank"], {}).get(i) for i in edge["source_ordinals"]]
            if not raw:
                continue
            source_ids = set()
            attributed = 0
            for t in raw:
                if t is None:
                    break
                _attribute_launch()
            if _ambiguous_source(attributed, raw, source_ids):
                continue
            paired, source, targets = _match_transfers()
            if _ambiguous_target(paired, targets):
                continue
            target = targets[0]
            recv, recv_edge = paired[0]
            # All comparisons here are within the receiver rank's own clock.
            if _outside_receive_window(recv, target):
                warnings.append(event["event_id"] + " 的接收算子不属于对应micro阶段，未补计算连线")
                continue
            metadata = {
                "source_region_id": source["region_id"],
                "target_region_id": target["region_id"],
                "target_event_id": recv["event_id"],
                "micro": source["micro"],
                "phase": phase,
                "compute_evidence": "已核对载荷/接收协议 + 载荷下发前已完成的源阶段 + 接收算子所在目标micro阶段",
            }
            edge.update(metadata)
            recv_edge.update(metadata)
            proofs[(source["region_id"], target["region_id"])] = {
                "source_region_id": source["region_id"],
                "target_region_id": target["region_id"],
                "phase": phase,
                "source_event_id": event["event_id"],
                "target_event_id": recv["event_id"],
                "evidence": metadata["compute_evidence"],
            }
    for proof in paired_calls(report, groups):
        key = proof["source_region_id"], proof["target_region_id"]
        proofs.setdefault(key, proof)
    for proof in batch_pairs(report, groups, ranks):
        proofs.setdefault((proof["source_region_id"], proof["target_region_id"]), proof)
    flows = []

    def _collect_stages():
        nonlocal group, members, phase, source, target
        for group in report["groups"]:
            if group["kind"] != "pp":
                continue
            group_regions = [r for r in regions if r["group_id"] == group["group_id"]]
            scopes = sorted({(r["step"], r["micro"]) for r in group_regions})
            for step, micro in scopes:
                ordered = []
                missing = []
                for phase, members in [("f", group["members"]), ("b", list(reversed(group["members"])))]:
                    for rank in members:
                        matches = index[(group["group_id"], step, rank, phase, micro)]
                        if len(matches) == 1:
                            ordered.append(matches[0])
                        else:
                            missing.append({"rank": rank, "phase": phase})
                edges = []
                for source, target in zip(ordered, ordered[1:]):
                    proof = proofs.get((source["region_id"], target["region_id"]))
                    if proof:
                        edges.append(proof)
                    elif (
                        source["rank"] == target["rank"] == group["members"][-1]
                        and source["phase"] == "f"
                        and target["phase"] == "b"
                        and D(source["framework_end_us"]) <= D(target["framework_start_us"]) + EPS
                    ):
                        edges.append(
                            {
                                "source_region_id": source["region_id"],
                                "target_region_id": target["region_id"],
                                "phase": "turnaround",
                                "evidence": "末级同micro前向完成后进入反向",
                            }
                        )
                expected = 2 * len(group["members"])
                flows.append(
                    {
                        "flow_id": f"{group['group_id']}:{step}:micro:{micro}",
                        "group_id": group["group_id"],
                        "step": step,
                        "micro": micro,
                        "nodes": [r["region_id"] for r in ordered],
                        "edges": edges,
                        "complete": not missing and len(ordered) == expected and len(edges) == expected - 1,
                        "missing_nodes": missing,
                    }
                )

    _collect_stages()
    report["micro_flows"] = flows
    report["flow_warnings"] = sorted(set(warnings))

    def _summarize_flows():
        report["flow_stats"] = {
            "micro_flows": len(flows),
            "complete_micro_flows": sum(f["complete"] for f in flows),
            "compute_links": sum(len(f["edges"]) for f in flows),
            "transfers_with_compute_blocks": sum(
                "source_region_id" in t for e in report["events"] for t in e.get("transfers", [])
            ),
        }

    _summarize_flows()
