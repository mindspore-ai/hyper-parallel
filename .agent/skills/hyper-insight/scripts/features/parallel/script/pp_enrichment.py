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
"""Evidence-based peer directions and micro forward/backward compute overlays.

Raw compute evidence is intersected with framework phases and excludes the
selected group communication. Each phase also has one contiguous display block
for the lightweight scheduling diagram. Micro order is inferred only for noninterleaved balanced steps.
"""

from bisect import bisect_left, bisect_right
import os
from collections import defaultdict
from decimal import Decimal, InvalidOperation
import re

D = Decimal
GROUP = re.compile(r"^(?:\d+:)?Group (.+) Communication$")
PHASE = re.compile(r"(?:^|/)pipeline_parallel/schedules\.py\(\d+\):\s*(forward_step|backward_step)$")
BATCH_CALL = re.compile(
    r"(?:^|/)(?:pipeline_parallel/p2p_communication\.py\(\d+\):\s*"
    r"(?:send_forward(?:_recv_backward)?|send_backward(?:_recv_forward)?|recv_forward|recv_backward)"
    r"|distributed\.py\(\d+\):\s*batch_isend_irecv)$"
)
PROFILE_PHASE = {"hy106.phase.fwd": "f", "hy106.phase.bwd": "b"}
MICRO_PHASE = re.compile(
    r"(?:[\w.-]+\.)?(forward|backward|fwd|bwd)[.:_](?:micro(?:batch)?[._:]?)?(\d+)$", re.I
)
TRAINING_MARK = re.compile(
    r"(?:[\w.-]+\.)?(?:step\.\d+|optimizer|layer\.\d+|[FR]\.micro\.\d+)|Optimizer\.step#\w+\.step"
    r"|(?:.*[/\\])?checkpoint\.py\(\d+\):\s*(?:unpack_hook|recompute_fn)"
)
INVALID_RANK = 2**32 - 1
COLLECTIVE = re.compile(
    r"(?:allreduce|allgather|reducescatter|alltoall|broadcast|barrier|gather|scatter)$", re.I
)


def _index_transfers(report, receiver_waits, accelerated):
    """Index transfers."""
    indexes = {}
    wait_index = defaultdict(list)
    if accelerated:
        grouped = defaultdict(list)
        for event in report["events"]:
            grouped[event["group_id"], event["rank"], event["pid"]].append(event)
        for key, values in grouped.items():
            values.sort(key=lambda item: D(item["absolute_start_us"]))
            starts = []
            ends = []
            for event in values:
                starts.append(D(event["absolute_start_us"]))
                finish = starts[-1] + D(event["duration_us"]) + D(".001")
                ends.append(max(ends[-1], finish) if ends else finish)
            indexes[key] = starts, ends, values
        for rank, waits in receiver_waits.items():
            for wait in waits:
                wait_index[rank, wait["group_id"], wait["receive_bytes"]].append(wait)
    return indexes, wait_index


def _wrappers_duplicate_calls(calls, wrappers):
    """Wrappers duplicate calls."""
    return (
        wrappers
        and calls
        and all(
            (
                any(
                    (
                        wrapper["kind"] == call["kind"]
                        and D(wrapper["absolute_start_us"]) <= D(call["absolute_start_us"])
                        and (
                            D(call["absolute_start_us"]) + D(call["duration_us"])
                            <= D(wrapper["absolute_start_us"]) + D(wrapper["duration_us"])
                        )
                        for call in calls
                    )
                )
                for wrapper in wrappers
            )
        )
    )


def _is_xy_runtime_frame(name):
    """Is xy runtime frame."""
    return "msadapter/" in name or "mindspeed_llm/" in name


def _discard_unnumbered_overlaps(local, numbered, phases):
    """Discard unnumbered overlaps."""
    for call in local:
        if call in numbered:
            continue
        adjacent = [
            item
            for item in numbered
            if item["kind"] == call["kind"]
            and max(D(item["absolute_start_us"]), D(call["absolute_start_us"]))
            < min(
                D(item["absolute_start_us"]) + D(item["duration_us"]),
                D(call["absolute_start_us"]) + D(call["duration_us"]),
            )
        ]
        if len(adjacent) == 1:
            phases.remove(call)


def _identify_microbatch(event, numbered, profile_phase, phase):
    """Identify microbatch."""
    args = event.get("args") or {}
    micro = None
    for key, value in args.items():
        if re.sub("[^a-z0-9]", "", str(key).lower()) in {
            "microbatchid",
            "microbatch",
            "microbatchindex",
            "microid",
        }:
            try:
                micro = int(value)
            except (ValueError, TypeError):
                pass
    if numbered:
        micro = int(numbered[2])
        kind = numbered[1][0].lower()
    else:
        kind = profile_phase or ("f" if phase.group(1) == "forward_step" else "b")
    return micro, kind


def _record_training_mark(self, event, name, ordinal, pid, tid, observed):
    """Record training mark."""
    span = _time(event)
    if span:
        self.training_marks.append(
            {
                "name": name,
                "ordinal": ordinal,
                "pid": pid,
                "tid": tid,
                "begin": str(span[0]),
                "end": str(span[1]),
                "category": "PythonObserved" if observed else event["cat"],
            }
        )


def _is_native_pipeline_op(source_op, cache, rank):
    """Is native pipeline op."""
    return source_op.get("op_type", "").lower() in (
        "hcom_receive",
        "hccl_receive",
        "hcom_send",
        "hccl_send",
    ) and "hyper-parallel" in cache[rank].get("frameworks", [])


def _record_forward_layers(regions, raw, origin, begin, end):
    """Record forward layers."""
    regions[-1]["recorded_layers"] = [
        {
            "number": int(mark["name"].split(".")[-1]),
            "start_us": str(D(mark["begin"]) - origin),
            "end_us": str(D(mark["end"]) - origin),
            "ordinal": mark["ordinal"],
        }
        for mark in raw.get("training_marks", [])
        if re.search(r"(?:^|\.)layer\.\d+$", mark["name"])
        and ".teacher." not in mark["name"]
        and begin <= D(mark["begin"]) < D(mark["end"]) <= end
    ]


def _remove_duplicate_markers(phases):
    """Remove duplicate markers."""
    for step in {item["step"] for item in phases}:
        local = [item for item in phases if item["step"] == step]
        numbered = [item for item in local if MICRO_PHASE.fullmatch(item["source_name"])]
        if numbered:
            _discard_unnumbered_overlaps(local, numbered, phases)
            continue
        wrappers = [item for item in local if item["source_name"] in PROFILE_PHASE]
        calls = [item for item in local if PHASE.search(item["source_name"])]
        if _wrappers_duplicate_calls(calls, wrappers):
            phases = [item for item in phases if item not in wrappers]


def _is_megatron_batch(raw, source_op, task):
    """Is megatron batch."""
    return (
        "batchsendrecv" in source_op.get("op_type", "").lower()
        and task.get("link_type") == "HCCS_SW"
        and ("megatron" in raw.get("frameworks", []))
    )


def _is_matching_receive(peer, task):
    """Is matching receive."""
    return peer["direction"] != "send" or not task["name"].lower().startswith("rdma")


def _skip_pipeline_group(group, members, rank):
    """Skip pipeline group."""
    return group["kind"] != "pp" or rank not in members


def _is_training_mark(event, name, observed):
    """Is training mark."""
    return (observed or event.get("cat") in ("cpu_op", "python_function")) and (
        TRAINING_MARK.fullmatch(name) or BATCH_CALL.search(name)
    )


def _is_phase_marker(numbered, phase, profile_phase):
    """Is phase marker."""
    return phase or profile_phase or numbered


def merge(ranges):
    result = []
    for begin, end in sorted((D(str(a)), D(str(b))) for a, b in ranges):
        if end <= begin:
            continue
        if result and begin <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([begin, end])
    return result


def intersection(ranges, begin, end):
    return [[max(a, begin), min(b, end)] for a, b in ranges if b > begin and a < end]


def subtract(ranges, excluded):
    """Remove covered intervals from a source interval."""
    result = []
    for begin, end in ranges:
        cursor = begin
        for left, right in excluded:
            if right <= cursor:
                continue
            if left >= end:
                break
            if left > cursor:
                result.append([cursor, min(left, end)])
            cursor = max(cursor, right)
            if cursor >= end:
                break
        if cursor < end:
            result.append([cursor, end])
    return result


def step_for(begin, steps):
    hits = {
        s["step"]
        for s in steps
        if D(s["absolute_start_us"]) <= begin < D(s["absolute_start_us"]) + D(s["duration_us"])
    }
    return next(iter(hits)) if len(hits) == 1 else "unassigned"


def _time(event):
    try:
        begin = D(str(event["ts"]))
        duration = D(str(event["dur"]))
        if not begin.is_finite() or not duration.is_finite() or begin < 0 or duration < 0:
            return None
        return begin, begin + duration
    except (KeyError, InvalidOperation, ValueError):
        return None


class Collector:
    """Accumulate pipeline transfer evidence from trace events."""

    def __init__(self):
        self.processes = {}
        self.threads = {}
        self.sort_order = {}
        self.order = {}
        self.phase_candidates = []
        self.scheduler = []
        self.compute = []
        self.tasks = []
        self.protocol_tasks = []
        self.training_marks = []
        self.frameworks = set()

    def feed(self, event, ordinal):
        """Consume a trace event and update the rank indexes."""
        ph = event.get("ph")
        name = str(event.get("name", ""))
        pid = str(event.get("pid", ""))
        tid = str(event.get("tid", ""))

        def _record_process():
            if name == "process_name":
                self.processes[pid] = str(args.get("name", "")).lower()
            elif name == "thread_name":
                self.threads[(pid, tid)] = str(args.get("name", ""))
                self.order[(pid, tid)] = ordinal
            elif name == "thread_sort_index":
                try:
                    self.sort_order[(pid, tid)] = int(args["sort_index"])
                except (KeyError, TypeError, ValueError):
                    pass

        if ph == "M":
            args = event.get("args") or {}
            _record_process()
            return
        if ph != "X":
            return
        observed = name.startswith("Python::PythonObserved::")
        if observed:
            name = name.removeprefix("Python::PythonObserved::")
        if "hyper_parallel/core/" in name:
            self.frameworks.add("hyper-parallel")
        if _is_xy_runtime_frame(name):
            self.frameworks.add("xy-runtime")
        if "pipeline_parallel/schedules.py" in name:
            self.frameworks.add("megatron")
        phase = PHASE.search(name)
        profile_phase = PROFILE_PHASE.get(name) if observed or event.get("cat") == "cpu_op" else None
        numbered = MICRO_PHASE.fullmatch(name) if observed or event.get("cat") == "cpu_op" else None
        if _is_training_mark(event, name, observed):
            _record_training_mark(self, event, name, ordinal, pid, tid, observed)
        if _is_phase_marker(numbered, phase, profile_phase):
            span = _time(event)
            if span:
                micro, kind = _identify_microbatch(event, numbered, profile_phase, phase)
                self.phase_candidates.append(
                    {
                        "kind": kind,
                        "absolute_start_us": str(span[0]),
                        "duration_us": str(span[1] - span[0]),
                        "source_name": name,
                        "source_ordinal": ordinal,
                        "explicit_micro": micro,
                    }
                )
        elif "forward_backward_pipelining_without_interleaving" in name:
            span = _time(event)
            if span:
                self.scheduler.append(span)
        elif name == "Computing":
            span = _time(event)
            if span:
                self.compute.append((pid, span))
        args = event.get("args")

        def _match_span():
            nonlocal span
            if not args:
                return
            # Most CPU records have no peer fields; avoid normalizing every large args map.
            if not any("rank" in str(key).lower() for key in args):
                return
            values = {re.sub("[^a-z0-9]", "", str(k).lower()): v for k, v in args.items()}
            src = values.get("srcrank", values.get("sourcerank"))
            dst = values.get("dstrank", values.get("destinationrank"))
            size = values.get("sizebyte", values.get("transitsize", values.get("size", 0)))
            try:
                src = int(src)
                dst = int(dst)
                size = int(size)
            except (TypeError, ValueError, OverflowError):
                return
            span = _time(event)
            if span:
                task = {
                    "pid": pid,
                    "tid": tid,
                    "start_us": str(span[0]),
                    "end_us": str(span[1]),
                    "src_rank": src,
                    "dst_rank": dst,
                    "bytes": size,
                    "name": name,
                    "source_ordinal": ordinal,
                    "transport_type": str(values.get("transporttype", "")),
                    "rdma_type": str(values.get("rdmatype", "")),
                    "link_type": str(values.get("linktype", "")),
                }
                self.protocol_tasks.append(task)
                if size > 0 and 0 <= src < INVALID_RANK and 0 <= dst < INVALID_RANK and src != dst:
                    self.tasks.append(task)

        _match_span()

    def finish(self, steps, allowed_groups):
        """Finalize the collected records for downstream analysis."""
        planes = {}

        def _collect_tracks():
            for pid in set(p for p, _ in self.threads):
                if self.processes.get(pid) not in {"communication", "hccl"}:
                    continue
                entries = [(key, name) for key, name in self.threads.items() if key[0] == pid]
                entries.sort(
                    key=lambda pair: self.sort_order.get(
                        pair[0],
                        int(pair[0][1]) if pair[0][1].lstrip("-").isdigit() else self.order[pair[0]],
                    )
                )
                parent = None
                for key, name in entries:
                    match = GROUP.fullmatch(name)
                    if match:
                        parent = match.group(1)
                    elif name.startswith("Plane") and parent in allowed_groups:
                        planes[key] = parent
                    else:
                        parent = None
            tasks = []
            for task in self.tasks:
                group = planes.get((task["pid"], task["tid"]))
                if group:
                    item = dict(task)
                    item["group_id"] = group
                    tasks.append(item)
            protocol = []
            for task in self.protocol_tasks:
                group = planes.get((task["pid"], task["tid"]))
                if group:
                    protocol.append({**task, "group_id": group})
            phases = []
            seen = set()
            for raw in sorted(self.phase_candidates, key=lambda p: D(p["absolute_start_us"])):
                identity = (raw["kind"], raw["absolute_start_us"], raw["duration_us"])
                if identity in seen:
                    continue
                seen.add(identity)
                item = dict(raw)
                item["step"] = step_for(D(item["absolute_start_us"]), steps)
                phases.append(item)
            computing = merge(
                [span for pid, span in self.compute if self.processes.get(pid) == "overlap analysis"]
            )
            return computing, phases, protocol, tasks

        computing, phases, protocol, tasks = _collect_tracks()
        _remove_duplicate_markers(phases)
        return {
            "phases": phases,
            "training_marks": self.training_marks,
            "frameworks": sorted(self.frameworks),
            "noninterleaved_steps": sorted({step_for(a, steps) for a, b in self.scheduler}),
            "compute_ranges": [[str(a), str(b)] for a, b in computing],
            "peer_tasks": tasks,
            "protocol_tasks": protocol,
            "basis": "trace Python scheduler phases + Overlap Analysis Computing + Plane src/dst",
        }


def resolve_peer(rank, src, dst, members):
    """Resolve the peer rank from transfer metadata."""
    try:
        src = int(src)
        dst = int(dst)
    except (TypeError, ValueError):
        return None
    if min(src, dst) < 0 or max(src, dst) >= INVALID_RANK or src == dst:
        return None
    candidates = set()
    if src in members and dst in members:
        candidates.add((src, dst))
    if 0 <= src < len(members) and 0 <= dst < len(members):
        candidates.add((members[src], members[dst]))
    possibilities = set()
    for source, target in candidates:
        if source == rank and target != rank:
            possibilities.add(("send", target))
        elif target == rank and source != rank:
            possibilities.add(("recv", source))
    if len(possibilities) != 1:
        return None
    direction, peer = next(iter(possibilities))
    return {"direction": direction, "peer_rank": peer, "peer_stage": members.index(peer)}


def payload_tasks(tasks):
    """Distinguish legacy RDMA data/notify/wait sequences; never use a size threshold.

    Sender: RDMASend payload(s), RDMASend notify, Notify_Wait.
    Receiver handshake sends separated by Notify_Wait are not data payloads.
    Explicit RDMA_SEND_PAYLOAD is authoritative when available.
    """
    streams = defaultdict(list)
    result = []
    for task in tasks:
        streams[(task.get("group_id"), task.get("pid"), task.get("tid"))].append(task)
    for stream in streams.values():
        stream.sort(key=lambda t: (D(t["start_us"]), t.get("source_ordinal", 0)))
        i = 0
        while i < len(stream):
            task = stream[i]
            name = task["name"].lower()
            kind = task.get("rdma_type", "").upper()
            if kind == "RDMA_SEND_PAYLOAD" or name in {"rdmasendpayload", "rdmarecvpayload"}:
                result.append(task)
                i += 1
                continue
            if name == "rdmasend" and not kind:
                end = i
                while (
                    end < len(stream)
                    and stream[end]["name"].lower() == "rdmasend"
                    and not stream[end].get("rdma_type")
                ):
                    end += 1
                if (
                    end - i >= 2
                    and end < len(stream)
                    and stream[end]["name"].lower() in {"notify_wait", "notifywait"}
                ):
                    result.extend(stream[i : end - 1])
                i = end
                continue
            if name in {"memcpy", "reduce_inline", "rdmarecv"} and task.get("bytes", 0) > 0:
                result.append(task)
            i += 1
    return result


def receive_waits(tasks):
    """Legacy receive handshake: send ready, wait data, send ack, copy payload."""
    streams = defaultdict(list)
    result = []
    for task in tasks:
        streams[(task.get("group_id"), task.get("pid"), task.get("tid"))].append(task)
    for stream in streams.values():
        stream.sort(key=lambda t: (D(t["start_us"]), t.get("source_ordinal", 0)))
        for i in range(1, len(stream) - 2):
            if [t["name"].lower() for t in stream[i - 1 : i + 3]] == [
                "rdmasend",
                "notify_wait",
                "rdmasend",
                "memcpy",
            ]:
                result.append({**stream[i], "receive_bytes": stream[i + 2]["bytes"]})
    return result


def add_transfers(report, cache):
    """Attach pipeline transfers to the relevant phase records."""
    evidence = defaultdict(dict)

    def add(event, peer, task, source_rank, source_event, wait=None):
        key = (peer["direction"], peer["peer_rank"])
        entry = evidence[event["event_id"]].setdefault(
            key,
            {
                **peer,
                "evidence": (
                    "RDMA载荷协议序列" if task["name"].lower().startswith("rdma") else "Plane数据搬运任务"
                )
                if wait is None
                else "对端RDMA载荷 + 本端接收协议/字节数/通信区间交叉核对",
                "task_count": 0,
                "source_rank": source_rank,
                "source_event_id": source_event["event_id"],
                "source_ordinals": [],
                "raw_peer_fields": [],
                "payload_bytes": 0,
                "matched_waits": [],
            },
        )
        if task.get("source_ordinal") in entry["source_ordinals"]:
            return
        entry["task_count"] += 1
        entry["source_ordinals"].append(task.get("source_ordinal"))
        entry["payload_bytes"] += task["bytes"]
        fields = {"src_rank": task["src_rank"], "dst_rank": task["dst_rank"]}
        if fields not in entry["raw_peer_fields"]:
            entry["raw_peer_fields"].append(fields)
        if wait:
            entry["matched_waits"].append(
                {
                    "rank": event["rank"],
                    "source_ordinal": wait.get("source_ordinal"),
                    "start_us": wait["start_us"],
                    "end_us": wait["end_us"],
                    "receive_bytes": wait["receive_bytes"],
                }
            )

    def contains(event, task):
        return (
            event["pid"] == task["pid"]
            and D(event["absolute_start_us"]) <= D(task["start_us"])
            and D(task["end_us"]) <= D(event["absolute_start_us"]) + D(event["duration_us"]) + D(".001")
        )

    receiver_waits = {rank: receive_waits(raw.get("protocol_tasks", [])) for rank, raw in cache.items()}

    def _match_waits():
        nonlocal target, wait
        for target in by_rank.get(remote, []):
            if target.get("transfer_note") or target["step"] != source_op["step"]:
                continue
            waits = []
            for wait in (
                wait_index[remote, group["group_id"], task["bytes"]]
                if accelerated
                else receiver_waits.get(remote, [])
            ):
                if wait["group_id"] != group["group_id"] or wait["name"].lower() not in {
                    "notify_wait",
                    "notifywait",
                }:
                    continue
                who = resolve_peer(remote, wait["src_rank"], wait["dst_rank"], members)
                if who is None or who["peer_rank"] != rank or not contains(target, wait):
                    continue
                # Endpoint clocks can differ by hundreds of us. Correlate
                # complete source op with the receive wait, not tiny launch timestamps.
                source_begin = D(source_op["absolute_start_us"])
                source_end = source_begin + D(source_op["duration_us"])
                if (
                    wait["receive_bytes"] == task["bytes"]
                    and source_begin <= D(wait["end_us"])
                    and D(wait["start_us"]) <= source_end
                ):
                    waits.append(wait)
            if len(waits) == 1:
                receive_candidates.append((target, waits[0]))

    def _find_matches(rank, task):
        candidates = by_rank.get(rank, [])
        if accelerated:
            starts, ends, values = indexes.get((group["group_id"], rank, task["pid"]), ([], [], []))
            candidates = values[
                bisect_left(ends, D(task["end_us"])) : bisect_right(starts, D(task["start_us"]))
            ]
        matches = [e for e in candidates if not e.get("transfer_note") and contains(e, task)]
        return matches

    accelerated = os.getenv("OFFICE_FEATURE_09_PIPELINE", "1") == "1"
    indexes, wait_index = _index_transfers(report, receiver_waits, accelerated)
    for group in report["groups"]:
        members = group["members"]
        by_rank = {
            rank: [e for e in report["events"] if e["rank"] == rank and e["group_id"] == group["group_id"]]
            for rank in cache
        }
        for rank, raw in cache.items():
            protocol = [
                t
                for t in raw.get("protocol_tasks", raw.get("peer_tasks", []))
                if t["group_id"] == group["group_id"]
            ]
            for task in payload_tasks(protocol):
                if task["bytes"] <= 0:
                    continue
                peer = resolve_peer(rank, task["src_rank"], task["dst_rank"], members)
                if peer is None:
                    continue
                matches = _find_matches(rank, task)
                if len(matches) != 1:
                    continue
                source_op = matches[0]
                if _is_megatron_batch(raw, source_op, task):
                    continue
                if _is_native_pipeline_op(source_op, cache, rank):
                    continue
                add(source_op, peer, task, rank, source_op)
                if _is_matching_receive(peer, task):
                    continue
                remote = peer["peer_rank"]
                receive_candidates = []
                _match_waits()
                if len(receive_candidates) == 1:
                    target, wait = receive_candidates[0]
                    add(
                        target,
                        {"direction": "recv", "peer_rank": rank, "peer_stage": members.index(rank)},
                        task,
                        rank,
                        source_op,
                        wait,
                    )
    for event in report["events"]:
        event["transfers"] = list(evidence[event["event_id"]].values())


def add_profile_phases(report, cache, origin, regions, phase_stats):
    """An explicit whole-step pair is independent of PP groups and microbatch IDs."""
    for rank, raw in cache.items():
        by_step = defaultdict(list)
        for phase in raw.get("phases", []):
            if phase["source_name"] in PROFILE_PHASE and phase["step"] in report["steps"]:
                by_step[phase["step"]].append(phase)
        for step, values in by_step.items():
            if len(values) != 2 or [p["kind"] for p in values] != ["f", "b"]:
                continue
            if any(r["rank"] == rank and r["step"] == step and r["phase"] in ("f", "b") for r in regions):
                continue
            forward, backward = values
            if D(forward["absolute_start_us"]) + D(forward["duration_us"]) > D(
                backward["absolute_start_us"]
            ):
                continue
            phase_stats[f"{rank}:{step}"] = {"f": 1, "b": 1}
            compute = merge(raw.get("compute_ranges", []))
            for phase in values:
                begin = D(phase["absolute_start_us"])
                end = begin + D(phase["duration_us"])
                kind = phase["kind"]
                segments = intersection(compute, begin, end)
                regions.append(
                    {
                        "region_id": f"profile-phase:{rank}:{step}:{kind}",
                        "group_id": None,
                        "rank": rank,
                        "stage": None,
                        "step": step,
                        "micro": None,
                        "phase": kind,
                        "label": "1" + kind,
                        "start_us": str(begin - origin),
                        "end_us": str(end - origin),
                        "display_start_us": str(begin - origin),
                        "display_end_us": str(end - origin),
                        "display_basis": "显式采集区间",
                        "segments": [
                            {"start_us": str(a - origin), "end_us": str(b - origin)} for a, b in segments
                        ],
                        "duration_us": str(sum((b - a for a, b in segments), D(0))),
                        "framework_start_us": str(begin - origin),
                        "framework_end_us": str(end - origin),
                        "source_name": phase["source_name"],
                        "source_ordinal": phase["source_ordinal"],
                        "basis": "整步内唯一显式前向、反向阶段；1 表示该阶段首次出现。",
                    }
                )


def enrich_report(report, ranks):
    """Add communication and microbatch evidence to the report."""
    origin = D(report["time_origin_us"])
    regions = []
    warnings = []
    phase_stats = {}
    expected_mbn = report.get("micro_configuration", {}).get("expected_mbn")
    warnings.extend(report.get("micro_configuration", {}).get("warnings", []))
    cache = {row["rank"]: row.get("enrichment", {}) for row in ranks}
    for event in report["events"]:
        event["op_type"] = event["name"].split("__", 1)[0]
        event["transfers"] = []
        event["transfer_note"] = (
            "集合通信：不按流水线点对点收发绘制箭头" if COLLECTIVE.search(event["op_type"]) else ""
        )
    add_transfers(report, cache)

    def _map_microbatches(values):
        counts = {kind: sum(p["kind"] == kind for p in values) for kind in ("f", "b")}
        serial = (
            step in raw.get("noninterleaved_steps", []) and counts["f"] == counts["b"] and counts["f"] > 0
        )
        if expected_mbn is not None and (counts["f"] != expected_mbn or counts["b"] != expected_mbn):
            serial = False
            warnings.append(
                f"Rank {rank} Step {step} 实际框架标记为{counts['f']}f/{counts['b']}b，配置MBN={expected_mbn}，不按不完整调用顺序补micro编号"
            )
        phase_stats[str(rank) + ":" + step] = counts
        explicit = [p["explicit_micro"] for p in values if p.get("explicit_micro") is not None]
        offset = 1 if explicit and min(explicit) == 0 else 0
        if explicit and any(
            sorted(
                p["explicit_micro"] + offset
                for p in values
                if p["kind"] == direction and p.get("explicit_micro") is not None
            )
            != list(range(1, counts["f"] + 1))
            for direction in ("f", "b")
        ):
            warnings.append(f"Rank {rank} Step {step} 的微批编号重复、不连续或前反向不配对，跳过编号。")
            return None
        return offset, serial

    def _add_windows(raw):
        for left, right in white:
            actual = intersection(segments, left, right)
            if actual:
                candidates.append((sum((b - a for a, b in actual), D(0)), actual[0][0], actual[-1][1]))
        _, display_begin, display_end = max(candidates, key=lambda item: item[0], default=(0, begin, end))
        relative = [{"start_us": str(a - origin), "end_us": str(b - origin)} for a, b in segments]
        numbered = MICRO_PHASE.fullmatch(phase.get("source_name", ""))
        framework_display = bool(
            numbered
            or not segments
            or any(
                re.search(r"(?:^|\.)[FR]\.micro\.\d+$", mark["name"])
                and begin <= D(mark["begin"]) < D(mark["end"]) <= end
                for mark in raw.get("training_marks", [])
            )
        )
        if framework_display:
            display_begin, display_end = begin, end
        regions.append(
            {
                "region_id": f"{group['group_id']}:{rank}:{step}:{kind}:{micro}",
                "group_id": group["group_id"],
                "rank": rank,
                "stage": stage,
                "step": step,
                "micro": micro,
                "phase": kind,
                "label": str(micro) + kind,
                "start_us": str((segments[0][0] if segments else begin) - origin),
                "end_us": str((segments[-1][1] if segments else end) - origin),
                "display_start_us": str(display_begin - origin),
                "display_end_us": str(display_end - origin),
                "display_basis": "微批框架区间，不代表设备连续计算"
                if framework_display
                else "通信扣除后的连续白区间中，实际计算覆盖量最大的一段",
                "segments": relative,
                "duration_us": str(sum((b - a for a, b in segments), D(0))),
                "framework_start_us": str(begin - origin),
                "framework_end_us": str(end - origin),
                "source_name": phase.get("source_name"),
                "source_ordinal": phase.get("source_ordinal"),
                "basis": (
                    "device_compute ∩ framework_phase − selected_group_communication；"
                    if segments
                    else "仅框架区间；"
                )
                + basis,
            }
        )

    for group in report["groups"]:
        members = group["members"]
        for rank, raw in cache.items():
            ops = [e for e in report["events"] if e["rank"] == rank and e["group_id"] == group["group_id"]]
            if _skip_pipeline_group(group, members, rank):
                continue
            phases = raw.get("phases", [])
            compute = merge(raw.get("compute_ranges", []))
            stage = members.index(rank)
            masked = merge(
                [
                    [e["absolute_start_us"], str(D(e["absolute_start_us"]) + D(e["duration_us"]))]
                    for e in ops
                ]
            )
            by_step = defaultdict(list)
            for phase in phases:
                by_step[phase["step"]].append(phase)
            for step, values in by_step.items():
                if step not in report["steps"]:
                    continue
                values = sorted(values, key=lambda p: D(p["absolute_start_us"]))
                numbering = _map_microbatches(values)
                if numbering is None:
                    continue
                offset, serial = numbering
                ordinal = {"f": 0, "b": 0}
                for phase in values:
                    kind = phase["kind"]
                    ordinal[kind] += 1
                    micro = phase.get("explicit_micro")
                    if micro is not None:
                        micro += offset
                        basis = "显式micro标记"
                    elif serial:
                        micro = ordinal[kind]
                        basis = "非交错流水线F/B调用顺序"
                    else:
                        warnings.append(f"Rank {rank} Step {step} 的micro顺序缺少可验证依据，未补编号")
                        continue
                    begin = D(phase["absolute_start_us"])
                    end = begin + D(phase["duration_us"])
                    segments = subtract(intersection(compute, begin, end), masked)
                    white = subtract([[begin, end]], masked)
                    candidates = []
                    _add_windows(raw)
                    if kind == "f":
                        _record_forward_layers(regions, raw, origin, begin, end)
    add_profile_phases(report, cache, origin, regions, phase_stats)
    report["compute_regions"] = regions
    report["enrichment_warnings"] = sorted(set(warnings))

    def _summarize_enrichment():
        report["enrichment_stats"] = {
            "compute_regions": len(regions),
            "compute_segments": sum(len(r["segments"]) for r in regions),
            "events_with_directions": sum(bool(e["transfers"]) for e in report["events"]),
            "direction_edges": sum(len(e["transfers"]) for e in report["events"]),
            "collective_events_without_pipeline_arrows": sum(
                bool(e["transfer_note"]) for e in report["events"]
            ),
            "phase_counts": phase_stats,
        }

    _summarize_enrichment()
