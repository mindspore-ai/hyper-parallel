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
"""Stream device computation/copy/Free and prove Python stack associations.

Only stdlib and ijson are required. CPU events are indexed for one rank at a
time and never embedded in the demonstration. No nearest-time or cross-thread
overlap shortcut is used to manufacture a stack.
"""

from __future__ import annotations
import os
from importlib import import_module
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING
import csv
import gc
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
_iter_trace = import_module("trace_records").iter_trace
feature_enabled = import_module("worker_budget").enabled

source_state = import_module("trace_records").source_state
public_source_state = import_module("trace_records").public_source_state

VERSION = 7
UNCOVERED_TRACK = "Communication(Not Overlapped)"
OVERLAP_KINDS = {"free", "uncovered_communication"}
RAW_INDEX_VERSION = 2
FLOW_CATEGORIES = {"HostToDevice", "async_npu", "async_mindspore", "async_task_queue"}
COPY = re.compile(r"memcpy|memmove|memset|memory[_ ]?copy|(?:^|[_ :])(?:h2d|d2h|d2d)(?:$|[_ :])", re.I)
STACK_KEYS = ("callstack", "call_stack", "Call stack", "Call Stack", "stack", "Python stack")
SCALE = Decimal(1000)  # ns, relative to the common PP origin (fits int64).


def _load_derived_stream(cache_path, signature, origin, input_key, fast, trace, rank):
    """Load derived stream."""
    if cache_path.is_file():
        try:
            candidate = read_gzip_json(cache_path, verify_derived=True)
            if (
                candidate.get("version") == VERSION
                and candidate.get("fingerprint") == signature
                and candidate.get("time_origin_us") == str(origin)
                and candidate.get("adapter_aliases") == list(ADAPTER_ALIASES)
                and candidate.get("input_key") == input_key
            ):
                if fast and candidate.get("diagnostic_key") != diagnostic_key(trace):
                    raise ValueError("stale diagnostics")
                packed = evidence_part(cache_path, rank, candidate["data"])
                data = candidate["data"]
                return data, packed
        except (OSError, ValueError, EOFError, KeyError, TypeError):
            pass
    return None, None


def decimal_value(value):
    value = Decimal(str(value))
    if not value.is_finite():
        raise ValueError("Non-finite trace time")
    return value


def timestamp_tick(value, origin):
    scaled = (decimal_value(value) - origin) * SCALE
    return int(scaled) if scaled == scaled.to_integral_value() else scaled


def _floor(value):
    return int(value.to_integral_value(rounding=ROUND_FLOOR)) if isinstance(value, Decimal) else value


def _ceil(value):
    return int(value.to_integral_value(rounding=ROUND_CEILING)) if isinstance(value, Decimal) else value


def _us(tick):
    return format(Decimal(tick) / SCALE, "f")


def trace_signature(paths):
    return [source_state(path) for path in paths]


@contextmanager
def acyclic_gc_scope():
    """JSON/Node indexes are acyclic; avoid repeated GC scans while building them."""
    enabled = gc.isenabled()
    try:
        if enabled:
            gc.disable()
        yield
    finally:
        if enabled:
            gc.enable()


def read_gzip_json(path, *, verify_derived=False):
    """Read a cache and verify its digest when required."""
    source = path
    if verify_derived:
        packed = path.read_bytes()
        expected = path.with_suffix(".gz.sha256").read_bytes()
        if hashlib.sha256(packed).hexdigest().encode("ascii") != expected:
            raise ValueError(f"Damaged timeline shard: {path}")
        source = io.BytesIO(packed)
    with acyclic_gc_scope():
        try:
            with gzip.open(source, "rt", encoding="utf-8") as stream:
                record = json.load(stream)
        except zlib.error as error:
            raise gzip.BadGzipFile(f"Invalid compressed cache: {path}") from error
        if not isinstance(record, dict):
            raise ValueError(f"Invalid cache object: {path}")
        return record


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str), encoding="utf-8"
    )
    temporary.replace(path)


def write_gzip(path, data, *, derived=False):
    """Publish the compressed cache and optional digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    iter_json_bytes = import_module("fast_json").iter_json_bytes

    with gzip.open(temporary, "wb", compresslevel=1 if feature_enabled("PIPELINE") else 3) as stream:
        for chunk in iter_json_bytes(data):
            stream.write(chunk)
    if derived:
        checksum = path.with_suffix(".gz.sha256")
        pending = checksum.with_suffix(".sha256.tmp")
        pending.write_bytes(hashlib.sha256(temporary.read_bytes()).hexdigest().encode("ascii"))
    temporary.replace(path)
    if derived:
        pending.replace(checksum)


@dataclass
class Node:
    """A compact trace interval with optional event metadata."""

    __slots__ = ("ordinal", "pid", "tid", "begin", "end", "name", "cat", "args")

    ordinal: int
    pid: str
    tid: str
    begin: int
    end: int
    name: str
    cat: str
    args: dict | None

    def __init__(self, ordinal, pid, tid, begin, end, name, cat, args=None):
        self.ordinal, self.pid, self.tid = ordinal, pid, tid
        self.begin, self.end = begin, end
        self.name, self.cat, self.args = name, cat, args


class TrackIndex:
    """Exact integer interval index, returning all fully containing intervals."""

    def __init__(self, nodes):
        self.nodes = sorted(nodes, key=lambda n: (n.begin, -n.end, n.ordinal))
        self.starts = array("q", (_floor(n.begin) for n in self.nodes))
        size = 1
        while size < len(self.nodes):
            size *= 2
        self.size = size
        self.maximum = array("q", [-9223372036854775808]) * (size * 2)
        for i, node in enumerate(self.nodes):
            self.maximum[size + i] = _ceil(node.end)
        for i in range(size - 1, 0, -1):
            self.maximum[i] = max(self.maximum[i * 2], self.maximum[i * 2 + 1])

    def contains(self, begin, end):
        """Check whether the indexed track contains the requested interval."""
        limit = bisect_right(self.starts, _floor(begin))
        found = []

        def visit(index, left, right):
            if left >= limit or self.maximum[index] < end:
                return
            if right - left == 1:
                if left < len(self.nodes):
                    node = self.nodes[left]
                    if node.begin <= begin and node.end >= end:
                        found.append(node)
                return
            middle = (left + right) // 2
            visit(index * 2, left, middle)
            visit(index * 2 + 1, middle, right)

        visit(1, 0, self.size)
        return found

    def point(self, tick, connection_id=None):
        """Locate the recorded event covering a timestamp."""
        candidates = self.contains(tick, tick)
        exact = [n for n in candidates if n.begin == tick]

        def _select_candidates():
            nonlocal candidates
            candidates = exact or [n for n in candidates if n.begin < tick < n.end]
            if not candidates:
                return None, "no containing event on identical pid/tid"
            score = max(n.begin for n in candidates)
            candidates = [n for n in candidates if n.begin == score]
            finish = min(n.end for n in candidates)
            candidates = [n for n in candidates if n.end == finish]
            if len(candidates) != 1 and connection_id is not None:
                linked = [
                    n
                    for n in candidates
                    if str((n.args or {}).get("connection_id", "")) == str(connection_id)
                ]
                if len(linked) == 1:
                    return linked[
                        0
                    ], f"unique same-track containing event with exact connection_id={connection_id}"
            if len(candidates) != 1:
                return None, "ambiguous same-track interval at flow endpoint"
            return candidates[
                0
            ], "exact same-track start" if exact else "unique deepest same-track containing event"

        return _select_candidates()


def _cpu(process, label):
    return "CPU" in label.upper() or process.casefold() in ("mindspore", "pytorch", "python", "cann")


def _copy(node):
    args = node.args or {}
    task = str(args.get("Task Type", args.get("task_type", args.get("task type", "")))).upper()
    # AI_CORE/AI_VECTOR initialization kernels often end in _MemSet. They
    # remain computation kernels; a substring in their fused name is not DMA.
    if re.search(r"AI[_ ]?CORE|AI[_ ]?VECTOR|AI[_ ]?CPU|MIX[_ ]?AI|AIC|AIV", task):
        return False
    named = re.match(r"^(?:MEMCPY|MEMMOVE|MEMSET|MEMORY[_ ]?COPY)(?:_|[ :]|$)", node.name, re.I)
    return bool(COPY.search(task) or (named and (not task or re.search(r"SDMA|DMA|MEMORY", task))))


def _kernel(node):
    if _copy(node):
        return False
    args = node.args or {}
    task = str(args.get("Task Type", args.get("task_type", args.get("task type", "")))).upper()
    if task:
        return bool(re.search(r"AI[_ ]?CORE|AI[_ ]?VECTOR|AI[_ ]?CPU|MIX[_ ]?AI|AIC|AIV", task))
    return not re.search(
        r"notify|wait|event[_ ]?(?:record|reset)|synchronize|hcom|hccl|labelset|labelgoto", node.name, re.I
    )


class ScanCollector:
    """The original CPU/device/flow index, fed by a shared trace iterator."""

    def __init__(self, origin, targets=None):
        self.origin, self.targets = origin, targets
        self.nodes, self.processes, self.labels, self.threads = defaultdict(list), {}, {}, {}
        self.flows, self.counts, self.adapter_names = defaultdict(list), Counter(), Counter()
        self.pending = defaultdict(list)

    def feed(self, event, ordinal):
        """Consume a trace event and update the rank indexes."""
        origin, targets = self.origin, self.targets
        nodes, processes, labels, threads = self.nodes, self.processes, self.labels, self.threads
        flows, counts, adapter_names = self.flows, self.counts, self.adapter_names
        phase = event.get("ph")
        name = str(event.get("name", ""))
        pid, tid = str(event.get("pid", "")), str(event.get("tid", ""))
        counts["all_events"] += 1

        def _record_launch():
            nonlocal args
            begin = timestamp_tick(event["ts"], origin)
            duration = timestamp_tick(event.get("dur", 0), Decimal(0))
            if duration < 0:
                raise ValueError(f"Negative duration at ordinal {ordinal}")
            cat = str(event.get("cat") or "")
            args = event.get("args") or {}
            process = processes.get(pid, "")
            if _cpu(process, labels.get(pid, "")):
                args = {
                    key: value
                    for key, value in args.items()
                    if key in STACK_KEYS
                    or re.search(r"external.?id|correlation|connection_id|^Mode$|^level$", key, re.I)
                }
            else:
                args = {
                    key: value
                    for key, value in args.items()
                    if re.search(
                        r"task.?type|stream|task.?id|op.?type|operation|size\(B\)|"
                        r"block.?dim|call.?stack|correlation|external.?id|connection_id",
                        key,
                        re.I,
                    )
                }
            node = Node(ordinal, pid, tid, begin, begin + duration, sys.intern(name), cat, args or None)
            if (
                _cpu(process, labels.get(pid, ""))
                or process in ("Ascend Hardware", "Overlap Analysis")
                or not process
            ):
                nodes[(pid, tid)].append(node)
            elif targets is None or ordinal in targets:
                self.pending[(pid, tid)].append(node)
            if cat == "python_function":
                counts["python_events"] += 1
                match = re.search(r"(?:^|[/\\])((?:msadapter|mindtorch)[/\\][^()]*)", name, re.I)
                if match:
                    adapter_names[match.group(1).split("/")[0]] += 1

        if phase == "M":
            args = event.get("args") or {}
            if name == "process_name":
                processes[pid] = str(args.get("name", ""))
            elif name == "process_labels":
                labels[pid] = str(args.get("labels", ""))
            elif name == "thread_name":
                threads[(pid, tid)] = str(args.get("name", ""))
        elif phase == "X" and "ts" in event:
            _record_launch()
        elif phase in ("s", "t", "f") and event.get("cat") in FLOW_CATEGORIES and "ts" in event:
            flows[(str(event["cat"]), str(event.get("id", event.get("id2", ""))))].append(
                (phase, pid, tid, timestamp_tick(event["ts"], origin), ordinal, name)
            )
            counts["flow_points"] += 1

    def finish(self, targets=None):
        targets = self.targets if targets is None else targets
        for track, values in self.pending.items():
            selected = [n for n in values if n.ordinal in targets]
            if not selected:
                continue
            self.nodes[track].extend(selected)
            self.nodes[track].sort(key=lambda n: n.ordinal)
        self.pending.clear()
        return (
            self.nodes,
            self.processes,
            self.labels,
            self.threads,
            self.flows,
            self.counts,
            self.adapter_names,
        )


def _scan(trace, origin, targets):
    collector = ScanCollector(origin, targets)
    for ordinal, event in enumerate(_iter_trace(trace)):
        collector.feed(event, ordinal)
    return collector.finish()


@acyclic_gc_scope()
def _cached_scan(trace, origin, targets, cache_path):
    """Cache compact CPU/flow indices separately from association rules.

    Rule refinements reuse this fingerprint-checked derived index rather than
    scanning the multi-gigabyte trace again. CPU rows stay outside HTML/report.
    """
    signature = trace_signature([trace])
    if cache_path and cache_path.is_file():
        try:
            cached = read_gzip_json(cache_path)
            if (
                cached.get("version") == RAW_INDEX_VERSION
                and cached.get("fingerprint") == signature
                and set(targets) <= set(cached.get("target_ordinals", []))
            ):
                names = cached["names"]
                nodes = defaultdict(list)
                shift = (decimal_value(cached["origin"]) - origin) * SCALE
                if shift == shift.to_integral_value():
                    shift = int(shift)

                def number(value):
                    return decimal_value(value) if isinstance(value, str) else value

                for track in cached["tracks"]:
                    pid, tid = track["pid"], track["tid"]
                    nodes[(pid, tid)] = [
                        Node(
                            record[0],
                            pid,
                            tid,
                            number(record[1]) + shift,
                            number(record[2]) + shift,
                            names[record[3]],
                            record[4],
                            record[5],
                        )
                        for record in track["nodes"]
                    ]
                flows = defaultdict(list)
                for row in cached["flows"]:
                    flows[(row["category"], row["id"])] = [
                        tuple([*p[:3], number(p[3]) + shift, *p[4:]]) for p in row["points"]
                    ]
                threads = {(p, t): name for p, t, name in cached["threads"]}
                return (
                    nodes,
                    cached["processes"],
                    cached["labels"],
                    threads,
                    flows,
                    Counter(cached["counts"]),
                    Counter(cached["adapter_names"]),
                ), True
        except (OSError, ValueError, KeyError, TypeError, EOFError):
            pass
    result = _scan(trace, origin, targets)
    if trace_signature([trace]) != signature:
        raise ValueError(f"Trace changed during indexing: {trace}")
    if cache_path:
        write_scan_cache(cache_path, result, signature, origin, targets)
    return result, False


def write_scan_cache(cache_path, result, signature, origin, targets):
    """Persist the per-rank scan for later rendering."""
    nodes, processes, labels, threads, flows, counts, adapter_names = result
    names, name_ids, tracks = [], {}, []
    for (pid, tid), values in nodes.items():
        records = []
        for node in values:
            if node.name not in name_ids:
                name_ids[node.name] = len(names)
                names.append(node.name)
            records.append([node.ordinal, node.begin, node.end, name_ids[node.name], node.cat, node.args])
        tracks.append({"pid": pid, "tid": tid, "nodes": records})
    write_gzip(
        cache_path,
        {
            "version": RAW_INDEX_VERSION,
            "fingerprint": signature,
            "origin": str(origin),
            "target_ordinals": sorted(targets),
            "names": names,
            "tracks": tracks,
            "processes": processes,
            "labels": labels,
            "threads": [[p, t, name] for (p, t), name in threads.items()],
            "flows": [
                {"category": category, "id": identity, "points": points}
                for (category, identity), points in flows.items()
            ],
            "counts": dict(counts),
            "adapter_names": dict(adapter_names),
        },
    )
    # Small secondary indexes are derived while nodes are already in memory.
    # Later diagnosis/phase extraction no longer decompresses the whole CPU index.
    match = re.fullmatch(r"raw_rank_(\d+)\.json\.gz", cache_path.name)
    if match:
        rank = match.group(1)
        state = trace_signature([cache_path])
        launches = Counter(
            n.name.split("LaunchTask::", 1)[1]
            for track, values in nodes.items()
            if processes.get(track[0], "").casefold() == "mindspore"
            for n in values
            if "LaunchTask::DistComm" in n.name
        )
        _write_json(
            cache_path.parent / f"distcomm_counts_rank_{rank}.json",
            {"fingerprint": state, "counts": dict(launches)},
        )
        python_tracks = [
            {
                "pid": track["pid"],
                "tid": track["tid"],
                "nodes": [row for row in track["nodes"] if row[4] == "python_function"],
            }
            for track in tracks
        ]
        write_gzip(
            cache_path.parent / f"python_rank_{rank}.json.gz",
            {
                "version": RAW_INDEX_VERSION,
                "fingerprint": signature,
                "origin": str(origin),
                "source_index_state": state,
                "names": names,
                "tracks": [track for track in python_tracks if track["nodes"]],
            },
        )


def _flow_index(flows):
    """Build lookup tables for recorded flow identifiers."""
    incoming, stats = defaultdict(list), Counter()
    for (category, identity), points in flows.items():
        points.sort(key=lambda p: (p[3], {"s": 0, "t": 1, "f": 2}[p[0]], p[4]))
        start = None
        closed = False
        ambiguous = False
        for point in points:
            if point[0] == "s":
                if start is not None and not closed:
                    ambiguous = True
                    stats["overlapping_start_ids"] += 1
                else:
                    ambiguous = False
                start, closed = point, False
            elif start is not None:
                if ambiguous:
                    stats["ambiguous_edges_skipped"] += 1
                    continue
                if point[3] < start[3]:
                    continue
                edge = {
                    "category": category,
                    "flow_id": identity,
                    "source_point": start,
                    "target_point": point,
                }
                incoming[(point[1], point[2])].append(edge)
                stats["edges"] += 1
                if point[0] == "t":
                    start, closed = point, False
                else:
                    closed = True
            else:
                stats["orphan_endpoints"] += 1
    for track in incoming:
        incoming[track].sort(key=lambda edge: edge["target_point"][3])
    return incoming, stats


def _trim(frames, aliases):
    for index, frame in enumerate(frames):
        if any(
            re.search(r"(?:^|[/\\])" + re.escape(alias) + r"(?:[/\\]|\.)", frame, re.I) for alias in aliases
        ):
            return frames[:index], {"trimmed": True, "first_adapter_frame": frame, "aliases": aliases}
    return frames, {"trimmed": False, "aliases": aliases}


class Associations:
    """Relate hardware events to recorded host calls."""

    def __init__(self, indices, incoming, nodes_by_ordinal, aliases, processes=None):
        self.indices, self.incoming, self.nodes_by_ordinal = indices, incoming, nodes_by_ordinal
        self.point_times = {
            track: array("q", (_floor(e["target_point"][3]) for e in edges))
            for track, edges in incoming.items()
        }
        self.aliases = aliases
        self.stacks = {}
        self.evidence = {}
        self.witnesses = {}
        self.memo = {}
        self.endpoint_cache = {}
        self.failures = Counter()
        self.partial = {}
        self.unavailable_evidence = {}
        processes = processes or {}
        framework = [pid for pid, name in processes.items() if name.casefold() == "mindspore"]
        cann = {pid for pid, name in processes.items() if name.casefold() == "cann"}
        self.framework_pid = framework[0] if len(framework) == 1 else None
        self.cann_pids = cann

    def witness(self, node):
        """Return supporting evidence for the matched event."""
        identity = str(node.ordinal)
        if identity not in self.witnesses:
            self.witnesses[identity] = {
                "ordinal": node.ordinal,
                "pid": node.pid,
                "tid": node.tid,
                "start_us": _us(node.begin),
                "end_us": _us(node.end),
                "name": node.name,
                "category": node.cat,
            }
            if node.cat == "flow_source_point":
                self.witnesses[identity].update(
                    source_type="flow_source_point",
                    flow_category=(node.args or {}).get("flow_category"),
                    flow_id=(node.args or {}).get("flow_id"),
                    phase=(node.args or {}).get("phase"),
                )
            if node.args:
                self.witnesses[identity]["correlation"] = {
                    key: value
                    for key, value in node.args.items()
                    if re.search(r"connection_id|external.?id|correlation|^Mode$|^level$", key, re.I)
                }
        return identity

    def point(self, point, connection_id=None):
        key = (point[1], point[2], point[3], str(connection_id))
        if key not in self.endpoint_cache:
            index = self.indices.get((point[1], point[2]))
            self.endpoint_cache[key] = (
                index.point(point[3], connection_id)
                if index
                else (None, "flow endpoint track has no indexed events")
            )
        return self.endpoint_cache[key]

    def python(self, node):
        """Locate the Python frames associated with a call."""
        index = self.indices[(node.pid, node.tid)]
        parents = [
            n
            for n in index.contains(node.begin, node.end)
            if n.cat == "python_function"
            and (node.cat != "flow_source_point" or n.begin <= node.begin < n.end)
        ]
        parents.sort(key=lambda n: (n.begin, -n.end, n.ordinal))
        if not parents:
            return None
        for left, right in zip(parents, parents[1:]):
            if (
                left.begin > right.begin
                or left.end < right.end
                or (left.begin == right.begin and left.end == right.end)
            ):
                self.failures["ambiguous_python_nesting"] += 1
                return None
        frames, trimming = _trim([n.name for n in parents], self.aliases)
        if not frames:
            self.failures["adapter_boundary_has_no_parent"] += 1
            return None
        digest = hashlib.sha256(json.dumps(frames, ensure_ascii=False).encode()).hexdigest()[:20]
        stack_id = "stack:" + digest
        self.stacks.setdefault(
            stack_id,
            {
                "frames": frames,
                "association": "recorded Python frames; exact event flow/nesting evidence is stored separately",
                "source": "trace_view.json python_function events",
                "adapter_boundary": trimming,
            },
        )
        return {
            "stack_id": stack_id,
            "python_ordinals": [self.witness(n) for n in parents],
            "origin_node": self.witness(node),
            "adapter_boundary": trimming,
            "flow_path": [],
        }

    def explicit(self, node):
        """Resolve a direct correlation recorded in the trace."""
        for key in STACK_KEYS:
            raw = (node.args or {}).get(key)
            if isinstance(raw, (list, tuple)) and all(isinstance(frame, str) for frame in raw):
                frames = [frame.strip() for frame in raw if frame.strip()]
            elif isinstance(raw, str):
                frames = [frame.strip() for frame in re.split(r"\n|;", raw) if frame.strip()]
            else:
                continue
            if not frames:
                continue
            frames, trimming = _trim(frames, self.aliases)
            if not frames:
                continue
            digest = hashlib.sha256(json.dumps(frames, ensure_ascii=False).encode()).hexdigest()[:20]
            stack_id = "stack:" + digest
            self.stacks.setdefault(
                stack_id,
                {
                    "frames": frames,
                    "association": "explicit callstack field on the identical raw operator event",
                    "source": "trace_view.json event.args." + key,
                    "frame_order": "as recorded",
                    "adapter_boundary": trimming,
                },
            )
            return {
                "stack_id": stack_id,
                "python_ordinals": [],
                "origin_node": self.witness(node),
                "adapter_boundary": trimming,
                "flow_path": [],
                "explicit_callstack": {"field": key, "value": raw},
            }
        return None

    def trace(self, node, active=None, depth=0):
        """Follow trace links to the corresponding host event."""
        if node.ordinal in self.memo:
            return self.memo[node.ordinal]
        if depth > 12:
            return None
        active = set() if active is None else active
        if node.ordinal in active:
            return None
        active = active | {node.ordinal}
        direct = self.explicit(node) or self.python(node)
        if direct:
            self.memo[node.ordinal] = direct
            return direct
        # MindSpore's own assembler uses these exact launch keywords and OS
        # thread ids to connect CANN pseudo-process APIs to framework launch
        # events. Require full API containment (stronger than its start-only
        # check), a unique launch, and one framework process in this rank trace.
        if node.pid in self.cann_pids and self.framework_pid is not None:
            framework_index = self.indices.get((self.framework_pid, node.tid))
            if framework_index:
                launches = [
                    n
                    for n in framework_index.contains(node.begin, node.end)
                    if "KernelLaunch" in n.name or "LaunchTask" in n.name
                ]
                if launches:
                    minimum = min(n.end - n.begin for n in launches)
                    launches = [n for n in launches if n.end - n.begin == minimum]
                    if len(launches) == 1:
                        launch = launches[0]
                        upstream = self.trace(launch, active, depth + 1)
                        bridge = {
                            "category": "MindSporeLaunchContainsCANNAPI",
                            "source_node": self.witness(launch),
                            "target_node": self.witness(node),
                            "same_os_thread": node.tid,
                            "rule": "unique recorded MindSpore KernelLaunch/LaunchTask fully contains "
                            "CANN API on identical OS thread; "
                            "per-rank single framework pseudo-process",
                            "upstream_rule": "MindSpore AscendTimelineAssembler._create_fwk_to_hardware_flow; "
                            "EventConstant.KERNEL_LAUNCH_KEYWORDS",
                        }
                        if upstream:
                            result = dict(upstream, flow_path=[bridge] + upstream["flow_path"])
                            self.memo[node.ordinal] = result
                            return result
                        self.partial[node.ordinal] = [bridge] + self.partial.get(launch.ordinal, [])
        track = (node.pid, node.tid)
        index = self.indices[track]
        parents = index.contains(node.begin, node.end)
        parents.sort(key=lambda n: (n.end - n.begin, -n.begin, n.ordinal))
        # A parent relation is admitted only on the identical pid/tid and with
        # full containment; no closest predecessor or cross-thread overlap.
        candidates = []

        def _resolve_parents():
            nonlocal result, upstream
            for parent in parents:
                edges = self.incoming.get(track, [])
                times = self.point_times.get(track, [])
                for edge in edges[
                    bisect_left(times, _floor(parent.begin)) : bisect_right(times, _ceil(parent.end))
                ]:
                    if not parent.begin <= edge["target_point"][3] <= parent.end:
                        continue
                    target, target_rule = self.point(edge["target_point"])
                    if target is None or target.ordinal != parent.ordinal:
                        continue
                    connection_id = (target.args or {}).get("connection_id")
                    point = edge["source_point"]
                    source = Node(
                        point[4],
                        point[1],
                        point[2],
                        point[3],
                        point[3],
                        point[5] if len(point) > 5 else edge["category"],
                        "flow_source_point",
                        {"flow_category": edge["category"], "flow_id": edge["flow_id"], "phase": point[0]},
                    )
                    upstream = self.python(source) if (source.pid, source.tid) in self.indices else None
                    if upstream:
                        upstream["association_type"] = "flow_source_point"
                        source_rule = "original source flow point with strict same-track Python parents"
                    else:
                        source, source_rule = self.point(point, connection_id)
                        if source is None:
                            continue
                        upstream = self.trace(source, active, depth + 1)
                    proof = {
                        "category": edge["category"],
                        "flow_id": edge["flow_id"],
                        "source_point": list(edge["source_point"]),
                        "target_point": list(edge["target_point"]),
                        "source_node": self.witness(source),
                        "target_node": self.witness(target),
                        "contained_target_node": self.witness(node),
                        "source_mapping": source_rule,
                        "target_mapping": target_rule,
                    }
                    if "exact connection_id=" in source_rule:
                        proof["connection_id"] = connection_id
                    if upstream:
                        candidates.append(dict(upstream, flow_path=[proof] + upstream["flow_path"]))
                    else:
                        partial = [proof] + self.partial.get(source.ordinal, [])
                        if len(partial) > len(self.partial.get(node.ordinal, [])):
                            self.partial[node.ordinal] = partial
                if candidates:
                    break
            if not candidates:
                self.memo[node.ordinal] = None
                return None
            if len({candidate["stack_id"] for candidate in candidates}) != 1:
                self.failures["conflicting_causal_stacks"] += 1
                self.memo[node.ordinal] = None
                return None
            result = min(candidates, key=lambda candidate: len(candidate["flow_path"]))
            self.memo[node.ordinal] = result
            return result

        return _resolve_parents()

    def torch_python(self, node, dispatch):
        """Match a PyTorch dispatch to its Python frames."""
        point = dispatch["source_point"]
        source = Node(
            point[4],
            point[1],
            point[2],
            point[3],
            point[3],
            point[5],
            "flow_source_point",
            {"flow_category": "async_npu", "flow_id": dispatch["flow_id"], "phase": "s"},
        )
        proof = self.python(source)
        source_rule = "same-track Python parents of original torch_to_npu flow point"
        if not proof:
            source, source_rule = self.point(point)
            proof = self.explicit(source) if source else None
        if not proof:
            return None
        edge = {
            "category": "async_npu",
            "flow_id": dispatch["flow_id"],
            "source_point": point,
            "target_point": dispatch["target_point"],
            "source_node": self.witness(source),
            "target_node": self.witness(node),
            "contained_target_node": self.witness(node),
            "source_mapping": source_rule,
            "target_mapping": "unique original torch_to_npu endpoint on exact device start",
        }
        return dict(
            proof,
            flow_path=[edge],
            association_type="flow_source_point" if source.cat == "flow_source_point" else "causal_flow",
        )

    def associate(self, node, event_id, save_unavailable=False, dispatch=None):
        """Resolve the most specific supported event association."""
        proof = self.trace(node)
        if not proof and dispatch:
            proof = self.torch_python(node, dispatch)
        if proof is None:
            partial = self.partial.get(node.ordinal, [])
            reason = "原数据缺少可唯一关联到Python的完整因果flow链，未按相邻时间补栈。"
            if partial:
                terminal = self.witnesses[partial[-1]["source_node"]]
                if "DistComm" in terminal["name"] and "LaunchTask" in terminal["name"]:
                    reason = "已定位设备/CANN/DistComm LaunchTask，缺少继续到Python的有效上游flow。"
                else:
                    reason = "已保存能证明的设备/CPU部分关联链，但无法唯一继续到Python调用层级。"
            if save_unavailable:
                self.unavailable_evidence[event_id] = {
                    "target_node": self.witness(node),
                    "flow_path": partial,
                    "status": "unavailable",
                    "reason": reason,
                }
            return {
                "status": "unavailable",
                "reason": reason,
                "association_id": event_id,
                "association_type": "partial_flow" if partial else "unavailable",
                "known_flow_hops": len(partial),
            }
        self.evidence[event_id] = dict(proof, target_node=self.witness(node))
        return {
            "status": "available",
            "stack_id": proof["stack_id"],
            "association_id": event_id,
            "stack_truncated": proof["adapter_boundary"]["trimmed"],
            "stack_association": proof.get("association_type")
            or (
                "explicit_callstack"
                if proof.get("explicit_callstack")
                else ("causal_flow" if proof["flow_path"] else "exact_python_hierarchy")
            ),
            "association_type": proof.get("association_type")
            or ("causal_flow" if proof["flow_path"] else "exact_python_hierarchy"),
        }


def _steps(raw_steps, origin):
    return [
        (
            str(s["step"]),
            timestamp_tick(s["absolute_start_us"], origin),
            timestamp_tick(s["absolute_start_us"], origin) + timestamp_tick(s["duration_us"], Decimal(0)),
        )
        for s in raw_steps
    ]


def _torch_dispatch(flows, selected_nodes, indices, processes):
    """Resolve exact torch_to_npu destinations and recorded enclosing CPU scopes."""
    endpoints = defaultdict(list)
    for node in selected_nodes.values():
        endpoints[node.pid, node.tid, node.begin].append(node.ordinal)
    candidates = defaultdict(list)
    for (category, flow_id), points in flows.items():
        if category != "async_npu" or len(points) != 2:
            continue
        source, target = sorted(points, key=lambda p: p[0], reverse=True)
        if (
            source[0] != "s"
            or target[0] != "f"
            or source[5] != "torch_to_npu"
            or target[5] != "torch_to_npu"
            or processes.get(target[1]) not in ("Ascend Hardware", "Communication")
        ):
            continue
        ordinals = endpoints.get(tuple(target[1:4]), [])
        if len(ordinals) == 1 and (source[1], source[2]) in indices:
            candidates[ordinals[0]].append((flow_id, source, target))
    result = {}

    def _index_flows():
        nonlocal flow_id, source, target
        for ordinal, matches in candidates.items():
            if len(matches) != 1:
                continue
            flow_id, source, target = matches[0]
            tick = source[3]
            parents = [
                n
                for n in indices[source[1], source[2]].contains(tick, tick)
                if n.cat == "cpu_op" and n.begin <= tick < n.end
            ]
            parents.sort(key=lambda n: (n.begin, -n.end, n.ordinal))
            nested = []
            for parent in parents:
                if not nested or (
                    nested[-1].end >= parent.end
                    and (nested[-1].begin, nested[-1].end) != (parent.begin, parent.end)
                ):
                    nested.append(parent)
            result[ordinal] = {
                "source_us": _us(tick),
                "flow_id": flow_id,
                "source_ordinal": source[4],
                "target_ordinal": target[4],
                "scopes": [n.name for n in nested],
                "scope_ordinals": [n.ordinal for n in nested],
                "source_point": source,
                "target_point": target,
            }

    _index_flows()
    return result


def _step(begin, steps):
    matches = [step for step, left, right in steps if left <= begin < right]
    return matches[0] if len(matches) == 1 else "unassigned"


def rank_report(rank_data, trace, origin, stage, pp_report, scan_cache=None):
    """Build the stream report for one rank."""
    rank = int(rank_data["rank"])
    comm_targets = {int(e["ordinal"]): e for e in rank_data["events"]}
    scanned, raw_cache_hit = _cached_scan(trace, origin, comm_targets, scan_cache)
    nodes, processes, labels, threads, flows, counts, adapter_names = scanned

    def _index_hardware():
        hardware = {
            track: values for track, values in nodes.items() if processes.get(track[0]) == "Ascend Hardware"
        }
        hardware_counts = {track: sum(_kernel(n) for n in values) for track, values in hardware.items()}
        main = (
            max(
                hardware_counts,
                key=lambda track: (
                    hardware_counts[track],
                    sum(n.end - n.begin for n in hardware[track] if _kernel(n)),
                    track,
                ),
            )
            if hardware_counts
            else None
        )
        # Only an actual, explicitly named Ascend Hardware process is admitted.
        targets = []
        if main:
            targets.extend(("compute", n) for n in hardware[main] if _kernel(n))
        targets.extend(("copy", n) for values in hardware.values() for n in values if _copy(n))
        free_nodes = [
            n
            for track, values in nodes.items()
            if processes.get(track[0]) == "Overlap Analysis"
            for n in values
            if n.name.casefold() == "free" or threads.get(track, "").casefold() == "free"
        ]
        return free_nodes, hardware, hardware_counts, main, targets

    free_nodes, hardware, hardware_counts, main, targets = _index_hardware()
    targets.extend(("free", n) for n in free_nodes)
    # Insight TEXT selects Overlap Analysis slices by thread name (TextSqlConstant.h).
    for track, values in nodes.items():
        if processes.get(track[0]) != "Overlap Analysis":
            continue
        name = threads.get(track, "").casefold()
        targets.extend(
            ("uncovered_communication", node)
            for node in values
            if name == UNCOVERED_TRACK.casefold()
            or (not name and node.name.casefold() == UNCOVERED_TRACK.casefold())
        )

    def _select_tracks():
        nonlocal track, values
        target_ordinals = {n.ordinal for _, n in targets} | set(comm_targets)
        selected_nodes = {
            n.ordinal: n for values in nodes.values() for n in values if n.ordinal in target_ordinals
        }
        cpu_tracks = {
            track: values
            for track, values in nodes.items()
            if _cpu(processes.get(track[0], ""), labels.get(track[0], ""))
        }
        indices = {track: TrackIndex(values) for track, values in cpu_tracks.items()}
        for track, values in nodes.items():
            if track not in indices:
                selected = [n for n in values if n.ordinal in target_ordinals]
                if selected:
                    indices[track] = TrackIndex(selected)
        return cpu_tracks, indices, selected_nodes

    cpu_tracks, indices, selected_nodes = _select_tracks()
    incoming, flow_stats = _flow_index(flows)
    torch_dispatch = _torch_dispatch(flows, selected_nodes, indices, processes)
    launches = {}
    # mindtorch is enabled only when its alias has been confirmed for this
    # dataset by the source audit; see ADAPTER_ALIASES below.
    aliases = list(ADAPTER_ALIASES)
    associator = Associations(indices, incoming, selected_nodes, aliases, processes)
    steps = _steps(rank_data["steps"], origin)
    events = []

    def _resolve_targets():
        nonlocal identity, launch, node
        for kind, node in targets:
            identity = f"{kind}:{rank}:{node.ordinal}"
            if kind in OVERLAP_KINDS:
                association = {
                    "status": "not_applicable",
                    "reason": "Overlap Analysis 原始汇总区间，无单算子调用栈。",
                }
            else:
                association = associator.associate(
                    node, identity, dispatch=torch_dispatch.get(node.ordinal)
                )
            event = {
                "event_id": identity,
                "kind": kind,
                "rank": rank,
                "stage": stage,
                "pp_stage": stage,
                "step": _step(node.begin, steps),
                "pid": node.pid,
                "tid": node.tid,
                "name": node.name,
                "absolute_start_us": format(origin + Decimal(node.begin) / SCALE, "f"),
                "start_us": _us(node.begin),
                "duration_us": _us(node.end - node.begin),
                "end_us": _us(node.end),
                "source_ordinal": node.ordinal,
                "stack_status": association["status"],
            }
            if association.get("stack_id"):
                event["stack_id"] = association["stack_id"]
            for key in ("stack_truncated", "stack_association", "association_type"):
                if key in association:
                    event[key] = association[key]
            if association.get("reason"):
                event["stack_reason"] = association["reason"]
            if kind not in OVERLAP_KINDS:
                event["association_id"] = identity
            if kind == "compute" and node.ordinal in torch_dispatch:
                launch = torch_dispatch[node.ordinal]
                launches[identity] = launch
                if not event.get("stack_id") and launch["scopes"]:
                    event.update(
                        association_type="partial_flow",
                        partial_chain=launch["scopes"],
                        known_flow_hops=1,
                        stack_reason="已定位 torch_to_npu 下发端，原始记录缺少 Python 帧。",
                    )
            if node.args:
                event["args"] = node.args
            if kind == "copy":
                event["memory_operation"] = (
                    "Memset" if re.search(r"memset", node.name + str(node.args or {}), re.I) else "Memcpy"
                )
            events.append(event)

    _resolve_targets()
    communication_stacks = {}
    for ordinal in comm_targets:
        identity = f"{rank}:{ordinal}"
        node = selected_nodes.get(ordinal)
        communication_stacks[identity] = (
            associator.associate(
                node, identity, save_unavailable=True, dispatch=torch_dispatch.get(ordinal)
            )
            if node
            else {
                "status": "unavailable",
                "reason": "Original communication ordinal was not found in trace",
            }
        )
        if ordinal in torch_dispatch:
            launch = torch_dispatch[ordinal]
            launches[identity] = launch
            item = communication_stacks[identity]
            if not item.get("stack_id") and launch["scopes"]:
                item.update(
                    association_type="partial_flow",
                    partial_chain=launch["scopes"],
                    reason="已定位 torch_to_npu 下发端，原始记录缺少 Python 帧。",
                )
    micro_stacks = {}
    py_by_ordinal = {
        n.ordinal: n for values in cpu_tracks.values() for n in values if n.cat == "python_function"
    }

    def _index_regions():
        nonlocal identity, node
        for region in pp_report.get("compute_regions", []):
            if int(region["rank"]) != rank:
                continue
            identity = region["region_id"]
            node = py_by_ordinal.get(region.get("source_ordinal"))
            if node and node.name == region.get("source_name"):
                micro_stacks[identity] = associator.associate(node, identity, save_unavailable=True)
            else:
                micro_stacks[identity] = {
                    "status": "unavailable",
                    "reason": "PP source_ordinal/source_name did not resolve to the identical Python event",
                }

    _index_regions()

    def _count_streams():
        nonlocal node, track, values
        stream_counts = [
            {
                "pid": track[0],
                "tid": track[1],
                "label": threads.get(track, ""),
                "kernel_count": hardware_counts[track],
                "copy_count": sum(_copy(n) for n in values),
                "all_event_count": len(values),
                "kernel_duration_us": _us(sum(n.end - n.begin for n in values if _kernel(n))),
            }
            for track, values in hardware.items()
        ]
        overlap = defaultdict(lambda: defaultdict(Decimal))
        overlap_counts = defaultdict(Counter)
        for track, values in nodes.items():
            if processes.get(track[0]) != "Overlap Analysis":
                continue
            for node in values:
                step = _step(node.begin, steps)
                overlap[step][node.name] += Decimal(node.end - node.begin) / SCALE
                overlap_counts[step][node.name] += 1
        return {
            "events": events,
            "stacks": associator.stacks,
            "communication_stacks": communication_stacks,
            "launches": launches,
            "micro_stacks": micro_stacks,
            "associations": associator.evidence,
            "witnesses": associator.witnesses,
            "unavailable_associations": associator.unavailable_evidence,
            "rank_info": {
                "rank": rank,
                "stage": stage,
                "compute_pid": main[0] if main else None,
                "compute_tid": main[1] if main else None,
                "compute_label": threads.get(main, "") if main else None,
                "source_count": counts["all_events"],
                "python_count": counts["python_events"],
                "raw_index_cache_hit": raw_cache_hit,
                "hardware_streams": stream_counts,
                "adapter_names_observed": dict(adapter_names),
                "copy_operation_counts": dict(
                    Counter(e["memory_operation"] for e in events if e["kind"] == "copy")
                ),
                "overlap_summary_us": {
                    step: {name: str(value) for name, value in values.items()}
                    for step, values in overlap.items()
                },
                "overlap_event_counts": {step: dict(values) for step, values in overlap_counts.items()},
                "selection_rule": "maximum non-copy computation-kernel count on explicitly named Ascend "
                "Hardware process; ties by kernel duration",
                "flow_stats": dict(flow_stats),
                "stack_failures": dict(associator.failures),
            },
            "process_metadata": {
                "processes": processes,
                "labels": labels,
                "threads": {f"{pid}:{tid}": name for (pid, tid), name in threads.items()},
            },
        }

    return _count_streams()


# Source-audited aliases; keep this explicit rather than guessing from names.
ADAPTER_ALIASES = ("msadapter",)


def diagnose_distcomm(data, trace, cache_dir, rank):
    """Diagnose distcomm."""
    diagnose = import_module("timeline_streams_tlv").diagnose

    matched, records, unique_launches = {}, {}, {}

    def _diagnose_groups():
        nonlocal identity, name
        for identity, proof in data.get("unavailable_associations", {}).items():
            if identity not in data["communication_stacks"]:
                continue
            chain = [data["witnesses"][proof["target_node"]]["name"]]
            for edge in proof.get("flow_path", []):
                name = data["witnesses"][edge["source_node"]]["name"]
                if chain[-1] != name:
                    chain.append(name)
            data["communication_stacks"][identity]["partial_chain"] = chain
            if not proof.get("flow_path"):
                continue
            terminal = data["witnesses"][proof["flow_path"][-1]["source_node"]]
            if "LaunchTask::DistComm" not in terminal["name"]:
                continue
            name = terminal["name"].split("LaunchTask::", 1)[1]
            matched[identity] = name
            unique_launches[terminal["ordinal"]] = name
            records[identity] = proof
        expected = Counter(unique_launches.values())
        # The partial chains may converge on a shared enclosing launch. Compare
        # TLV classes to every actual recorded launch in the compact trace index,
        # rather than equating number of displayed communication ops with launches.
        raw_index = cache_dir / f"raw_rank_{rank}.json.gz"
        count_path = cache_dir / f"distcomm_counts_rank_{rank}.json"
        if raw_index.is_file():
            fingerprint = trace_signature([raw_index])
            counted = None
            if count_path.is_file():
                try:
                    candidate = json.loads(count_path.read_text(encoding="utf-8"))
                    if candidate.get("fingerprint") == fingerprint:
                        counted = candidate["counts"]
                except (OSError, ValueError, KeyError):
                    pass
            if counted is None:
                raw = read_gzip_json(raw_index)
                name_ids = {
                    index: name.split("LaunchTask::", 1)[1]
                    for index, name in enumerate(raw["names"])
                    if "LaunchTask::DistComm" in name
                }
                counted = Counter()
                for track in raw["tracks"]:
                    if raw["processes"].get(track["pid"], "").casefold() != "mindspore":
                        continue
                    counted.update(name_ids[row[3]] for row in track["nodes"] if row[3] in name_ids)
                _write_json(count_path, {"fingerprint": fingerprint, "counts": dict(counted)})
            expected = Counter(counted)
        diagnosis = diagnose(trace.parent.parent, expected, cache_dir / f"tlv_rank_{rank}.json")
        diagnosis["trace_launch_counts"] = dict(expected)
        return diagnosis

    diagnosis = _diagnose_groups()
    for identity, name in matched.items():
        item = data["communication_stacks"][identity]
        reason = "已定位设备/CANN/DistComm LaunchTask，缺少继续到Python的有效上游flow。"
        if name in diagnosis.get("verified_names", {}):
            reason = (
                "原始DistComm LaunchTask FLOW_ID无效，已定位设备/CANN/LaunchTask，缺少继续到Python的关联。"
            )
            item["tlv_confirmed_invalid_flow"] = True
            records[identity]["tlv_diagnostic"] = {
                "file": diagnosis["file"],
                "name": name,
                "ms_version": diagnosis["ms_version"],
                **diagnosis["verified_names"][name],
            }
        item["reason"] = reason
        item["stack_reason"] = reason
        records[identity]["reason"] = reason
    data["rank_info"]["distcomm_tlv_diagnostics"] = diagnosis
    return diagnosis


def derived_path(cache, rank):
    folder = cache / "v2" if feature_enabled("PIPELINE") else cache
    return folder / f"rank_{rank}.json.gz"


def diagnostic_key(trace):
    folder = trace.parent.parent
    inputs = sorted(folder.glob("profiler_info*.json"))
    tlv = folder / "FRAMEWORK/mindspore.op_range"
    if tlv.is_file():
        inputs.append(tlv)

    return [trace_signature(inputs), os.environ.get("HYPERINSIGHT_STREAM_REVISION", "3")]


def evidence_part(path, rank, data):
    if not data.get("evidence_sha256"):
        return None
    packed = (path.parent / f"evidence_{rank}.gz").read_bytes()
    if hashlib.sha256(packed).hexdigest() != data["evidence_sha256"]:
        raise ValueError(f"rank {rank}: damaged evidence shard")
    return packed


def evidence_line(rank, data):
    return (
        json.dumps(
            {
                "rank": rank,
                "associations": data["associations"],
                "witnesses": data["witnesses"],
                "unavailable_associations": data.get("unavailable_associations", {}),
                "torch_dispatch": data.get("launches", {}),
                "process_metadata": data["process_metadata"],
            },
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        + b"\n"
    )


def collect_timeline_streams(
    profiling: Path,
    ranks: list[dict],
    pp_report: dict,
    output_dir: Path,
    stack_reference: Path | None = None,
) -> dict:
    """Return device rows, recorded stacks, and offline sequence annotations."""
    del profiling
    sequence_stacks_module = import_module("sequence_stacks")
    reference_name = sequence_stacks_module.REFERENCE_NAME
    reference_version = sequence_stacks_module.REFERENCE_VERSION
    read_reference = sequence_stacks_module.read_reference
    transfer_rank = sequence_stacks_module.transfer_rank

    output_dir = Path(output_dir)
    cache_dir = output_dir / "timeline_cache"
    origin = decimal_value(pp_report["time_origin_us"])
    reference_path = output_dir / "streams" / reference_name
    if stack_reference and stack_reference.resolve() == reference_path.resolve():
        raise ValueError("请从独立的参考采集输出目录提供 --stack-reference")
    external = read_reference(stack_reference) if stack_reference else None
    local_reference: dict = {"schema_version": reference_version, "sequences": [], "stacks": {}}
    phase_candidates = []
    sequence_counts: Counter[str] = Counter()
    stage_map = {int(e["rank"]): e.get("pp_stage", e.get("stage")) for e in pp_report.get("events", [])}
    for g in pp_report.get("groups", []):
        if g.get("kind") == "pp":
            for stage, rank in enumerate(g["members"]):
                stage_map.setdefault(int(rank), stage)
    stage_map.update({int(k): v for k, v in pp_report.get("rank_stages", {}).items()})
    for row in ranks:
        if row.get("metadata", {}).get("distributed_args", {}).get("pipeline_model_parallel_size") == 1:
            stage_map.setdefault(int(row["rank"]), 0)
    sources_by_rank = {int(s["rank"]): s for s in pp_report.get("sources", []) if "rank" in s}
    result: dict = {
        "schema_version": VERSION,
        "time_origin_us": str(origin),
        "time_unit": "us",
        "events": [],
        "stacks": {},
        "communication_stacks": {},
        "micro_stacks": {},
        "rank_info": {},
        "sources": [],
        "notes": [
            "计算泳道只选真实Ascend Hardware主计算stream；Copy保留所有真实hardware stream上的内存操作。",
            "未掩盖通信和 Free 直接提取 Overlap Analysis 原始区间。",
            "Python调用栈区分原始记录关联与首个micro算子序列匹配；下发链单独展示。",
            "association_type=flow_source_point表示原始flow下发时刻的Python栈；来源是零长度因果点，不伪装为完整调用区间。",
            "详细关联及原节点证据另存associations.jsonl.gz；HTML不携带全部CPU事件。",
        ],
        "warnings": [],
    }
    evidence_path = output_dir / "streams/associations.jsonl.gz"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    cache_hits = 0

    def _load_trace():
        nonlocal cache_hits
        trace = (
            Path(source["trace"])
            if source.get("trace")
            else next(
                Path(x["path"]) for x in row["fingerprint"] if Path(x["path"]).name == "trace_view.json"
            )
        )
        paths = [trace] + [Path(source[k]) for k in ("metadata",) if source.get(k)]
        signature = trace_signature(paths)
        input_key = hashlib.sha256(
            json.dumps(
                {
                    "stage": stage_map.get(rank),
                    "communication_ordinals": sorted(int(e["ordinal"]) for e in row["events"]),
                    "micro_sources": [
                        (r["region_id"], r.get("source_ordinal"), r.get("source_name"))
                        for r in pp_report.get("compute_regions", [])
                        if int(r["rank"]) == rank
                    ],
                },
                ensure_ascii=False,
                sort_keys=True,
            ).encode()
        ).hexdigest()
        cache_path = derived_path(cache_dir, rank)
        packed = None
        data = None
        data, packed = _load_derived_stream(cache_path, signature, origin, input_key, fast, trace, rank)
        if data is not None:
            cache_hits += 1
        if data is None:
            data = rank_report(
                row,
                trace,
                origin,
                stage_map.get(rank),
                pp_report,
                scan_cache=cache_dir / f"raw_rank_{rank}.json.gz",
            )
            if trace_signature(paths) != signature:
                raise ValueError(f"Rank {rank} changed during extraction")
            write_gzip(
                cache_path,
                {
                    "version": VERSION,
                    "fingerprint": signature,
                    "time_origin_us": str(origin),
                    "adapter_aliases": list(ADAPTER_ALIASES),
                    "input_key": input_key,
                    "data": data,
                    "diagnostic_key": diagnostic_key(trace),
                },
                derived=True,
            )
        tlv_diagnosis = (
            data["rank_info"]["distcomm_tlv_diagnostics"]
            if packed
            else diagnose_distcomm(data, trace, cache_dir, rank)
        )
        sequences, stacks, matched = transfer_rank(
            rank, stage_map.get(rank), row, pp_report, data, external
        )
        local_reference["sequences"].extend(sequences)
        local_reference["stacks"].update(stacks)
        sequence_counts.update(matched)
        phase_candidates.extend(data["phase_candidates"])
        result["events"].extend(data["events"])
        result["stacks"].update(data["stacks"])
        result["communication_stacks"].update(data["communication_stacks"])
        result["micro_stacks"].update(data["micro_stacks"])
        result["rank_info"][str(rank)] = data["rank_info"]
        print(
            f"  设备事件 {len(data['events'])}，调用栈 {len(data['stacks'])}",
            file=sys.stderr,
            flush=True,
        )
        if tlv_diagnosis.get("fingerprint"):
            tlv_diagnosis["fingerprint"] = [
                public_source_state(item) for item in tlv_diagnosis["fingerprint"]
            ]
        result["sources"].append(
            {
                "rank": rank,
                "trace": str(trace),
                "fingerprint": [public_source_state(item) for item in signature],
                "framework_tlv": tlv_diagnosis.get("file"),
                "tlv_fingerprint": tlv_diagnosis.get("fingerprint"),
            }
        )
        return data, packed

    fast = feature_enabled("PIPELINE")
    with (
        evidence_path.open("wb") if fast else gzip.open(evidence_path, "wb", compresslevel=3)
    ) as evidence_stream:
        for row in sorted(ranks, key=lambda r: int(r["rank"])):
            rank = int(row["rank"])
            source = sources_by_rank.get(rank, {})
            print(f"设备流与调用链 rank {rank}：读取缓存或建立原始索引", file=sys.stderr, flush=True)
            data, packed = _load_trace()
            if fast:
                if not packed:
                    packed = gzip.compress(evidence_line(rank, data), compresslevel=1, mtime=0)
                evidence_stream.write(packed)
            else:
                evidence_stream.write(evidence_line(rank, data))

    def _finalize_streams():
        result["events"].sort(key=lambda e: (e["rank"], decimal_value(e["start_us"]), e["event_id"]))
        result["stats"] = {
            "event_count": len(result["events"]),
            "kinds": dict(Counter(e["kind"] for e in result["events"])),
            "stack_count": len(result["stacks"]),
            "event_stack_status": dict(Counter(e["stack_status"] for e in result["events"])),
            "communication_stack_status": dict(
                Counter(e["status"] for e in result["communication_stacks"].values())
            ),
            "communication_association_types": dict(
                Counter(
                    e.get("association_type", "unavailable")
                    for e in result["communication_stacks"].values()
                )
            ),
            "micro_stack_status": dict(Counter(e["status"] for e in result["micro_stacks"].values())),
            "sequence_matched": dict(sequence_counts),
            "stack_reference_scopes": len(local_reference["sequences"]),
            "cache_hits": cache_hits,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        result["association_file"] = "associations.jsonl.gz"
        _write_json(output_dir / "streams/report.json", result)
        _write_json(output_dir / "streams/stack_table.json", result["stacks"])
        _write_json(reference_path, local_reference)
        _write_json(output_dir / "phase_candidates.json", phase_candidates)
        with (output_dir / "streams/events.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            fields = [
                "event_id",
                "kind",
                "rank",
                "stage",
                "step",
                "pid",
                "tid",
                "name",
                "start_us",
                "duration_us",
                "end_us",
                "stack_status",
                "stack_id",
            ]
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(result["events"])
        return result

    return _finalize_streams()
