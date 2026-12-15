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
"""Transfer recorded Python frames across exact device operator sequences."""

from collections import Counter, defaultdict
from bisect import bisect_left
from decimal import Decimal
from heapq import heappop, heappush
import hashlib
import json
import re


REFERENCE_VERSION = 1
REFERENCE_NAME = "stack_reference.json"
MIN_OPERATORS = 5


def _index_phase_candidates(lanes, source, rank, stage, data, known):
    """Index phase candidates."""
    for (kind, track), events in lanes.items():
        references = [
            seq
            for seq in source["sequences"]
            if seq["rank"] == rank and seq["stage"] == stage and seq["kind"] == kind
        ]
        if not references or stage is None:
            continue
        by_step = defaultdict(list)
        for event in sorted(events, key=lambda item: Decimal(item["absolute_start_us"])):
            by_step[event["step"]].append(
                {
                    "event_id": event["event_id"],
                    "token": _token(kind, event),
                    "stack_id": event.get("stack_id"),
                }
            )
        for step, targets in by_step.items():
            if all(item["event_id"] in known for item in targets):
                continue
            for candidate in phase_candidates(references, targets, source["stacks"], data["stacks"]):
                if candidate["event_id"] not in known:
                    data["phase_candidates"].append(
                        dict(candidate, rank=rank, step=step, kind=kind, track=track)
                    )


class SequenceIndex:
    """Suffix automaton with occurrence counts and one source end position."""

    def __init__(self, sequences):
        self.edges, self.link, self.width = [{}], [-1], [0]
        self.count, self.end, self.rows = [0], [-1], []
        last = 0
        for rows in sequences:
            for row in [*rows, None]:
                token = tuple(row["token"]) if row else None
                self.rows.append(row)
                last = self._extend(last, token)
        for state in sorted(range(1, len(self.width)), key=self.width.__getitem__, reverse=True):
            self.count[self.link[state]] += self.count[state]

    def _state(self, edges, link, width, count, end):
        state = len(self.edges)
        self.edges.append(edges)
        self.link.append(link)
        self.width.append(width)
        self.count.append(count)
        self.end.append(end)
        return state

    def _extend(self, last, token):
        """Extend the sequence index with another operator."""
        current = self._state({}, 0, self.width[last] + 1, 1, len(self.rows) - 1)
        parent = last
        while parent >= 0 and token not in self.edges[parent]:
            self.edges[parent][token] = current
            parent = self.link[parent]
        if parent >= 0:
            child = self.edges[parent][token]
            if self.width[parent] + 1 == self.width[child]:
                self.link[current] = child
            else:
                clone = self._state(
                    dict(self.edges[child]), self.link[child], self.width[parent] + 1, 0, self.end[child]
                )
                while parent >= 0 and self.edges[parent].get(token) == child:
                    self.edges[parent][token] = clone
                    parent = self.link[parent]
                self.link[child] = self.link[current] = clone
        return current

    def blocks(self, rows):
        """Yield contiguous exact matches from the reference sequence."""
        state = width = 0
        by_offset = defaultdict(list)
        for end, row in enumerate(rows):
            token = tuple(row["token"])
            while state and token not in self.edges[state]:
                state = self.link[state]
                width = self.width[state]
            next_state = self.edges[state].get(token)
            if next_state is None:
                state = width = 0
                continue
            state, width = next_state, width + 1
            if width < MIN_OPERATORS or self.count[state] != 1:
                continue
            offset = self.end[state] - end
            begin = end - width + 1
            ranges = by_offset[offset]
            if ranges and ranges[-1][1] > begin:
                ranges[-1] = (min(ranges[-1][0], begin), end + 1)
            else:
                ranges.append((begin, end + 1))
        return sorted((begin, end, offset) for offset, ranges in by_offset.items() for begin, end in ranges)


def _token(kind, event):
    args = event.get("args") or {}
    if kind == "compute":
        return [event["name"], str(args.get("Task Type", "")), str(args.get("Block Dim", ""))]
    return [
        event["name"].split("__", 1)[0],
        *(str(args.get(key, "")) for key in ("rank_size", "data_type", "count", "alg_type")),
    ]


def _phase_sequences(rank, stage, pp_report, lanes, launches):
    """Partition operators by execution phase and track."""
    phases = defaultdict(list)
    pairs = defaultdict(Counter)
    single_micro = pp_report.get("micro_configuration", {}).get("expected_mbn") == 1
    for region in pp_report.get("compute_regions", []):
        if int(region["rank"]) != rank or region["phase"] not in ("f", "b"):
            continue
        micro = region.get("micro")
        if micro is None and single_micro and region["region_id"].startswith("profile-phase:"):
            micro = 1
        if micro is None:
            continue
        step = str(region["step"])
        phases[step].append(
            (
                Decimal(region["framework_start_us"]),
                Decimal(region["framework_end_us"]),
                region["region_id"],
                region["phase"],
                micro,
            )
        )
        pairs[step, micro][region["phase"]] += 1

    def _select_micro():
        nonlocal micro, region, step
        complete = {key for key, counts in pairs.items() if counts == {"f": 1, "b": 1}}
        sequences = []
        for (kind, _), events in lanes.items():
            previous = None
            for event in sorted(events, key=lambda e: (Decimal(e["absolute_start_us"]), e["event_id"])):
                identity = event["event_id"]
                dispatch = launches.get(identity)
                step = str(event["step"])
                time = Decimal(dispatch["source_us"]) if dispatch else None
                scopes = [
                    scope for scope in phases[step] if time is not None and scope[0] <= time < scope[1]
                ]
                if len(scopes) != 1 or (step, scopes[0][4]) not in complete:
                    previous = None
                    continue
                _, _, region, phase, micro = scopes[0]
                if region != previous:
                    sequences.append(
                        {
                            "rank": rank,
                            "stage": stage,
                            "step": step,
                            "micro": micro,
                            "phase": phase,
                            "region_id": region,
                            "kind": kind,
                            "rows": [],
                        }
                    )
                previous = region
                module = next(
                    (
                        name
                        for name in reversed(dispatch["scopes"])
                        if re.search(r"(?:^|\.)layer\.\d+$", name)
                    ),
                    None,
                )
                sequences[-1]["rows"].append(
                    {
                        "event_id": identity,
                        "token": _token(kind, event),
                        "stack_id": event.get("stack_id"),
                        "module": module,
                    }
                )
        return sequences

    return _select_micro()


def _bucket(sequence):
    return sequence["rank"], sequence["stage"], sequence["phase"], sequence["kind"]


def read_reference(path):
    """Load a validated reference for stack matching."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != REFERENCE_VERSION
        or not isinstance(data.get("sequences"), list)
        or not isinstance(data.get("stacks"), dict)
    ):
        raise ValueError("Unsupported Python stack reference format")
    if not data["sequences"] or not data["stacks"]:
        raise ValueError("Stack reference has no recorded Python frames")
    for identity, entry in data["stacks"].items():
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("frames"), list)
            or not entry["frames"]
            or not all(isinstance(frame, str) for frame in entry["frames"])
        ):
            raise ValueError("Invalid recorded frames in stack reference")
        digest = hashlib.sha256(json.dumps(entry["frames"], ensure_ascii=False).encode()).hexdigest()[:20]
        if identity != "stack:" + digest:
            raise ValueError("Recorded frames do not match the stack reference ID")

    def _validate_reference():
        for seq in data["sequences"]:
            if (
                (not isinstance(seq["rank"], int) or isinstance(seq["rank"], bool))
                or seq["micro"] != 1
                or not isinstance(seq["region_id"], str)
                or seq["phase"] not in ("f", "b")
                or seq["kind"] not in ("compute", "communication")
                or not isinstance(seq["rows"], list)
            ):
                raise ValueError("Invalid scope in stack reference")
            for row in seq["rows"]:
                if (
                    not isinstance(row["token"], list)
                    or not all(isinstance(t, str) for t in row["token"])
                    or not isinstance(row["event_id"], str)
                    or (row["stack_id"] is not None and row["stack_id"] not in data["stacks"])
                ):
                    raise ValueError("Invalid operator in stack reference")

    _validate_reference()
    return data


def _matches(index, target, stacks, reference_stacks):
    """Find unambiguous matches for the current operator sequence."""
    rows = target["rows"]
    blocks = []
    anchors = [position for position, row in enumerate(rows) if row["stack_id"]]
    for begin, end, offset in index.blocks(rows):
        for position in anchors[bisect_left(anchors, begin) : bisect_left(anchors, end)]:
            source_stack = index.rows[position + offset]["stack_id"]
            if (
                source_stack
                and reference_stacks[source_stack]["frames"] != stacks[rows[position]["stack_id"]]["frames"]
            ):
                break
        else:
            blocks.append((begin, end, offset))
    active, offsets, next_block = [], Counter(), 0
    for position, row in enumerate(rows):
        while next_block < len(blocks) and blocks[next_block][0] <= position:
            begin, end, offset = blocks[next_block]
            heappush(active, (end, offset, begin))
            offsets[offset] += 1
            next_block += 1
        while active and active[0][0] <= position:
            _, offset, _ = heappop(active)
            offsets[offset] -= 1
            if not offsets[offset]:
                del offsets[offset]
        if row["stack_id"] or len(offsets) != 1:
            continue
        end, offset, begin = active[0]
        source = index.rows[position + offset]
        if source["stack_id"]:
            yield row["event_id"], source, end - begin


def phase_candidates(references, targets, stacks, recorded):
    """Find candidate phases from repeated stack sequences."""
    if {ref["phase"] for ref in references} != {"f", "b"}:
        return []
    index = SequenceIndex(
        [dict(row, phase=ref["phase"], region=ref["region_id"]) for row in ref["rows"]]
        for ref in references
    )
    candidates = {}
    rejected = set()
    for begin, end, offset in index.blocks(targets):
        anchors = 0
        for position in range(begin, end):
            source = index.rows[position + offset]
            target = targets[position]
            if source["stack_id"] and target["stack_id"]:
                if stacks[source["stack_id"]]["frames"] != recorded[target["stack_id"]]["frames"]:
                    break
                anchors += 1
        else:
            if anchors < 2:
                continue
            for position in range(begin, end):
                source = index.rows[position + offset]
                identity = targets[position]["event_id"]
                if identity in candidates and candidates[identity]["reference_event"] != source["event_id"]:
                    rejected.add(identity)
                candidates[identity] = {
                    "event_id": identity,
                    "phase": source["phase"],
                    "status": "candidate",
                    "reference_event": source["event_id"],
                    "reference_region": source["region"],
                    "length": end - begin,
                    "anchors": anchors,
                }
    return [value for key, value in candidates.items() if key not in rejected]


def transfer_rank(rank, stage, rank_data, pp_report, data, external):
    """Build the first paired micro reference and annotate a rank offline."""
    lanes = defaultdict(list)
    entries = {}

    def _match_events():
        nonlocal identity
        for event in data["events"]:
            if event["kind"] == "compute":
                lanes["compute", event["tid"]].append(event)
                entries[event["event_id"]] = event
        for raw in rank_data["events"]:
            identity = f"{rank}:{raw['ordinal']}"
            lanes["communication", str(raw.get("tid", ""))].append(
                dict(
                    raw, event_id=identity, stack_id=data["communication_stacks"][identity].get("stack_id")
                )
            )
            entries[identity] = data["communication_stacks"][identity]
        sequences = _phase_sequences(rank, stage, pp_report, lanes, data.get("launches", {}))
        own = [seq for seq in sequences if seq["micro"] == 1]
        if own:
            # Report steps retain their actual chronological order via the time origin.
            earliest = min(
                {seq["step"] for seq in own}, key=lambda step: Decimal(pp_report["steps"][step]["start_us"])
            )
            own = [seq for seq in own if seq["step"] == earliest]
            if {seq["phase"] for seq in own} != {"f", "b"}:
                own = []
        direct = {
            r["stack_id"]: data["stacks"][r["stack_id"]]
            for seq in own
            for r in seq["rows"]
            if r["stack_id"]
        }
        if not direct:
            own = []
        source = external if external is not None else {"sequences": own, "stacks": direct}
        return direct, own, sequences, source

    direct, own, sequences, source = _match_events()
    known = {row["event_id"] for seq in sequences for row in seq["rows"]}
    data["phase_candidates"] = []
    _index_phase_candidates(lanes, source, rank, stage, data, known)
    grouped = defaultdict(list)
    for seq in source["sequences"]:
        if seq["rank"] == rank:
            grouped[_bucket(seq)].append(seq)
    indexes = {}
    for key, items in grouped.items():
        if any(row["stack_id"] for seq in items for row in seq["rows"]):
            indexes[key] = SequenceIndex(
                [dict(row, region_id=seq["region_id"]) for row in seq["rows"]] for seq in items
            )
    matched = Counter()
    for target in sequences:
        index = indexes.get(_bucket(target))
        if not index:
            continue
        for identity, row, length in _matches(index, target, data["stacks"], source["stacks"]):
            stack_id = row["stack_id"]
            data["stacks"].setdefault(stack_id, source["stacks"][stack_id])
            entry = entries[identity]
            status_key = "stack_status" if target["kind"] == "compute" else "status"
            entry.update(
                {
                    status_key: "sequence_matched",
                    "stack_id": stack_id,
                    "association_type": "sequence_match",
                    "stack_association": "sequence_match",
                    "stack_evidence": {
                        "reference_event_id": row["event_id"],
                        "reference_region_id": row["region_id"],
                        "matching_operators": length,
                        "reference_module": row.get("module"),
                        "external_reference": external is not None,
                    },
                }
            )
            entry.pop("stack_reason", None)
            entry.pop("reason", None)
            matched[target["kind"]] += 1
    return own, direct, dict(matched)
