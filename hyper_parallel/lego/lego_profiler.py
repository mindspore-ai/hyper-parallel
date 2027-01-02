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
"""Lightweight operation ranges and optional per-rank plan diagnostics."""

import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns
from typing import Iterator, Optional

import torch

from hyper_parallel.lego.lego_schedule import DECODER, StageOperation, StepPlan


def _record_durations(expected, events):
    previous_end = 0
    duration_by_operation = {}
    for planned_op, event in zip(expected, events, strict=True):
        if any(event[key] != value for key, value in planned_op.items()):
            raise ValueError("Observed LEGO order differs from plan")
        start, end = event["host_start_ns"], event["host_end_ns"]
        if not previous_end <= start <= end:
            raise ValueError("Invalid LEGO host interval")
        previous_end = end
        label = f"{planned_op['stage']}/{planned_op['kind']}"
        duration_by_operation[label] = duration_by_operation.get(label, 0) + end - start
    return duration_by_operation


def _retire_group(group, inputs, active, completed):
    name, indices = group
    keys = {(name, i) for i in indices}
    if not keys <= active:
        raise ValueError(f"Unexpected backward for {group}")
    for consumer, sources in inputs.items():
        if name in sources and any((consumer, i) not in completed for i in indices):
            raise ValueError(f"Outstanding consumer of {group}")
    active.difference_update(keys)
    completed.update(keys)


def _check_parents(name, indices, inputs, active):
    required = {(parent, i) for parent in inputs[name] for i in indices}
    if not required <= active:
        raise ValueError(f"Missing feature dependency for {name} at {indices}")


def _validate_dependencies(inputs, operations, training):
    active_features, forward_groups, completed_steps = set(), set(), set()
    decoder_count = 0
    for operation in operations:
        name, kind = operation["stage"], operation["kind"]
        indices = tuple(operation["indices"])
        group = name, indices
        if kind == "backward":
            if not training or group not in forward_groups:
                raise ValueError(f"Unexpected backward for {group}")
            _retire_group(group, inputs, active_features, completed_steps)
            continue
        _check_parents(name, indices, inputs, active_features)
        stage_steps = {(name, i) for i in indices}
        if kind == "decode" and name == DECODER and indices == (decoder_count,):
            decoder_count += 1
            completed_steps.update(stage_steps)
        elif kind == "forward" and name != DECODER and stage_steps.isdisjoint(active_features | completed_steps):
            forward_groups.add(group)
            active_features.update(stage_steps)
        else:
            raise ValueError(f"Unexpected operation for {group}")
    if not decoder_count or (active_features and training):
        raise ValueError("Incomplete LEGO timeline")
    return decoder_count


def validate_timeline(report: dict) -> dict:
    """Check actual host order, dependency readiness and complete group retirement.

    Args:
        report: Plan and observed host intervals from one window.

    A complete trace of three forwards, four decodes and three backwards
    returns microbatches=4, operations=10 and durations by operation label.
    """
    plan, events = report["plan"], report["observed"]
    host_durations = _record_durations(plan["operations"], events)
    decoder_count = _validate_dependencies(plan["inputs"], events, report["training"])
    return {"microbatches": decoder_count, "operations": len(events), "host_duration_ns": host_durations}


class LegoProfiler:
    """Keep host submission times separate from device events in Torch Profiler."""

    def __init__(self, directory: Optional[str], step: int, rank: int, schedule: str, policy: str) -> None:
        """Set up the rank and step namespace for this execution."""
        self.directory = directory
        self.prefix = f"lego/{schedule}/{policy}/rank{rank}/step{step}"
        self.events = []

    @contextmanager
    def record(self, op: StageOperation) -> Iterator[None]:
        """Mark the operation and its complete microbatch range.

        Args:
            op: Operation to annotate and measure.
        """
        label = f"{self.prefix}/{op.stage}/{op.kind}/{op.indices[0]}-{op.indices[-1]}"
        with torch.profiler.record_function(label):
            start = perf_counter_ns()
            yield
            if self.directory:
                self.events.append(dict(asdict(op), host_start_ns=start, host_end_ns=perf_counter_ns()))

    def finish(self, plan: StepPlan, training: bool) -> None:
        """Write the plan and observed successful operations before step commit.

        Args:
            plan: Expected operation sequence.
            training: Whether each forward requires a matching backward.
        """
        if self.directory:
            path = Path(self.directory) / self.prefix
            path.mkdir(parents=True, exist_ok=True)
            report = {"plan": asdict(plan), "observed": self.events, "clock": "host", "training": training}
            validation = validate_timeline(report)
            (path / "validation_report.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
            (path / "stage_timeline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
