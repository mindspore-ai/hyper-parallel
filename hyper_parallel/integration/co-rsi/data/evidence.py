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

"""Adapter responses and evidence for one measurement."""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

from corsi.substrate.configuration import integer, number
from corsi.substrate.json_io import load_json_strict
from corsi.substrate.storage._archive_storage import artifact_digest, read_regular

from util import require

EXECUTION_ID = re.compile(r"evaluation:[0-9a-f]{64}")
SHA256 = re.compile(r"[0-9a-f]{64}")


class ProfileFeedback(TypedDict):
    directory: str
    summary: str | dict
    profile_artifacts: list[str]


@dataclass(frozen=True)
class AdapterResponse:
    execution_id: str
    record: dict = field(repr=False)

    @classmethod
    def from_payload(cls, payload: str | bytes) -> "AdapterResponse":
        record = load_json_strict(payload)
        require(isinstance(record, dict), "Expected an adapter response object")
        execution_id = record.get("execution_id")
        require(isinstance(execution_id, str) and EXECUTION_ID.fullmatch(execution_id) is not None,
                "Expected a Co-RSI evaluation execution_id")
        return cls(execution_id, record)


@dataclass(frozen=True)
class ProfileEvidence:
    summary: str | dict
    artifacts: list[str]


@dataclass(frozen=True)
class TimingEvidence:
    precision_report: dict = field(repr=False)
    timed_steps: list[int]
    step_seconds: list[float]
    profiler_during_timing: bool
    world_size: int
    global_model_flops: float

    @property
    def precision_status(self) -> str:
        return self.precision_report["status"]

    def mean_step_seconds(self, expected_steps: list[int]) -> float:
        require(self.timed_steps == expected_steps and len(self.step_seconds) == len(expected_steps)
                and not self.profiler_during_timing, "Invalid timing window")
        return sum(self.step_seconds) / len(expected_steps)


@dataclass(frozen=True)
class ExecutionEvidence:
    directory: Path
    split: str
    execution_id: str
    snapshot_id: str
    files: dict[str, str]
    documents: dict[str, bytes]
    measurement: ProfileEvidence | TimingEvidence
    manifest: dict = field(repr=False)

    @classmethod
    def from_path(cls, directory: Path) -> "ExecutionEvidence":
        directory = Path(directory)
        documents = {"evidence.json": read_regular(directory, "evidence.json")}
        data = load_json_strict(documents["evidence.json"])
        require(isinstance(data, dict), "Expected an execution evidence object")
        split = data.get("split")
        require(split in ("train", "val", "test"), "Invalid evidence split")
        execution_id, snapshot_id = data.get("execution_id"), data.get("snapshot_id")
        require(isinstance(execution_id, str) and isinstance(snapshot_id, str), "Missing execution or snapshot ID")
        artifacts = data.get("artifacts")
        require(isinstance(artifacts, list), "Expected evidence.artifacts to be a list")
        files = {}
        for artifact in artifacts:
            require(isinstance(artifact, dict), "Expected an evidence artifact object")
            name, digest = artifact.get("path"), artifact.get("sha256")
            require(isinstance(name, str) and bool(name) and name not in files, "Invalid or duplicate artifact path")
            require(isinstance(digest, str) and SHA256.fullmatch(digest) is not None, f"Invalid artifact digest: {name}")
            files[name] = digest
        if split == "train":
            profiles, summary = data.get("profile_artifacts"), data.get("profile_summary")
            require(isinstance(summary, (str, dict)) and bool(summary), "Missing profile summary")
            require(isinstance(profiles, list) and bool(profiles)
                    and all(isinstance(name, str) and name in files for name in profiles), "Missing profile evidence")
            measurement = ProfileEvidence(summary, profiles)
        else:
            require("precision.json" in files, "Missing precision report in evidence manifest")
            report = read_regular(directory, "precision.json")
            documents["precision.json"] = report
            precision = load_json_strict(report)
            require(isinstance(precision, dict) and isinstance(precision.get("status"), str),
                    "Missing precision report status")
            steps, seconds = data.get("timed_steps"), data.get("step_seconds")
            profiler = data.get("profiler_during_timing")
            work = data.get("independent_work")
            require(isinstance(steps, list) and all(type(step) is int for step in steps), "Invalid timed steps")
            require(isinstance(seconds, list), "Expected evidence.step_seconds to be a list")
            require(type(profiler) is bool, "Expected evidence.profiler_during_timing to be a boolean")
            require(isinstance(work, dict), "Expected evidence.independent_work to be an object")
            measurement = TimingEvidence(
                precision_report=precision,
                timed_steps=steps,
                step_seconds=[number(value, "step time") for value in seconds],
                profiler_during_timing=profiler,
                world_size=integer(data.get("world_size"), "world size", 1),
                global_model_flops=number(work.get("global_model_flops"), "useful FLOPs"),
            )
        return cls(directory, split, execution_id, snapshot_id, files, documents, measurement, data)

    def validate_identity(self, split: str, execution_id: str, snapshot_id: str) -> None:
        require((self.split, self.execution_id, self.snapshot_id) == (split, execution_id, snapshot_id),
                "Trial identity mismatch")

    def verify_artifacts(self) -> None:
        for name, digest in self.files.items():
            data = self.documents.get(name)
            actual = hashlib.sha256(data).hexdigest() if data is not None else artifact_digest(self.directory, name)
            require(actual == digest, f"Artifact digest changed: {name}")
