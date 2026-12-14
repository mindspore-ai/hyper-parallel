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
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TypedDict

from corsi.contracts.benchmark import Task
from corsi.substrate.configuration import integer, number, text
from corsi.substrate.json_io import load_json_strict
from corsi.substrate.storage._archive_storage import artifact_digest, read_regular

from util import require
from .settings import EvaluationSettings

EXECUTION_ID = re.compile(r"evaluation:[0-9a-f]{64}")
SHA256 = re.compile(r"[0-9a-f]{64}")


class PrecisionCheckFailed(ValueError):
    """A recorded precision comparison failed."""


class ProfileFeedback(TypedDict):
    directory: str
    summary: str | dict
    profile_artifacts: list[str]


@dataclass(frozen=True)
class AcceptanceResult:
    """Persist acceptance independently of the candidate's Val score."""

    snapshot_id: str
    passed: bool
    evaluation_id: str
    reason: str | None = None

    @staticmethod
    def key(snapshot_id: str) -> str:
        return f"acceptance:{snapshot_id}"

    @classmethod
    def from_record(cls, record: dict | None) -> "AcceptanceResult | None":
        if record is None:
            return None
        require(type(record.get("passed")) is bool, "Invalid acceptance flag")
        return cls(text(record.get("snapshot_id"), "acceptance.snapshot_id"), record["passed"],
                   text(record.get("evaluation_id"), "acceptance.evaluation_id"), record.get("reason"))

    def to_record(self) -> dict:
        return asdict(self)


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

    @classmethod
    def from_dict(cls, data: dict, files: dict[str, str]) -> "ProfileEvidence":
        profiles, summary = data.get("profile_artifacts"), data.get("profile_summary")
        require(isinstance(summary, (str, dict)) and bool(summary), "Missing profile summary")
        require(isinstance(profiles, list) and bool(profiles)
                and all(isinstance(name, str) and name in files for name in profiles), "Missing profile evidence")
        summary_bytes = json.dumps(summary, ensure_ascii=False).encode()
        require(len(summary_bytes) <= 64 * 1024, "Profile summary exceeds 64 KiB")
        return cls(summary, profiles)


@dataclass(frozen=True)
class TimingEvidence:
    precision_report: dict = field(repr=False)
    timed_steps: list[int]
    step_seconds: list[float]
    profiler_during_timing: bool
    world_size: int
    global_model_flops: float

    @classmethod
    def from_dict(cls, data: dict, precision: dict) -> "TimingEvidence":
        require(isinstance(precision, dict) and isinstance(precision.get("status"), str),
                "Missing precision report status")
        steps, seconds = data.get("timed_steps"), data.get("step_seconds")
        require(isinstance(steps, list) and all(type(step) is int for step in steps), "Invalid timed steps")
        require(isinstance(seconds, list), "Expected evidence.step_seconds to be a list")
        profiler = data.get("profiler_during_timing")
        require(type(profiler) is bool, "Expected evidence.profiler_during_timing to be a boolean")
        work = data.get("independent_work")
        require(isinstance(work, dict), "Expected evidence.independent_work to be an object")
        require(work.get("convention") == "causal_useful_training", "Invalid useful FLOPs convention")
        require(work.get("derived_from_reported_mfu") is False, "Useful FLOPs must be independently derived")
        text(work.get("derivation"), "independent_work.derivation")
        number(work.get("global_model_tokens"), "independent_work.global_model_tokens")
        return cls(
            precision, steps, [number(value, "step time") for value in seconds], profiler,
            integer(data.get("world_size"), "world size", 1),
            number(work.get("global_model_flops"), "useful FLOPs"),
        )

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
    def from_path(cls, directory: Path, *, profile: bool) -> "ExecutionEvidence":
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
        require("request.json" in files, "Missing request in evidence manifest")
        documents["request.json"] = read_regular(directory, "request.json")
        if profile:
            measurement = ProfileEvidence.from_dict(data, files)
        else:
            require("precision.json" in files, "Missing precision report in evidence manifest")
            report = read_regular(directory, "precision.json")
            documents["precision.json"] = report
            measurement = TimingEvidence.from_dict(data, load_json_strict(report))
        return cls(directory, split, execution_id, snapshot_id, files, documents, measurement, data)

    def validate_identity(self, split: str, execution_id: str, snapshot_id: str) -> None:
        require((self.split, self.execution_id, self.snapshot_id) == (split, execution_id, snapshot_id),
                "Trial identity mismatch")

    def validate_request(self, task: Task, snapshot_id: str) -> None:
        request = load_json_strict(self.documents["request.json"])
        require(isinstance(request, dict), "Expected an archived execution request")
        expected = dict(snapshot_id=snapshot_id, task_id=task.task_id, content_id=task.content_id,
                        repetition=task.repetition, seed=task.seed, public_input=task.public_input,
                        execution_input=task.execution_input)
        # 对照框架本次传入的请求，避免拿另一版本或另一组输入的报告参与评分。
        for name, value in expected.items():
            require(name in request and request[name] == value, f"Archived request differs: {name}")

    def verify_artifacts(self) -> None:
        for name, digest in self.files.items():
            data = self.documents.get(name)
            actual = hashlib.sha256(data).hexdigest() if data is not None else artifact_digest(self.directory, name)
            require(actual == digest, f"Artifact digest changed: {name}")

    def validate_workload(self, task: dict) -> None:
        """Match all participating ranks to the requested training workload."""
        workload = self.manifest.get("workload")
        require(isinstance(workload, dict), "Missing workload evidence")
        for name in ("gbs", "mbs", "seq"):
            require(type(workload.get(name)) is int and workload[name] == task[name],
                    f"Workload differs from task: {name}")
        world_size = integer(self.manifest.get("world_size"), "world size", 1)
        require(self.manifest.get("engaged") is True, "All ranks must participate")
        ranks = self.manifest.get("ranks")
        require(isinstance(ranks, list) and len(ranks) == world_size, "Missing rank completion records")
        seen = set()
        # 每个 rank 都必须完成并记录输入哈希，避免仅计部分设备或更换工作负载。
        for rank in ranks:
            require(isinstance(rank, dict), "Invalid rank evidence")
            index = integer(rank.get("rank"), "rank", 0)
            require(index < world_size and index not in seen, "Invalid or duplicate rank")
            seen.add(index)
            require(rank.get("completed") is True, f"Rank {index} did not complete")
            hashes = rank.get("microbatch_hashes")
            require(isinstance(hashes, dict) and bool(hashes), f"Missing input hashes for rank {index}")
            for step, values in hashes.items():
                require(isinstance(values, list) and bool(values), f"Missing microbatch hashes at step {step}")
                require(all(isinstance(value, str) and SHA256.fullmatch(value) is not None for value in values),
                        f"Invalid input hash for rank {index}, step {step}")
            if isinstance(self.measurement, TimingEvidence):
                required_steps = {str(step) for step in self.measurement.timed_steps}
                require(required_steps <= hashes.keys(), f"Missing timed-step input hashes for rank {index}")
        if isinstance(self.measurement, TimingEvidence):
            self._validate_rank_timings(ranks)

    def memory_summary(self, allocator_conf: str) -> dict:
        """Aggregate the largest device peak across all validated ranks."""
        by_rank = {}
        for record in self.manifest["ranks"]:
            rank = record["rank"]
            memory = record.get("memory")
            require(isinstance(memory, dict), f"Missing memory evidence for rank {rank}")
            require(memory.get("allocator_conf") == allocator_conf, f"Allocator config differs for rank {rank}")
            allocated = integer(memory.get("peak_allocated_bytes"), f"rank {rank} peak allocated", 1)
            reserved = integer(memory.get("peak_reserved_bytes"), f"rank {rank} peak reserved", allocated)
            by_rank[str(rank)] = dict(peak_allocated_bytes=allocated, peak_reserved_bytes=reserved)
        return dict(
            allocator_conf=allocator_conf,
            by_rank=by_rank,
            peak_allocated_bytes=max(record["peak_allocated_bytes"] for record in by_rank.values()),
            peak_reserved_bytes=max(record["peak_reserved_bytes"] for record in by_rank.values()),
        )

    def host_memory_summary(self) -> dict:
        """Aggregate peak worker RSS only when every rank has reported it."""
        by_rank = {}
        for record in self.manifest["ranks"]:
            value = record.get("peak_host_rss_bytes")
            if value is not None:
                rank = record["rank"]
                by_rank[str(rank)] = integer(value, f"rank {rank} peak host RSS", 1)
        peak = max(by_rank.values()) if len(by_rank) == self.manifest["world_size"] else None
        return dict(peak_rank_rss_bytes=peak, by_rank=by_rank)

    def _validate_rank_timings(self, ranks: list[dict]) -> None:
        measurement = self.measurement
        for step, seconds in zip(measurement.timed_steps, measurement.step_seconds):
            rank_times = []
            for rank in ranks:
                timings = rank.get("step_seconds")
                require(isinstance(timings, dict), f"Missing timings for rank {rank['rank']}")
                rank_times.append(number(timings.get(str(step)), f"rank {rank['rank']} step {step}"))
            # MFU 使用最慢 rank 的耗时，防止把单个较快设备的时间作为全局时间。
            require(math.isclose(seconds, max(rank_times), rel_tol=1e-9), f"Invalid slowest-rank timing: step {step}")

    def validate_precision(self, settings: EvaluationSettings, checked_steps: list[int]) -> None:
        """Require structured precision coverage and the requested tolerances."""
        report = self.measurement.precision_report
        require(report.get("checked_steps") == checked_steps, "Incomplete precision step coverage")
        tolerances = report.get("tolerances")
        require(isinstance(tolerances, dict), "Missing precision tolerances")
        require(tolerances.get("loss_rtol") == settings.loss_rtol
                and tolerances.get("grad_norm_rtol") == settings.grad_norm_rtol,
                "Precision tolerances differ from the request")
        checks = report.get("checks")
        require(isinstance(checks, dict), "Missing precision checks")
        for name in ("loss", "grad_norm", "initial_state", "learning_rate", "input_hashes"):
            passed = checks.get(name)
            require(type(passed) is bool, f"Missing precision check result: {name}")
            if not passed:
                raise PrecisionCheckFailed(f"Precision check did not pass: {name}")
