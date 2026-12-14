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

"""Prepare the Train, Val and Test tasks and grade their evidence."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from corsi.contracts.benchmark import (
    AdapterError, BenchmarkContext, BenchmarkPreparationContext, ExecutionResult, PreparedBenchmark, Task, TaskScore,
    metric, prepared_benchmark,
)
from corsi.substrate.configuration import fields, number
from corsi.substrate.json_io import load_json_strict

from benchmark.evidence import (
    AdapterResponse, ExecutionEvidence, PrecisionCheckFailed, ProfileEvidence, ProfileFeedback,
)
from .settings import BenchmarkConfig, BenchmarkInput, EvaluationSettings
from util import require


class PerformanceBenchmark:
    """Identify the evaluation inputs and score MFU from execution evidence."""

    no_model = True

    @staticmethod
    def resolve_config(config: dict, *, base_dir: Path) -> dict:
        """Validate the benchmark configuration fields."""
        return fields(config, {}, BenchmarkConfig.__required_keys__)

    @staticmethod
    def prepare(config: BenchmarkConfig, context: BenchmarkPreparationContext) -> PreparedBenchmark:
        """Register the splits and compute the benchmark identity."""
        inputs = dict(task=config["task"], evaluation=config["evaluation"],
                      evidence_root=config["evidence_root"], hf_reference=config["hf_reference"])
        profiles = config["executions"]
        identity = hashlib.sha256(json.dumps((inputs, profiles), sort_keys=True).encode()).hexdigest()
        tasks = [
            Task(profile["name"], identity, split,
                 BenchmarkInput(**inputs, split=split, execution=profile), seed=42)
            for split, profile in profiles.items()
        ]
        metrics = {"mfu_percent": metric("Causal MFU", "Useful training FLOPs / dense peak",
                                         failure_score=0, unit="percent", format="number")}
        return prepared_benchmark(tasks=tasks, public_artifacts=[], private_artifacts=[],
                                  grader_id="hf-mfu-evidence-v12", runtime_id=identity,
                                  metrics=metrics, execution={}, grading={})

    @classmethod
    def create(cls, prepared: PreparedBenchmark, context: BenchmarkContext) -> "PerformanceBenchmark":
        """Bind the grader to Co-RSI's evidence archive."""
        return cls(context)

    def __init__(self, context: BenchmarkContext):
        self.context = context

    def grade(self, task: Task, result: ExecutionResult, *, timeout: float) -> TaskScore:
        """Check trial identity and register the score and artifact digests."""
        receipt = load_json_strict(self.context.read_execution_artifact(result, "adapter-receipt"))
        evaluation = read_evaluation(task, result["payload"], result["snapshot_id"], receipt["execution_id"])
        feedback = evaluation.feedback(receipt)
        artifacts = [self.context.write_artifact(name, data)
                     for name, data in evaluation.evidence.documents.items()]
        # 精度不通过时仍归档实测值，框架把它记作评测失败，Gate 不会使用该 MFU 晋级。
        if evaluation.assessment.rejection is not None:
            raise AdapterError(evaluation.assessment.rejection, retryable=False, facts={
                "public_feedback": feedback, "artifacts": artifacts,
            })
        return dict(scores={"mfu_percent": evaluation.assessment.score},
                    public_feedback=feedback, artifacts=artifacts)


@dataclass(frozen=True)
class Assessment:
    """记录是否具备有效评分。实测值由评测结果统一发布。"""

    score: float
    step_seconds: float | None = None
    precision_status: str | None = None
    rejection: str | None = None
    profile: ProfileFeedback | None = None


@dataclass(frozen=True)
class Evaluation:
    """将已校验的原始证据和评分判定绑定到同一次测量。"""

    evidence: ExecutionEvidence
    assessment: Assessment
    execution_name: str
    allocator_conf: str

    def feedback(self, receipt: dict) -> dict:
        """为日志和经验生成一份统一的测量字段，并保留各 rank 明细。"""
        memory = self.evidence.memory_summary(self.allocator_conf)
        host = self.evidence.host_memory_summary()
        manifest = self.evidence.manifest
        measured = self.assessment
        measurements = dict(
            execution_name=self.execution_name,
            world_size=manifest["world_size"],
            allocator_conf=self.allocator_conf,
            peak_device_allocated_bytes=memory["peak_allocated_bytes"],
            peak_device_reserved_bytes=memory["peak_reserved_bytes"],
            peak_rank_host_rss_bytes=host["peak_rank_rss_bytes"],
            elapsed_seconds=receipt["elapsed_seconds"],
            adapter_sha256=receipt["adapter_sha256"],
            **{key: manifest["workload"][key] for key in ("gbs", "mbs", "seq")},
        )
        feedback = dict(measurements=measurements, device_memory_by_rank=memory["by_rank"],
                        host_rss_by_rank=host["by_rank"])
        if measured.profile is not None:
            measurements["profiled_step_count"] = len(manifest["profiled_steps"])
            feedback["profiles"] = [measured.profile]
        else:
            timings = self.evidence.measurement.step_seconds
            measurements.update(
                step_seconds=measured.step_seconds,
                tokens_per_second=manifest["independent_work"]["global_model_tokens"] / measured.step_seconds,
                min_step_seconds=min(timings),
                max_step_seconds=max(timings),
                timed_step_count=len(timings),
                precision_status=measured.precision_status,
                observed_mfu_percent=measured.score,
            )
        return feedback


def read_evaluation(task: Task, payload, snapshot_id: str, execution_id: str) -> Evaluation:
    """先确认请求、快照、证据和资源口径一致，再解释测量结果。"""
    response_id = AdapterResponse.from_payload(payload).execution_id
    require(response_id == execution_id, "Adapter returned a different execution ID")
    directory = Path(task.public_input["evidence_root"]) / response_id
    evidence = ExecutionEvidence.from_path(directory, profile=task.public_input["execution"]["profile"])
    evidence.validate_identity(task.split, response_id, snapshot_id)
    require(evidence.manifest.get("verification", False) == task.public_input.get("verification", False),
            "Verification mode mismatch")
    evidence.verify_artifacts()
    evidence.validate_request(task, snapshot_id)
    evidence.validate_workload(task.public_input["task"])
    expected_world = task.public_input["evaluation"]["world_size"]
    require(evidence.manifest["world_size"] == expected_world,
            f"Measured world size differs from the requested {expected_world} ranks")
    return Evaluation(evidence, _assess(task, evidence), task.public_input["execution"]["name"],
                      task.public_input["evaluation"]["allocator_conf"])


def _assess(task: Task, evidence: ExecutionEvidence) -> Assessment:
    measurement = evidence.measurement
    execution = task.public_input["execution"]
    if isinstance(measurement, ProfileEvidence):
        profiled_steps = evidence.manifest.get("profiled_steps")
        require(isinstance(profiled_steps, list) and len(profiled_steps) >= execution["profiled_steps"]
                and all(type(step) is int and step > 0 for step in profiled_steps)
                and len(set(profiled_steps)) == len(profiled_steps), "Missing profiled steps")
        for rank in evidence.manifest["ranks"]:
            require({str(step) for step in profiled_steps} <= rank["microbatch_hashes"].keys(),
                    f"Missing profiled-step input hashes for rank {rank['rank']}")
        profile = ProfileFeedback(directory=str(evidence.directory), summary=measurement.summary,
                                  profile_artifacts=measurement.artifacts)
        return Assessment(0.0, profile=profile)

    status = measurement.precision_status
    require(status in ("PASS", "FAIL"), f"Incomplete precision report: {task.split}")
    settings = EvaluationSettings.from_dict(task.public_input["evaluation"])
    seconds = measurement.mean_step_seconds(execution["timed_steps"])
    peak = settings.peak_flops(measurement.world_size)
    mfu = number(100 * measurement.global_model_flops / (peak * seconds), "MFU")
    rejection = None
    try:
        evidence.validate_precision(settings, execution["checked_steps"])
        if status == "FAIL":
            raise PrecisionCheckFailed(f"Precision failed: {task.split}")
    except PrecisionCheckFailed as error:
        status = "FAIL"
        rejection = str(error)
    target = task.public_input["task"]["target_mfu_percent"]
    if rejection is None and task.split == "test" and target is not None and mfu < target:
        rejection = f"Final MFU {mfu} is below target {target}"
    return Assessment(mfu, step_seconds=seconds, precision_status=status, rejection=rejection)
