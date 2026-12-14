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
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from corsi.adapters.targets.command import LocalCommandTarget
from corsi.contracts.benchmark import (
    AdapterError, BenchmarkContext, BenchmarkPreparationContext, ExecutionResult, PreparedBenchmark, Task, TaskScore,
    metric, prepared_benchmark,
)
from corsi.substrate.configuration import fields, number
from corsi.substrate.json_io import load_json_strict, write_json_atomic
from corsi.substrate.storage._archive_storage import read_regular

from agent import run_agent
from data.evidence import (
    SHA256, AdapterResponse, ExecutionEvidence, PrecisionCheckFailed, ProfileEvidence, ProfileFeedback,
)
from data.plan import EvaluationPlan
from data.recipe import BenchmarkConfig, BenchmarkInput
from util import render_prompt, require


@dataclass(frozen=True)
class AdapterRevision:
    path: str
    sha256: str

    def verify(self) -> None:
        path = Path(self.path)
        data = read_regular(path.parent, path.name)
        require(hashlib.sha256(data).hexdigest() == self.sha256, "Adapter content changed")


def current_adapter(directory: Path, original: AdapterRevision) -> AdapterRevision:
    try:
        data = read_regular(directory, "benchmark-adapter.json")
    except FileNotFoundError:
        return original
    return AdapterRevision(**load_json_strict(data))


def promote_adapter(directory: Path, revision: AdapterRevision) -> None:
    write_json_atomic(directory / "benchmark-adapter.json", asdict(revision))


def repair_adapter(chat_root: Path, failure: dict) -> AdapterRevision:
    session_id = str(uuid4())
    previous = AdapterRevision(**failure["adapter"])
    archive = chat_root / session_id
    archive.mkdir(parents=True, mode=0o700)
    path = archive / "failure.json"
    write_json_atomic(path, failure)
    prompt = render_prompt("benchmark_repair.md", adapter=previous.path, failure=path)
    with TemporaryDirectory() as temporary:
        workspace = Path(temporary)
        try:
            run_agent(workspace, prompt, chat_root=chat_root, role="benchmark_repair",
                      timeout=None, session_id=session_id)
            output = archive / "outputs" / "adapter.py"
            data = read_regular(output.parent, output.name)
            compile(data, str(output), "exec")
            digest = hashlib.sha256(data).hexdigest()
            require(digest != previous.sha256, "Repair did not change the adapter")
        except (OSError, SyntaxError, ValueError) as error:
            raise AdapterError(f"Benchmark repair failed: {error}", retryable=True,
                               facts=dict(failure, repair_error=str(error))) from error
    return AdapterRevision(str(output), digest)


class BenchmarkRejected(ValueError):
    """A completed measurement did not meet an evaluation threshold."""


class PerformanceTarget(LocalCommandTarget):
    """Retry adapter or evidence failures for any Benchmark task."""

    repaired_adapter: AdapterRevision | None = None

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        value = fields(config, {}, ("command", "adapter_sha256", "chat_root"))
        command = super().normalize_config({"command": value["command"]}, base_dir=base_dir)
        digest = value["adapter_sha256"]
        require(isinstance(digest, str) and SHA256.fullmatch(digest) is not None, "Invalid adapter digest")
        require(len(command["command"]) == 2, "Expected Python and adapter path")
        return dict(value, **command)

    def execute_with_recovery(self, snapshot_id, task, *, timeout, previous_failures):
        started = time.monotonic()
        failure = next((item for item in reversed(previous_failures) if item.get("adapter")), None)
        self.repaired_adapter = None
        try:
            if failure is not None:
                self.repaired_adapter = repair_adapter(Path(self.config["chat_root"]), failure)
            return self.execute(snapshot_id, task, timeout=timeout - (time.monotonic() - started))
        finally:
            self.repaired_adapter = None

    def run_candidate(self, candidate, snapshot_id, task, *, timeout):
        python, original = self.config["command"]
        revision = self.repaired_adapter or current_adapter(
            self.directory, AdapterRevision(original, self.config["adapter_sha256"]),
        )
        revision.verify()
        target = LocalCommandTarget(self.directory, {"command": [python, revision.path]})
        result = target.run_candidate(candidate, snapshot_id, task, timeout=timeout)

        log = self.directory / result["artifacts"][0]["path"]
        receipt = load_json_strict(log.read_bytes())
        receipt["adapter"] = asdict(revision)
        write_json_atomic(log, receipt)
        reference = result["artifacts"][0]
        reference["sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
        result["result_artifacts"] = {"adapter-log": reference}

        try:
            if result["status"] != "completed" and not result["output"]:
                raise ValueError("Adapter exited unsuccessfully")
            check_evidence(task, result["output"], snapshot_id, execution_id=os.environ.get("CORSI_EXECUTION_ID"))
            require(result["status"] == "completed", "Adapter exited unsuccessfully")
        except (BenchmarkRejected, PrecisionCheckFailed):
            # Complete measurements with an unmet threshold are grade results.
            return result
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise AdapterError(str(error), retryable=True, facts={
                "adapter": asdict(revision), "error": str(error), "log": str(log),
                "snapshot_id": snapshot_id, "split": task.split, "artifacts": result["artifacts"],
            }) from error

        if self.repaired_adapter is not None:
            promote_adapter(self.directory, revision)
        return result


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
        task_file = Path(config["task_file"])
        task = load_json_strict(read_regular(task_file.parent, task_file.name))
        adapter = Path(config["adapter_file"])
        adapter_bytes = read_regular(adapter.parent, adapter.name)
        require(hashlib.sha256(adapter_bytes).hexdigest() == config["adapter_sha256"], "Adapter content changed")
        inputs = dict(alignment=False, task=task, plan=config["plan"], evidence_root=config["evidence_root"])
        identity = hashlib.sha256(adapter_bytes + json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        tasks = [Task(split, identity, split, BenchmarkInput(**inputs, split=split), seed=42)
                 for split in ("train", "val", "test")]
        metrics = {"mfu_percent": metric("Causal MFU", "Useful training FLOPs / dense peak",
                                         failure_score=0, unit="percent", format="number")}
        return prepared_benchmark(tasks=tasks, public_artifacts=[], private_artifacts=[],
                                  grader_id="hf-mfu-evidence-v9", runtime_id=identity,
                                  metrics=metrics, execution={}, grading={})

    @classmethod
    def create(cls, prepared: PreparedBenchmark, context: BenchmarkContext) -> "PerformanceBenchmark":
        """Bind the grader to Co-RSI's evidence archive."""
        return cls(context)

    def __init__(self, context: BenchmarkContext):
        self.context = context

    def grade(self, task: Task, result: ExecutionResult, *, timeout: float) -> TaskScore:
        """Check trial identity and register the score and artifact digests."""
        receipt = load_json_strict(self.context.read_execution_artifact(result, "adapter-log"))
        revision = AdapterRevision(**receipt["adapter"])
        revision.verify()
        evidence, score, feedback = check_evidence(task, result["payload"], result["snapshot_id"])
        feedback["adapter_sha256"] = revision.sha256
        artifacts = {name: self.context.write_artifact(name, data) for name, data in evidence.documents.items()}
        if "precision.json" in artifacts:
            feedback["precision"]["report"] = artifacts["precision.json"]["path"]
        return dict(scores={"mfu_percent": score}, public_feedback=feedback, artifacts=list(artifacts.values()))


def check_evidence(task: Task, payload, snapshot_id: str, *,
                   execution_id: str | None = None) -> tuple[ExecutionEvidence, float, dict]:
    """Validate the same evidence contract before retry and during grading."""
    response_id = AdapterResponse.from_payload(payload).execution_id
    require(execution_id is None or response_id == execution_id, "Adapter returned a different execution ID")
    directory = Path(task.public_input["evidence_root"]) / response_id
    evidence = ExecutionEvidence.from_path(directory)
    evidence.validate_identity(task.split, response_id, snapshot_id)
    require(evidence.manifest.get("verification", False) == task.public_input.get("verification", False),
            "Verification mode mismatch")
    evidence.verify_artifacts()
    evidence.validate_request(task, snapshot_id)
    evidence.validate_workload(task.public_input["task"])
    score, feedback = _score(task, evidence)
    return evidence, score, feedback


def _score(task: Task, evidence: ExecutionEvidence) -> tuple[float, dict]:
    measurement = evidence.measurement
    if isinstance(measurement, ProfileEvidence):
        plan = EvaluationPlan.from_dict(task.public_input["plan"])
        profiled_steps = evidence.manifest.get("profiled_steps")
        require(isinstance(profiled_steps, list) and len(profiled_steps) >= plan.policy.profile_steps
                and all(type(step) is int and step > 0 for step in profiled_steps)
                and len(set(profiled_steps)) == len(profiled_steps), "Missing profiled steps")
        for rank in evidence.manifest["ranks"]:
            require({str(step) for step in profiled_steps} <= rank["microbatch_hashes"].keys(),
                    f"Missing profiled-step input hashes for rank {rank['rank']}")
        profile = ProfileFeedback(directory=str(evidence.directory), summary=measurement.summary,
                                  profile_artifacts=measurement.artifacts)
        return 0.0, {"profiles": [profile]}
    else:
        status = measurement.precision_status
        if status == "FAIL":
            raise BenchmarkRejected(f"Precision failed: {task.split}")
        require(status == "PASS", f"Incomplete precision report: {task.split}")

        plan = EvaluationPlan.from_dict(task.public_input["plan"])
        timing_split = "test" if task.public_input.get("verification", False) else task.split
        seconds = measurement.mean_step_seconds(plan.timed_steps(timing_split))
        evidence.validate_precision(plan, timing_split)
        peak = plan.peak_flops(measurement.world_size)
        mfu = number(100 * measurement.global_model_flops / (peak * seconds), "MFU")
        target = task.public_input["task"]["target_mfu_percent"]
        if task.split == "test" and target is not None and mfu < target:
            raise BenchmarkRejected(f"Final MFU {mfu} is below target {target}")
        return mfu, dict(mfu_percent=mfu, step_seconds=seconds, precision=dict(status=status))
