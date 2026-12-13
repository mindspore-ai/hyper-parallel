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
from pathlib import Path

from corsi.contracts.benchmark import (
    BenchmarkContext, BenchmarkPreparationContext, ExecutionResult, PreparedBenchmark, Task, TaskScore,
    metric, prepared_benchmark,
)
from corsi.substrate.configuration import fields, number
from corsi.substrate.json_io import load_json_strict
from corsi.substrate.storage._archive_storage import read_regular

from data.evidence import AdapterResponse, ExecutionEvidence, ProfileEvidence, ProfileFeedback
from data.plan import EvaluationPlan
from data.recipe import BenchmarkConfig, BenchmarkInput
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
        task_file = Path(config["task_file"])
        task = load_json_strict(read_regular(task_file.parent, task_file.name))
        adapter = Path(config["adapter_file"])
        adapter_bytes = read_regular(adapter.parent, adapter.name)
        inputs = dict(alignment=False, task=task, plan=config["plan"], evidence_root=config["evidence_root"])
        identity = hashlib.sha256(adapter_bytes + json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        tasks = [Task(split, identity, split, BenchmarkInput(**inputs, split=split), seed=42)
                 for split in ("train", "val", "test")]
        metrics = {"mfu_percent": metric("Causal MFU", "Useful training FLOPs / dense peak",
                                         failure_score=0, unit="percent", format="number")}
        return prepared_benchmark(tasks=tasks, public_artifacts=[], private_artifacts=[],
                                  grader_id="hf-mfu-evidence-v8", runtime_id=identity,
                                  metrics=metrics, execution={}, grading={})

    @classmethod
    def create(cls, prepared: PreparedBenchmark, context: BenchmarkContext) -> "PerformanceBenchmark":
        """Bind the grader to Co-RSI's evidence archive."""
        return cls(context)

    def __init__(self, context: BenchmarkContext):
        self.context = context

    def grade(self, task: Task, result: ExecutionResult, *, timeout: float) -> TaskScore:
        """Check trial identity and register the score and artifact digests."""
        execution_id = AdapterResponse.from_payload(result["payload"]).execution_id
        directory = Path(task.public_input["evidence_root"]) / execution_id
        evidence = ExecutionEvidence.from_path(directory)
        evidence.validate_identity(task.split, execution_id, result["snapshot_id"])
        evidence.verify_artifacts()
        score, feedback = _score(task, evidence)
        artifacts = {name: self.context.write_artifact(name, data) for name, data in evidence.documents.items()}
        if "precision.json" in artifacts:
            feedback["precision"]["report"] = artifacts["precision.json"]["path"]
        return dict(scores={"mfu_percent": score}, public_feedback=feedback, artifacts=list(artifacts.values()))


def _score(task: Task, evidence: ExecutionEvidence) -> tuple[float, dict]:
    measurement = evidence.measurement
    if isinstance(measurement, ProfileEvidence):
        profile = ProfileFeedback(directory=str(evidence.directory), summary=measurement.summary,
                                  profile_artifacts=measurement.artifacts)
        return 0.0, {"profiles": [profile]}
    else:
        status = measurement.precision_status
        require(status == "PASS", f"Precision failed: {task.split}")

        plan = EvaluationPlan.from_dict(task.public_input["plan"])
        seconds = measurement.mean_step_seconds(plan.timed_steps(task.split))
        peak = plan.peak_flops(measurement.world_size)
        mfu = number(100 * measurement.global_model_flops / (peak * seconds), "MFU")
        target = task.public_input["task"]["target_mfu_percent"]
        require(task.split != "test" or target is None or mfu >= target, f"Final MFU {mfu} is below target {target}")
        return mfu, dict(mfu_percent=mfu, step_seconds=seconds, precision=dict(status=status))
