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

"""Expose the benchmark and its managed adapter target."""

import hashlib
import json
import os
from pathlib import Path
from time import monotonic

from corsi.adapters.targets.command import LocalCommandTarget
from corsi.contracts.benchmark import (
    AdapterError, BenchmarkContext, BenchmarkPreparationContext, ExecutionResult, PreparedBenchmark, Task, TaskScore,
    metric, prepared_benchmark,
)
from corsi.substrate.configuration import fields
from corsi.substrate.storage._archive_storage import read_regular

from .evidence import read_evidence
from .scoring import score_evidence
from .settings import execution_profiles, validate_evaluation

__all__ = ["PerformanceBenchmark", "PerformanceTarget"]


class PerformanceBenchmark:
    """Identify the evaluation inputs and score MFU from execution evidence."""

    no_model = True

    @staticmethod
    def resolve_config(config: dict, *, base_dir: Path) -> dict:
        """Validate the benchmark configuration fields."""
        return fields(config, {}, ("task", "hf_reference", "evaluation", "evidence_root"))

    @staticmethod
    def prepare(config: dict, context: BenchmarkPreparationContext) -> PreparedBenchmark:
        """Register the splits and compute the benchmark identity."""
        profiles = execution_profiles(config["evaluation"])
        identity = hashlib.sha256(json.dumps((config, profiles), sort_keys=True).encode()).hexdigest()
        tasks = [
            Task(profile["name"], identity, split,
                 dict(config, split=split, execution=profile), seed=42)
            for split, profile in profiles.items()
        ]
        metrics = {"mfu_percent": metric("Causal MFU", "Useful training FLOPs / dense peak",
                                         failure_score=0, unit="percent", format="number")}
        return prepared_benchmark(tasks=tasks, public_artifacts=[], private_artifacts=[],
                                  grader_id="hf-mfu-evidence-v13", runtime_id=identity,
                                  metrics=metrics, execution={}, grading={})

    @classmethod
    def create(cls, prepared: PreparedBenchmark, context: BenchmarkContext) -> "PerformanceBenchmark":
        """Bind the grader to the shared benchmark settings."""
        return cls(context, prepared["tasks"][0]["public_input"]["evaluation"])

    def __init__(self, context: BenchmarkContext, settings: dict):
        validate_evaluation(settings)
        self.context = context
        self.settings = settings

    def grade(self, task: Task, result: ExecutionResult, *, timeout: float) -> TaskScore:
        """读取证据、计算评分，并归档评分所用的原始文件。"""
        evidence = read_evidence(task, result)
        score, feedback, rejection = score_evidence(task, self.settings, result["payload"], evidence)
        artifacts = [self.context.write_artifact(name, raw) for name, raw in evidence.documents.items()]
        facts = dict(public_feedback=feedback, artifacts=artifacts)
        if rejection:
            raise AdapterError(rejection, facts=facts)
        return dict(scores={"mfu_percent": score}, **facts)


class PerformanceTarget(LocalCommandTarget):
    """Check the adapter response and return the trusted execution identity."""

    def run_candidate(self, candidate, snapshot_id, task, *, timeout):
        try:
            adapter = read_regular(Path(candidate), "adapter.py")
        except (OSError, ValueError) as error:
            raise AdapterError(str(error), facts={"snapshot_id": snapshot_id}) from error
        started = monotonic()
        result = super().run_candidate(candidate, snapshot_id, task, timeout=timeout)
        execution_id = os.environ.get("CORSI_EXECUTION_ID", "")
        receipt = dict(
            adapter_sha256=hashlib.sha256(adapter).hexdigest(),
            execution_id=execution_id, elapsed_seconds=monotonic() - started,
        )
        try:
            response = json.loads(result["output"])
        except ValueError:
            response = {}
        if not execution_id or not isinstance(response, dict) or response.get("execution_id") != execution_id:
            response = {}
        error = response.get("error")
        failure = error.strip()[:800] if isinstance(error, str) else ""
        completed = result["status"] == "completed"
        if completed and response and not failure:
            # Co-RSI 归档 Target 输出，命令 Target 另外保存原始 stdout 和 stderr。
            result["output"] = receipt
            return result
        fallback = "Invalid adapter execution ID" if completed else "Adapter exited unsuccessfully without a structured error"
        facts = dict(receipt, snapshot_id=snapshot_id, split=task.split, artifacts=result["artifacts"])
        raise AdapterError(failure or fallback, facts=facts)
