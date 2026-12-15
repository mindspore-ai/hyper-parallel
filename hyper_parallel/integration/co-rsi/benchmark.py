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
import re
from pathlib import Path
from time import monotonic

from corsi.adapters.targets.command import LocalCommandTarget
from corsi.contracts.benchmark import (
    AdapterError, BenchmarkContext, BenchmarkPreparationContext, ExecutionResult, PreparedBenchmark, Task, TaskScore,
    metric, prepared_benchmark,
)
from corsi.substrate.configuration import fields, number
from corsi.substrate.storage._archive_storage import artifact_digest, read_regular

from config import (
    EVALUATION_SEED, LONG_VAL_STEPS, PERFORMANCE_WARMUP_STEPS, PRECISION_RTOL,
    PROFILE_STEPS, PROFILE_WARMUP_STEPS, SHORT_VAL_STEPS,
)
from experience import public_feedback
from prompts.checks import validate_evaluation
from prompts.adapter_protocol import AdapterInput, AdapterOutput, PrecisionReport
from util import json_object, require

__all__ = ["PerformanceBenchmark", "PerformanceTarget"]

_EXECUTION_ID = re.compile(r"evaluation:(?P<execution_hash>[0-9a-f]{64})")

def execution_profiles() -> dict[str, dict]:
    """Map framework roles to explicit task names and run instructions."""
    steps = list(range(1, LONG_VAL_STEPS + 1))
    short_steps = list(range(1, SHORT_VAL_STEPS + 1))
    return {
        "train": dict(name="capture_profile", steps=PROFILE_STEPS + PROFILE_WARMUP_STEPS, profile=True,
                      profiled_steps=PROFILE_STEPS, checked_steps=[], timed_steps=[]),
        "val": dict(name="measure_candidate", steps=SHORT_VAL_STEPS, profile=False,
                    checked_steps=short_steps, timed_steps=short_steps[PERFORMANCE_WARMUP_STEPS:]),
        "test": dict(name="verify_performance", steps=LONG_VAL_STEPS, profile=False,
                     checked_steps=steps, timed_steps=steps[PERFORMANCE_WARMUP_STEPS:]),
    }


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
        profiles = execution_profiles()
        identity = hashlib.sha256(
            json.dumps((config, profiles, PRECISION_RTOL, EVALUATION_SEED), sort_keys=True).encode(),
        ).hexdigest()
        tasks = [
            Task(profile["name"], identity, split,
                 dict(config, split=split, execution=profile, precision_rtol=PRECISION_RTOL), seed=EVALUATION_SEED)
            for split, profile in profiles.items()
        ]
        metrics = {
            "mfu_percent": metric("Causal MFU", "Useful training FLOPs / dense peak",
                                  failure_score=0, unit="percent", format="number"),
            "step_seconds": metric("Step time", "Mean timed step duration across the slowest ranks",
                                   failure_score=0, unit="s", format="number", direction="minimize"),
            "peak_device_memory_gib": metric("Peak device memory", "Maximum allocated device memory across ranks",
                                             failure_score=0, unit="GiB", format="number",
                                             direction="minimize", aggregation="max"),
            "peak_host_memory_gib": metric("Peak rank RSS", "Maximum per-rank host RSS, zero if incomplete",
                                           failure_score=0, unit="GiB", format="number",
                                           direction="minimize", aggregation="max"),
        }
        return prepared_benchmark(tasks=tasks, public_artifacts=[], private_artifacts=[],
                                  grader_id="hf-mfu-output-v15", runtime_id=identity,
                                  metrics=metrics, primary_metric="mfu_percent", execution={}, grading={})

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
        data, directory, documents = read_output(task, result)
        scores, feedback, rejection = score_output(task, self.settings, result["payload"], data, directory)
        artifacts = [self.context.write_artifact(name, raw) for name, raw in documents.items()]
        facts = dict(public_feedback=feedback, artifacts=artifacts)
        if rejection:
            raise AdapterError(rejection, facts=facts)
        return dict(scores=scores, **facts)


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
            response = json_object(result["output"], "adapter stdout")
        except ValueError:
            response = {}
        valid_response = bool(execution_id) and response.get("execution_id") == execution_id
        error = response.get("error") if valid_response else None
        failure = error.strip()[:800] if isinstance(error, str) else ""
        completed = result["status"] == "completed"
        if completed and valid_response and not failure:
            # Co-RSI 归档 Target 输出，命令 Target 另外保存原始 stdout 和 stderr。
            result["output"] = receipt
            return result
        fallback = (
            "Invalid adapter execution ID" if completed
            else "Adapter exited unsuccessfully without a structured error"
        )
        facts = dict(receipt, snapshot_id=snapshot_id, split=task.split, artifacts=result["artifacts"])
        raise AdapterError(failure or fallback, facts=facts)


def read_output(task: Task, result: ExecutionResult) -> tuple[AdapterOutput, Path, dict[str, bytes]]:
    """读取 adapter 产物，核对任务请求、执行身份和文件摘要。"""
    execution_id = result["payload"]["execution_id"]
    match = _EXECUTION_ID.fullmatch(execution_id) if isinstance(execution_id, str) else None
    require(match is not None, "Invalid managed execution ID")
    directory = Path(task.public_input["evidence_root"]) / match["execution_hash"]
    expected_files = {AdapterInput.filename, AdapterOutput.filename, "run.log"}
    if task.public_input["execution"]["profile"]:
        expected_files.add("profile")
    actual_files = {entry.name for entry in directory.iterdir()}
    require(actual_files == expected_files,
            f"Invalid benchmark layout: missing={sorted(expected_files - actual_files)}, "
            f"unexpected={sorted(actual_files - expected_files)}")
    documents = {name: read_regular(directory, name) for name in (AdapterInput.filename, AdapterOutput.filename)}
    names = ("task_id", "content_id", "repetition", "seed", "public_input", "execution_input")
    try:
        request = AdapterInput(**json_object(documents[AdapterInput.filename], AdapterInput.filename))
        expected = AdapterInput(snapshot_id=result["snapshot_id"], **{name: getattr(task, name) for name in names})
        output = AdapterOutput(
            **json_object(documents[AdapterOutput.filename], AdapterOutput.filename),
            request=expected, expected_execution_id=execution_id,
        )
    except TypeError as error:
        raise ValueError(f"Invalid adapter fields: {error}") from error
    for name in ("snapshot_id", *names):
        require(getattr(request, name) == getattr(expected, name), f"Archived request differs: {name}")
    for artifact in output.artifacts:
        raw = documents.get(artifact.path)
        actual = hashlib.sha256(raw).hexdigest() if raw is not None else artifact_digest(directory, artifact.path)
        require(actual == artifact.sha256, f"Artifact digest changed: {artifact.path}")
    return output, directory, documents


def score_output(
    task: Task, settings: dict, receipt: dict, data: AdapterOutput, directory: Path,
) -> tuple[dict[str, float], dict, str | None]:
    """所有 split 均提交完整数值，只有正式计时阶段提供 MFU 和步耗时。"""
    execution = task.public_input["execution"]
    feedback = public_feedback(execution, receipt, data, directory)
    measurements = feedback["measurements"]
    rejection = None
    if not execution["profile"]:
        timing, rejection = _score_timing(task, settings, data)
        measurements.update(timing)

    # Co-RSI 要求每个指标为有限数。实测耗时和 RSS 严格为正，缺测时以 0 占位。
    scores = dict(
        mfu_percent=measurements.get("observed_mfu_percent", 0.0),
        step_seconds=measurements.get("step_seconds", 0.0),
        peak_device_memory_gib=measurements["peak_device_allocated_bytes"] / 2**30,
        peak_host_memory_gib=(measurements["peak_rank_host_rss_bytes"] or 0) / 2**30,
    )
    return scores, feedback, rejection


def _score_timing(task: Task, settings: dict, data: AdapterOutput) -> tuple[dict, str | None]:
    """按已验证的最慢 rank 步时计算因果有效训练 MFU。"""
    times = data.step_seconds
    work = data.independent_work
    mean = sum(times) / len(times)
    # 全局步耗时取最慢 rank，MFU 分母使用参加训练的所有设备。
    peak = settings["hardware"]["peak_tflops_per_device"] * settings["world_size"] * 1e12
    score = number(100 * work.global_model_flops / (peak * mean), "MFU")
    rejection = _precision_failure(data.precision)
    # 精度状态独立于最终 MFU 门槛，低于门槛时仍保留实际精度结果。
    timing = dict(
        step_seconds=mean, tokens_per_second=work.global_model_tokens / mean,
        min_step_seconds=min(times), max_step_seconds=max(times), timed_step_count=len(times),
        precision_status="FAIL" if rejection else "PASS", observed_mfu_percent=score,
    )
    target = task.public_input["task"]["target_mfu_percent"]
    if not rejection and task.split == "test" and target is not None and score < target:
        rejection = f"Final MFU {score} is below target {target}"
    return timing, rejection


def _precision_failure(report: PrecisionReport) -> str | None:
    """Generate a grading rejection from the adapter's precision results."""
    for name in ("loss", "grad_norm", "initial_state", "learning_rate", "input_hashes"):
        if not getattr(report.checks, name):
            return f"Precision check did not pass: {name}"
    return "Precision failed" if report.status == "FAIL" else None
