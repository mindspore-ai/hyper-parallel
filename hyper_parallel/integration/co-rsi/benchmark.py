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

"""定义性能评测任务、候选执行入口及评分规则。"""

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
    EVALUATION_SEED, PERFORMANCE_WARMUP_STEPS, PRECISION_RTOL,
    PROFILE_STEPS, PROFILE_WARMUP_STEPS, VAL_STEPS,
)
from experience import public_feedback
from prompts.checks import validate_evaluation
from prompts.adapter_protocol import AdapterInput, AdapterOutput, PrecisionMeasurements
from util import json_object, require

__all__ = ["PerformanceBenchmark", "PerformanceTarget"]

_EXECUTION_ID = re.compile(r"evaluation:(?P<execution_hash>[0-9a-f]{64})")


def execution_profiles() -> dict[str, dict]:
    """指定 Profile 采集和统一 Val 的步数、精度检查与计时窗口。"""
    steps = list(range(1, VAL_STEPS + 1))
    return {
        "train": dict(name="capture_profile", steps=PROFILE_STEPS + PROFILE_WARMUP_STEPS, profile=True,
                      profiled_steps=PROFILE_STEPS, checked_steps=[], timed_steps=[]),
        "val": dict(name="measure_candidate", steps=VAL_STEPS, profile=False,
                    checked_steps=steps, timed_steps=steps[PERFORMANCE_WARMUP_STEPS:]),
    }


class PerformanceBenchmark:
    """根据固定的实验配置和实际执行证据计算性能指标。"""

    no_model = True

    @staticmethod
    def resolve_config(config: dict, *, base_dir: Path) -> dict:
        """校验评测配置的必需字段。"""
        return fields(config, {}, ("task", "precision_reference", "evaluation", "evidence_root"))

    @staticmethod
    def prepare(config: dict, context: BenchmarkPreparationContext) -> PreparedBenchmark:
        """注册 Profile、Val 和四项指标，用配置与执行策略共同确定评测身份。"""
        profiles = execution_profiles()
        # 在执行候选前固定 S3 参考值，仅将评测所需的公开参数传给适配器。
        path = Path(config["precision_reference"])
        replay = json_object(read_regular(path.parent, path.name), path.name)
        reference = dict(initial_state=replay["initial_state"], steps=replay["steps"])
        public = {key: config[key] for key in ("task", "evaluation", "evidence_root")}
        identity = hashlib.sha256(
            json.dumps((public, profiles, reference, PRECISION_RTOL, EVALUATION_SEED), sort_keys=True).encode(),
        ).hexdigest()
        tasks = [
            Task(profile["name"], identity, split,
                 dict(public, split=split, execution=profile), seed=EVALUATION_SEED)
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
            "peak_host_memory_gib": metric("Peak rank RSS", "Maximum measured per-rank host RSS",
                                           failure_score=0, unit="GiB", format="number",
                                           direction="minimize", aggregation="max"),
        }
        return prepared_benchmark(tasks=tasks, public_artifacts=[], private_artifacts=[],
                                  grader_id="hf-mfu-output-v18", runtime_id=identity,
                                  metrics=metrics, primary_metric="mfu_percent", execution={},
                                  grading=dict(precision_reference=reference))

    @classmethod
    def create(cls, prepared: PreparedBenchmark, context: BenchmarkContext) -> "PerformanceBenchmark":
        """从已注册的任务读取各阶段共用的评测设置。"""
        return cls(context, prepared["tasks"][0]["public_input"]["evaluation"],
                   prepared["conditions"]["grading"]["precision_reference"])

    def __init__(self, context: BenchmarkContext, settings: dict, reference: dict):
        """校验硬件和分配器配置，保存证据归档入口。"""
        validate_evaluation(settings)
        self.context = context
        self.settings = settings
        self.reference = reference

    def grade(self, task: Task, result: ExecutionResult, *, timeout: float) -> TaskScore:
        """读取证据、计算评分，并归档评分所用的原始文件。"""
        output, directory, raw_files = read_evidence(task, result)
        scores, feedback, rejection = score_output(
            task, self.settings, result["payload"], output, directory, self.reference,
        )
        # 即使精度或目标未通过，也归档评分实际使用的输入和输出。
        artifacts = [self.context.write_artifact(name, content) for name, content in raw_files.items()]
        facts = dict(public_feedback=feedback, artifacts=artifacts)
        if rejection:
            raise AdapterError(rejection, facts=facts)
        return dict(scores=scores, **facts)


class PerformanceTarget(LocalCommandTarget):
    """校验适配器响应，并向评分器传递框架确认的执行信息。"""

    def run_candidate(self, candidate, snapshot_id, task, *, timeout):
        """执行候选，核对响应身份并记录适配器摘要和耗时。"""
        try:
            adapter = read_regular(Path(candidate), "adapter.py")
        except (OSError, ValueError) as error:
            raise AdapterError(str(error), facts={"snapshot_id": snapshot_id}) from error
        started = monotonic()
        result = super().run_candidate(candidate, snapshot_id, task, timeout=timeout)
        execution_id = os.environ.get("CORSI_EXECUTION_ID", "")
        execution_info = dict(
            adapter_sha256=hashlib.sha256(adapter).hexdigest(),
            execution_id=execution_id, elapsed_seconds=monotonic() - started,
        )
        try:
            response = json_object(result["output"], "adapter stdout")
        except ValueError:
            response = {}
        # 仅采信执行 ID 与框架一致的响应，防止将其他执行的错误归到当前候选。
        valid_response = bool(execution_id) and response.get("execution_id") == execution_id
        error = response.get("error") if valid_response else None
        failure = error.strip()[:800] if isinstance(error, str) else ""
        completed = result["status"] == "completed"
        if completed and valid_response and not failure:
            # Co-RSI 归档 Target 输出，命令 Target 另外保存原始 stdout 和 stderr。
            result["output"] = execution_info
            return result
        fallback = (
            "Invalid adapter execution ID" if completed
            else "Adapter exited unsuccessfully without a structured error"
        )
        facts = dict(execution_info, snapshot_id=snapshot_id, split=task.split, artifacts=result["artifacts"])
        raise AdapterError(failure or fallback, facts=facts)


def read_evidence(task: Task, result: ExecutionResult) -> tuple[AdapterOutput, Path, dict[str, bytes]]:
    """读取 adapter 产物，核对任务请求、执行身份和文件摘要。"""
    execution_id = result["payload"]["execution_id"]
    match = _EXECUTION_ID.fullmatch(execution_id) if isinstance(execution_id, str) else None
    require(match is not None, "Invalid managed execution ID")
    directory = Path(task.public_input["evidence_root"]) / match["execution_hash"]
    _validate_directory(directory, task.public_input["execution"]["profile"])

    # 同一份字节用于解析、校验和归档，避免多次读取时内容发生变化。
    raw_files = {name: read_regular(directory, name) for name in (AdapterInput.filename, AdapterOutput.filename)}
    request_fields = ("task_id", "content_id", "repetition", "seed", "public_input", "execution_input")
    try:
        request = AdapterInput(**json_object(raw_files[AdapterInput.filename], AdapterInput.filename))
        expected = AdapterInput(
            snapshot_id=result["snapshot_id"],
            **{name: getattr(task, name) for name in request_fields},
        )
        output = AdapterOutput(
            **json_object(raw_files[AdapterOutput.filename], AdapterOutput.filename),
            request=expected, expected_execution_id=execution_id,
        )
    except TypeError as error:
        raise ValueError(f"Invalid adapter fields: {error}") from error
    for name in ("snapshot_id", *request_fields):
        require(getattr(request, name) == getattr(expected, name), f"Archived request differs: {name}")
    _validate_artifacts(directory, output, raw_files)
    return output, directory, raw_files


def _validate_directory(directory: Path, profile: bool) -> None:
    """核对本次评测的必需文件，允许生成额外产物。"""
    expected_files = {AdapterInput.filename, AdapterOutput.filename, "run.log"}
    if profile:
        expected_files.add("profile")
    actual_files = {entry.name for entry in directory.iterdir()}
    require(expected_files <= actual_files,
            f"Missing benchmark artifacts: {sorted(expected_files - actual_files)}")


def _validate_artifacts(directory: Path, output: AdapterOutput, raw_files: dict[str, bytes]) -> None:
    """复用已加载的文件内容，其余日志和采集文件直接从磁盘计算摘要。"""
    for artifact in output.artifacts:
        content = raw_files.get(artifact.path)
        if content is None:
            actual = artifact_digest(directory, artifact.path)
        else:
            actual = hashlib.sha256(content).hexdigest()
        require(actual == artifact.sha256, f"Artifact digest changed: {artifact.path}")


def score_output(
    task: Task, settings: dict, execution_info: dict, output: AdapterOutput, directory: Path, reference: dict,
) -> tuple[dict[str, float], dict, str | None]:
    """所有 split 均提交完整数值，只有正式计时阶段提供 MFU 和步耗时。"""
    execution = task.public_input["execution"]
    feedback = public_feedback(execution, execution_info, output, directory)
    measurements = feedback["measurements"]
    rejection = None
    if not execution["profile"]:
        timing, rejection = _score_timing(settings, output, reference)
        measurements.update(timing)

    # Train 只采集 Profile，MFU 和步耗时为占位值；所有 split 的内存均必须实测。
    scores = dict(
        mfu_percent=measurements.get("observed_mfu_percent", 0.0),
        step_seconds=measurements.get("step_seconds", 0.0),
        peak_device_memory_gib=measurements["peak_device_allocated_bytes"] / 2**30,
        peak_host_memory_gib=measurements["peak_rank_host_rss_bytes"] / 2**30,
    )
    return scores, feedback, rejection


def _score_timing(settings: dict, output: AdapterOutput, reference: dict) -> tuple[dict, str | None]:
    """按已验证的最慢 rank 步时计算因果有效训练 MFU。"""
    times = output.step_seconds
    work = output.independent_work
    mean_step_seconds = sum(times) / len(times)
    # 全局步耗时取最慢 rank，MFU 分母使用参加训练的所有设备。
    peak_flops = settings["hardware"]["peak_tflops_per_device"] * settings["world_size"] * 1e12
    mfu_percent = number(100 * work.global_model_flops / (peak_flops * mean_step_seconds), "MFU")
    rejection = _precision_failure(output.precision, reference)
    # 精度状态独立于最终 MFU 门槛，低于门槛时仍保留实际精度结果。
    timing = dict(
        step_seconds=mean_step_seconds, tokens_per_second=work.global_model_tokens / mean_step_seconds,
        min_step_seconds=min(times), max_step_seconds=max(times), timed_step_count=len(times),
        precision_status="FAIL" if rejection else "PASS", observed_mfu_percent=mfu_percent,
    )
    return timing, rejection


def _precision_failure(actual: PrecisionMeasurements, reference: dict) -> str | None:
    """逐步核对 S3 参考值，返回首个不一致的字段及实测值。"""
    if actual.initial_state != reference["initial_state"]:
        return "Initial state differs from S3"
    for step in actual.steps:
        expected = reference["steps"][step.step - 1]
        for name in ("input_hash", "learning_rate", "loss", "grad_norm"):
            measured = getattr(step, name)
            baseline = expected[name]
            if name in ("loss", "grad_norm"):
                # 仅损失和梯度范数允许相对误差，参考值为零时须完全相等。
                if abs(measured - baseline) <= PRECISION_RTOL * abs(baseline):
                    continue
            elif measured == baseline:
                continue
            return f"Step {step.step}: {name} differs from S3 (expected {baseline}, got {measured})"
    return None
