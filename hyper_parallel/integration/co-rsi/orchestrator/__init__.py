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

"""Bind the single-run preparation and search flow."""

import hashlib
import json
import math
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property, partial
from pathlib import Path
from uuid import uuid4

from corsi.orchestration.context import OrchestrationContext
from corsi.run.run_format import create_staged_run
from corsi.substrate.configuration import fields
from corsi.substrate.storage._archive_storage import read_regular
from library.common.orchestrators.default import DefaultOrchestrator

from agent import run_agent
from benchmark.settings import FINAL_STEPS, PRECISION_RTOL, validate_evaluation
from log import Progress, attempt_number
from recipe import performance_recipe
from task import DEFAULT_TIMEOUT, OptimizationTask
from util import ROOT, json_object, passed, render_prompt, require

from .runtime import VERIFIED, PerformanceRuntime


SINGLE_DEVICE = "prepare_single_device_check"
DISTRIBUTED = "prepare_distributed_check"
MAX_BASELINE_REPAIRS = 3
NORMAL_SEARCH_ENDINGS = {VERIFIED, "deadline", "attempt_limit"}


def normalize_config(config):
    return fields(config, {"target_mfu_percent": None})


def prepare(config, **requirements):
    return normalize_config(config), {}, False


class Orchestrator(DefaultOrchestrator):
    """Require a usable baseline before starting candidate search."""

    def run_experiment(self, task: OptimizationTask) -> int:
        """Own preparation, baseline registration and search under one run."""
        started = time.monotonic()
        task.output.mkdir(parents=True)
        progress = Progress(task.output)
        task_context = json.dumps(task.inputs, ensure_ascii=False, indent=2)
        preparation = Preparation(task_context, progress, partial(task.remaining, started))
        if task.time_budget_minutes is None:
            print("未指定时间预算，单次执行超时默认为 7 天。", flush=True)

        # 此时 Co-RSI 已持有 Run 的锁，准备产出的源码通过检查后才生成评测 recipe。
        def prepare_recipe(run_id: str):
            progress.run_id = run_id
            evaluation = preparation.prepare_evaluation_settings(task.source_root)
            remaining = preparation.remaining()
            if remaining == 0:
                raise TimeoutError("Time budget exhausted before search started")
            return performance_recipe(task, evaluation, remaining)

        try:
            with (
                progress.stage("task", task=task.inputs) as outcome,
                create_staged_run(prepare_recipe, run_dir=task.output / "run") as run,
            ):
                result = run.run()
                reason = result.get("reason")
                outcome["reason"] = reason
                selected = result.get("selected_version")
                if not selected or reason not in NORMAL_SEARCH_ENDINGS:
                    outcome["status"] = "failed"
                    return 1

                # 搜索结束原因决定何时审计，最终 Test 报告决定退出码。
                with progress.stage("verification", snapshot_id=selected) as verification:
                    report = run.audit(selected)
                    verification["report"] = report
                audit_passed = passed(report)
                outcome["status"] = "completed" if audit_passed else "failed"
                return 0 if audit_passed else 1
        except (InterruptedError, TimeoutError, ValueError) as error:
            print(str(error), flush=True)
            return 1

    def prepare_root(self, runtime, snapshot_id: str) -> dict:
        # TODO 这里是在哪来被调用
        """Bind the candidate that passes the preparation baseline."""
        inputs = runtime.tasks[0].public_input["task"]
        progress = Progress(Path(inputs["output"]), runtime.run_id)
        remaining = runtime.preparation_remaining if inputs["time_budget_minutes"] is not None else lambda: None
        task_context = json.dumps(inputs, ensure_ascii=False, indent=2)
        return Preparation(task_context, progress, remaining).bind_baseline(runtime, snapshot_id)

    def run(self, ctx: OrchestrationContext) -> dict:
        """用 Co-RSI 的串行搜索，注入性能评测和验收策略。"""
        return super().run(replace(ctx, runtime=PerformanceRuntime(ctx)))

    @staticmethod
    def attempt(policy, attempt, versions, history):
        with policy.progress.stage("attempt", attempt=attempt_number(attempt)) as result:
            DefaultOrchestrator.attempt(policy, attempt, versions, history)
            event = policy.terminal(attempt)
            result.update(parent=(event.get("parent") or {}).get("snapshot_id"),
                          accepted=event["status"] == "promoted", outcome=event["status"])


@dataclass(frozen=True)
class Preparation:
    task_context: str
    progress: Progress
    remaining: Callable[[], float | None]

    def bind_baseline(self, runtime, snapshot_id: str) -> dict:
        """Finish distributed preparation with a scored baseline."""
        # 基线用成功评分绑定实际执行的快照。修补版需要自己的快照和评测记录。
        source = self.progress.output / "source"
        for repairs in range(MAX_BASELINE_REPAIRS + 1):
            requested_id = f"prepare-baseline:{repairs}:{snapshot_id}"
            with self.progress.stage("baseline", snapshot_id=snapshot_id) as result:
                report = runtime.evaluate(requested_id, snapshot_id, "val")
                result["report"] = report
            if passed(report):
                replay = read_regular(self.progress.output, f"{DISTRIBUTED}/replay.json")
                precision = hashlib.sha256(replay).hexdigest()
                return dict(snapshot_id=snapshot_id, evaluation_id=report["evaluation_id"], precision_sha256=precision)
            if repairs == MAX_BASELINE_REPAIRS or runtime.stop_reason():
                raise ValueError(result.get("error", "Baseline evaluation failed"))
            self._stage(
                "prepare_baseline_repair", workspace=source,
                failure=json.dumps(result, ensure_ascii=False), snapshot_id=snapshot_id,
            )
            snapshot_id = runtime.capture_prepared_source(source)

    def prepare_evaluation_settings(self, source_root: Path) -> dict:
        """获取原生 HF 参考数据并交付通过精度对齐的候选源码。"""
        shutil.copytree(
            source_root, self.progress.output / "source", symlinks=True,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "hf_mfu_artifacts"),
        )
        # 原生 HF 只生成一次有效参考。后续分布式循环只训练适配版，直接对照这份证据。
        self._stage("baseline_hf", retry=True)
        settings = self._stage("prepare_model_analysis")
        self._stage("prepare_model_integration")
        self._stage(SINGLE_DEVICE, retry=True)
        self._stage(DISTRIBUTED, retry=True)
        return settings

    def _stage(self, name, *, retry=False, workspace=None, failure="无", **fields):
        output = self.progress.output
        while True:
            remaining = self.remaining()
            if remaining == 0:
                raise TimeoutError(f"Time budget exhausted during {name}")
            prompt = render_prompt(
                f"{name}.md", task=self.task_context, failure=failure,
                contract=ROOT / "README.md", final_steps=str(FINAL_STEPS),
            )
            session_id = str(uuid4())
            archive = output / "chat" / session_id
            try:
                with self.progress.stage(name, session_id=session_id, **fields) as result:
                    timeout = remaining or DEFAULT_TIMEOUT
                    if run_agent(workspace or output, prompt, archive=archive, role=name, timeout=timeout):
                        raise ValueError(f"Agent {name} failed: {archive / 'chat.jsonl'}")
                    if workspace is not None:
                        return None
                    value = self._validate_stage(name)
                    result["artifact_dir"] = str(output / name)
                    return value
            except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                if not retry:
                    raise
                failure = f"{error}. 失败会话：{session_id}"

    @cached_property
    def reference(self) -> dict:
        """Reuse the validated native HF result across distributed replays."""
        return reference_data(load_record(self.progress.output / "baseline_hf", "reference.json"))

    @cached_property
    def parallel(self) -> dict:
        """Reuse the pinned layout throughout this preparation."""
        return load_record(self.progress.output / "prepare_model_analysis", "parallel.json")

    def _validate_stage(self, name: str) -> dict | None:
        directory = self.progress.output / name
        if name == "baseline_hf":
            return self.reference
        if name == DISTRIBUTED:
            replay = load_record(directory, "replay.json")
            require(replay.get("parallel") == self.parallel, "Replay differs from recommended layout")
            return reference_data(replay, self.reference)
        if name == SINGLE_DEVICE:
            return validate_single_device(load_record(directory, "precision.json"))
        if name == "prepare_model_analysis":
            policy = dict(final_steps=FINAL_STEPS, profile_steps=2, forbid_eager=True,
                          loss_rtol=PRECISION_RTOL, grad_norm_rtol=PRECISION_RTOL)
            settings = dict(hardware=load_record(directory, "hardware.json"), policy=policy,
                            allocator_conf="", world_size=self.parallel.get("world_size"))
            validate_evaluation(settings)
            return settings
        return None


def load_record(directory: Path, name: str) -> dict:
    """Read a required structured artifact."""
    return json_object(read_regular(directory, name), str(directory / name))


def valid_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate_single_device(record: dict) -> None:
    """Require a verified single-card check or an explicit memory limit."""
    if record.get("status") == "OUT_OF_MEMORY":
        reason = record.get("reason")
        require(isinstance(reason, str) and reason.strip(), "Missing single-card OOM evidence")
        return
    require(record.get("forward_parity") is True, "Single-device forward parity failed")
    losses = record.get("smoke_loss")
    require(isinstance(losses, list) and len(losses) >= 2 and all(valid_number(v) for v in losses)
            and losses[-1] < losses[0], "Single-device smoke loss did not decrease")


def reference_data(record: dict, reference: dict | None = None) -> dict:
    """Check that reference or replay can support a complete comparison."""
    initial_state = record.get("initial_state")
    require(isinstance(initial_state, str) and initial_state, "Missing initial state digest")
    if reference is not None:
        require(initial_state == reference["initial_state"], "Initial state differs from HF")
    steps = record.get("steps")
    require(isinstance(steps, list) and len(steps) == FINAL_STEPS, f"Expected {FINAL_STEPS} reference steps")
    for index, step in enumerate(steps, start=1):
        require(isinstance(step, dict) and isinstance(step.get("input_hash"), str) and step["input_hash"],
                f"Missing step {index} input hash")
        require(all(valid_number(step.get(key)) for key in ("loss", "grad_norm", "learning_rate")),
                f"Invalid step {index} metrics")
        if reference is None:
            continue
        expected = reference["steps"][index - 1]
        for key in ("input_hash", "learning_rate"):
            require(step[key] == expected[key], f"Step {index}: {key} differs from HF")
        for key in ("loss", "grad_norm"):
            require(abs(step[key] - expected[key]) <= PRECISION_RTOL * abs(expected[key]),
                    f"Step {index}: {key} differs from HF beyond tolerance")
    return record
