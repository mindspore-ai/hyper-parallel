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
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

from corsi.contracts.models import AttemptStatus, AttemptSummary, Stage
from corsi.contracts.validation import InvalidEvaluationResult, InvalidOperatorOutput
from corsi.kernel.execution.supervisor import ExecutionFailed
from corsi.orchestration.context import OrchestrationContext
from corsi.run.run_format import create_staged_run
from corsi.substrate.configuration import fields
from corsi.substrate.json_io import load_json_strict
from corsi.substrate.metering.llm_meter import BudgetExhausted
from corsi.substrate.storage._archive_storage import read_regular
from corsi.substrate.storage.snapshot_store import ScopeViolation

from agent import run_agent
from benchmark.settings import FINAL_STEPS, PRECISION_RTOL, EvaluationSettings
from log import Progress
from recipe import PerformanceRecipe
from task import DEFAULT_TIMEOUT, OptimizationTask
from util import ROOT, render_prompt, require

from .runtime import PerformanceRuntime, passed


def normalize_config(config: dict) -> dict:
    """Resolve the optional search stop target."""
    return fields(config, {"target_mfu_percent": None})


def prepare(config: dict, **requirements) -> tuple:
    """Return the search configuration without additional artifacts."""
    return normalize_config(config), {}, False


class Orchestrator:
    """Require a usable baseline before starting candidate search."""

    def run_experiment(self, task: OptimizationTask) -> int:
        """Own preparation, baseline registration and search under one run."""
        started = time.monotonic()
        inputs = task.inputs()
        task.output.mkdir(parents=True)
        progress = Progress(task.output)
        directory = task.output / "run"
        if task.time_budget_minutes is None:
            print("未指定时间预算，单次执行超时默认为 7 天。", flush=True)

        # 此时 Co-RSI 已持有 Run 的锁，准备产出的源码通过检查后才生成评测 recipe。
        def prepare_recipe(run_id: str):
            progress.run_id = run_id
            evaluation = Preparation(task, inputs, started, progress).prepare_evaluation_settings()
            return PerformanceRecipe(task, inputs, evaluation, directory, task.remaining(started)).resolve()

        try:
            with progress.stage("task", task=inputs) as outcome:
                with create_staged_run(prepare_recipe, run_dir=directory,
                                       cancelled=lambda: task.remaining(started) == 0) as run:
                    return self._run_and_verify_search(run, task, progress, outcome)
        except (InterruptedError, TimeoutError, ValueError) as error:
            print(str(error), flush=True)
            return 1

    @staticmethod
    def _run_and_verify_search(run, task: OptimizationTask, progress: Progress, outcome: dict) -> int:
        result = run.run()
        outcome["reason"] = result.get("reason")
        selected = result.get("selected_version")
        if not selected:
            outcome["status"] = "failed"
            return 1
        if task.target_mfu_percent is not None:
            accepted = result.get("acceptance_passed") is True
        elif result["reason"] in {"deadline", "attempt_limit"}:
            # 纯时间预算任务在搜索后审计最终快照，目标任务由搜索内的长测提前验收。
            with progress.stage("verification", snapshot_id=selected) as verification:
                report = run.audit(selected)
                verification.update(progress.evaluation(report))
                accepted = passed(report)
        else:
            accepted = False
        outcome["status"] = "completed" if accepted else "failed"
        return 0 if accepted else 1

    def prepare_root(self, runtime, snapshot_id: str) -> dict:
        """Bind the candidate that passes the preparation baseline."""
        return asdict(Preparation.for_runtime(runtime).bind_baseline(runtime, snapshot_id))

    def run(self, ctx: OrchestrationContext) -> dict:
        """Co-RSI 的搜索入口，直接使用准备阶段已登记的正式基线。"""
        return self.search_candidates(ctx)

    def search_candidates(self, ctx: OrchestrationContext) -> dict:
        """串行选择、分析、优化和评测候选。"""
        runtime = ctx.runtime
        policy = PerformanceRuntime(ctx)
        baseline = policy.evaluate("baseline", ctx.root, "val")
        if not passed(baseline):
            return policy.finish(policy.stop_reason() or "baseline_failed", [])
        versions = [ctx.root]
        history = []
        # 通过运行时恢复已提交轮次，避免重新选择父版本或生成同一轮候选。
        checkpoint_method = "default"
        start, state = runtime.import_round(checkpoint_method, rescore="versions")
        if state:
            versions, history = state["versions"], state["history"]
        for index in policy.rounds(checkpoint_method, start):
            attempt = f"attempt-{index}"
            event = runtime.terminal(attempt)
            if event is None:
                if not runtime.started(attempt):
                    stop = policy.stop_reason()
                    if stop:
                        return policy.finish(stop, versions)
                runtime.start(attempt)
                try:
                    self.attempt(policy, attempt, versions, history)
                except BudgetExhausted as exc:
                    return policy.finish(str(exc), versions)
                except (
                    ExecutionFailed,
                    InvalidOperatorOutput,
                    InvalidEvaluationResult,
                    ScopeViolation,
                ) as exc:
                    runtime.fail(attempt, str(exc))
                event = runtime.terminal(attempt)
            policy.record_experience(event)
            if event["status"] == "promoted":
                versions.append(event["candidate"]["snapshot_id"])
            history.append(
                AttemptSummary(
                    attempt,
                    (event.get("parent") or {}).get("snapshot_id"),
                    (event.get("candidate") or {}).get("snapshot_id"),
                    AttemptStatus(event["status"]),
                    event["status"],
                    Stage(event["stage"]) if "stage" in event else None,
                )
            )
            runtime.commit_round(checkpoint_method, index, dict(versions=versions, history=history), versions)
        return policy.finish(policy.stop_reason() or "attempt_limit", versions)

    @staticmethod
    def attempt(policy: PerformanceRuntime, attempt: str, versions: list[str],
                history: list[AttemptSummary]) -> None:
        """Record one search iteration and its decision."""
        with policy.progress.iteration(attempt) as result:
            Orchestrator._attempt(policy, attempt, versions, history)
            event = policy.runtime.terminal(attempt)
            result.update(
                parent=(event.get("parent") or {}).get("snapshot_id"),
                accepted=event["status"] == "promoted",
                outcome=event["status"],
            )

    @staticmethod
    def _attempt(policy: PerformanceRuntime, attempt: str, versions: list[str],
                 history: list[AttemptSummary]) -> None:
        """Select, profile, diagnose, optimize and score one candidate."""
        runtime = policy.runtime
        ctx = runtime.context(attempt)
        ops = runtime.operators
        choice = policy.call(
            ops.select,
            key=f"{attempt}:select",
            stage_input=dict(
                attempt=attempt,
                versions=runtime.versions(versions),
                history=tuple(history),
                ctx=ctx,
            ),
        )
        parent = choice.parent_id
        report = policy.call(
            ops.rollout,
            key=f"{attempt}:rollout",
            stage_input=runtime.rollout_input(attempt, parent, ctx),
        )
        common = dict(attempt=attempt, parent=parent, ctx=ctx)
        diagnosis = policy.call(ops.diagnose, key=f"{attempt}:diagnose", stage_input=dict(common, report=report))
        mutation = policy.call(
            ops.optimize,
            key=f"{attempt}:optimize",
            stage_input=dict(common, diagnosis=diagnosis, history=tuple(history)),
        )
        candidate = mutation["snapshot_id"]
        if candidate is None and "benchmark_tool_artifacts" not in mutation:
            runtime.finish_attempt(attempt, "no_change", "No actual diff", parent=parent)
            return
        if candidate is not None:
            runtime.record_candidate(attempt, parent, mutation, report)
        check = policy.call(
            ops.filter,
            key=f"{attempt}:filter",
            stage_input=dict(common, mutation=mutation, report=report, history=tuple(history)),
        )
        if not check.accepted:
            runtime.finish_attempt(attempt, "rejected_filter", check.reason, parent=parent, candidate=candidate)
            return
        if candidate is None:
            runtime.finish_attempt(attempt, "no_change", "No actual diff", parent=parent)
            return
        child_report, parent_report = policy.gate_reports(attempt, parent, candidate)
        decision = policy.call(
            ops.gate,
            key=f"{attempt}:gate",
            stage_input=dict(common, child_report=child_report, parent_report=parent_report),
        )
        runtime.conclude_gate(
            attempt,
            parent,
            candidate,
            decision,
            (parent_report, child_report),
            accept=decision.accepted,
        )


@dataclass(frozen=True)
class PreparedBaseline:
    """A candidate paired with the score and evidence that qualified it."""

    snapshot_id: str
    evaluation_id: str
    precision_sha256: str


@dataclass(frozen=True)
class Preparation:
    task: OptimizationTask
    inputs: dict
    started: float
    progress: Progress

    @classmethod
    def for_runtime(cls, runtime) -> "Preparation":
        """Continue preparation after the Benchmark becomes available."""
        inputs = runtime.tasks[0].public_input["task"]
        paths = {"model_dir", "source_root", "constraints_file", "output"}
        task = OptimizationTask(**{key: Path(value) if key in paths and value is not None else value
                                  for key, value in inputs.items() if key != "constraints"})
        remaining = runtime.preparation_remaining()
        started = time.monotonic()
        if remaining is not None and task.time_budget_minutes is not None:
            started -= task.time_budget_minutes * 60 - remaining
        return cls(task, inputs, started, Progress(task.output, runtime.run_id))

    def bind_baseline(self, runtime, snapshot_id: str) -> PreparedBaseline:
        """Finish distributed preparation with a scored baseline."""
        # 基线用成功评分绑定实际执行的快照。修补版需要自己的快照和评测记录。
        max_repairs = 3
        for completed_repairs in range(max_repairs + 1):
            requested_id = f"prepare-baseline:{completed_repairs}:{snapshot_id}"
            with self.progress.stage("baseline", snapshot_id=snapshot_id) as result:
                report = runtime.evaluate(requested_id, snapshot_id, "val")
                result.update(self.progress.evaluation(report))
            if passed(report):
                directory = self.task.output / "prepare_distributed_check"
                precision = hashlib.sha256(read_regular(directory, "replay.json")).hexdigest()
                return PreparedBaseline(snapshot_id, report["evaluation_id"], precision)
            if completed_repairs == max_repairs or runtime.stop_reason():
                raise ValueError(result.get("error", "Baseline evaluation failed"))
            revision = self._single_device_inputs_digest()
            self._repair_baseline(snapshot_id, result)
            self._align(recheck_single=self._single_device_inputs_digest() != revision)
            snapshot_id = runtime.capture_prepared_source(self.task.output / "source")
        raise AssertionError("Unreachable baseline retry state")

    def _repair_baseline(self, snapshot_id: str, failure: dict) -> None:
        session_id = str(uuid4())
        with self.progress.stage("prepare_baseline_repair", snapshot_id=snapshot_id, session_id=session_id):
            remaining = self.task.remaining(self.started)
            prompt = render_prompt("benchmark_repair.md", failure=json.dumps(failure, ensure_ascii=False))
            run_agent(
                self.task.output / "source", prompt, chat_root=self.task.output / "chat",
                role="prepare_baseline_repair", timeout=DEFAULT_TIMEOUT if remaining is None else remaining,
                session_id=session_id,
            )

    def prepare_evaluation_settings(self) -> dict:
        """获取原生 HF 参考数据并交付通过精度对齐的候选源码。"""
        shutil.copytree(
            self.task.source_root, self.task.output / "source", symlinks=True,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "hf_mfu_artifacts"),
        )
        # 原生 HF 只生成一次有效参考。后续分布式循环只训练适配版，直接对照这份证据。
        self._stage("baseline_hf", self._reference, retry=True)
        hardware = self._stage("prepare_model_analysis", self._hardware)
        self._stage("prepare_model_integration", self._integration)
        self._align()
        settings = evaluation_settings(hardware)
        layout = load_record(self.task.output / "prepare_model_analysis", "parallel.json")
        settings["world_size"] = layout["world_size"]
        return settings

    def _align(self, *, recheck_single: bool = True) -> None:
        while True:
            if recheck_single:
                self._stage("prepare_single_device_check", self._single_device, retry=True)
            revision = self._single_device_inputs_digest()
            self._stage("prepare_distributed_check", self._distributed, retry=True)
            if self._single_device_inputs_digest() == revision:
                return
            # 分布式修补可能改变单卡已验证的实现。先补测单卡，再用最终版本重放分布式。
            self.progress.write("prepare_single_device_check", "invalidated", reason="training_inputs_changed")
            recheck_single = True

    def _single_device_inputs_digest(self) -> str:
        """记录单卡结论依赖的模型源码、训练入口和配方。"""
        source = self.task.output / "source"
        paths = {
            *source.glob("*.py"),
            *(source / "hyper_parallel").rglob("*.py"),
            *(source / "recipes").rglob("*"),
        }
        paths.discard(source / "adapter.py")
        digest = hashlib.sha256()
        for path in sorted(paths):
            if path.is_file() and "__pycache__" not in path.parts:
                digest.update(path.relative_to(source).as_posix().encode() + b"\0")
                digest.update(hashlib.sha256(path.read_bytes()).digest())
        return digest.hexdigest()

    def _stage(self, name, verify, *, retry=False):
        directory = self.task.output / name
        directory.mkdir(exist_ok=True)
        error = "无"
        while True:
            timeout = self.task.remaining(self.started)
            if timeout == 0:
                raise TimeoutError(f"Time budget exhausted during {name}")
            session_id = str(uuid4())
            prompt = render_prompt(
                f"{name}.md", task=self.task.prompt_context(self.inputs), failure=error,
                contract=ROOT / "README.md", final_steps=str(FINAL_STEPS),
            )
            try:
                with self.progress.stage(name, session_id=session_id) as result:
                    run_agent(
                        self.task.output, prompt, chat_root=self.task.output / "chat", role=name,
                        timeout=DEFAULT_TIMEOUT if timeout is None else timeout, session_id=session_id,
                    )
                    value = verify(directory)
                    result["artifact_dir"] = str(directory)
                    return value
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                if not retry:
                    raise
                error = f"{exc}. 失败会话：{session_id}"

    def _reference(self, directory: Path) -> dict:
        return reference_data(load_record(directory, "reference.json"))

    def _hardware(self, directory: Path) -> dict:
        config = load_record(directory, "hardware.json")
        EvaluationSettings.from_dict(evaluation_settings(config))
        parallel = load_record(directory, "parallel.json")
        require(type(parallel.get("world_size")) is int and parallel["world_size"] > 0,
                "Recommended layout must declare a positive world_size")
        return config

    def _integration(self, directory: Path) -> None:
        source = self.task.output / "source"
        compile(read_regular(source, "adapter.py"), str(source / "adapter.py"), "exec")
        require(load_record(directory, "layout.json").get("status") == "PASS", "Layout pin did not pass")

    def _single_device(self, directory: Path) -> None:
        record = load_record(directory, "precision.json")
        if record.get("status") == "OUT_OF_MEMORY":
            require(isinstance(record.get("reason"), str) and record["reason"].strip(), "Missing single-card OOM evidence")
            return
        require(record.get("forward_parity") is True, "Single-device forward parity failed")
        losses = record.get("smoke_loss")
        require(isinstance(losses, list) and len(losses) >= 2 and all(valid_number(v) for v in losses)
                and losses[-1] < losses[0], "Single-device smoke loss did not decrease")

    def _distributed(self, directory: Path) -> None:
        reference = self._reference(self.task.output / "baseline_hf")
        parallel = load_record(self.task.output / "prepare_model_analysis", "parallel.json")
        candidate = reference_data(load_record(directory, "replay.json"))
        require(candidate.get("parallel") == parallel, "Replay differs from recommended layout")
        require(candidate["initial_state"] == reference["initial_state"], "Initial state differs from HF")
        for index, (expected, actual) in enumerate(zip(reference["steps"], candidate["steps"]), 1):
            for key in ("input_hash", "learning_rate"):
                require(expected[key] == actual[key], f"Step {index}: {key} differs from HF")
            for key in ("loss", "grad_norm"):
                require(abs(actual[key] - expected[key]) <= PRECISION_RTOL * abs(expected[key]),
                        f"Step {index}: {key} exceeds {PRECISION_RTOL:.0%} relative tolerance")


def evaluation_settings(hardware: dict) -> dict:
    """Construct settings in memory, using one protocol for all snapshots."""
    return dict(
        allocator_conf="",
        hardware=hardware,
        policy=dict(final_steps=FINAL_STEPS, loss_rtol=PRECISION_RTOL, grad_norm_rtol=PRECISION_RTOL, forbid_eager=True, profile_steps=2),
    )


def load_record(directory: Path, name: str) -> dict:
    """Read a required structured artifact."""
    record = load_json_strict(read_regular(directory, name))
    require(isinstance(record, dict), f"Expected an object in {directory / name}")
    return record


def valid_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def reference_data(record: dict) -> dict:
    """Check that reference or replay can support a complete comparison."""
    require(isinstance(record.get("initial_state"), str) and record["initial_state"], "Missing initial state digest")
    steps = record.get("steps")
    require(isinstance(steps, list) and len(steps) == FINAL_STEPS, f"Expected {FINAL_STEPS} reference steps")
    for number, step in enumerate(steps, 1):
        require(isinstance(step, dict) and isinstance(step.get("input_hash"), str) and step["input_hash"],
                f"Missing step {number} input hash")
        for key in ("loss", "grad_norm", "learning_rate"):
            require(valid_number(step.get(key)), f"Invalid step {number} {key}")
    return record
