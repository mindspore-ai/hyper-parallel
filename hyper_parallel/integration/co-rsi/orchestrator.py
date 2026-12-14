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

"""Orchestrate performance optimization and profile reuse."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

from corsi.contracts.models import CachedRollout, Decision, OperatorContext, RolloutPlan, TrainTask, VersionSummary
from corsi.orchestration.context import OrchestrationContext
from corsi.contracts.validation import InvalidEvaluationResult, InvalidOperatorOutput, OperatorConfigurationError
from corsi.kernel.execution.supervisor import ExecutionFailed
from corsi.substrate.configuration import fields, number
from corsi.substrate.json_io import load_json_strict
from corsi.substrate.metering.llm_meter import BudgetExhausted
from corsi.substrate.storage._archive_storage import read_regular
from library.common.operators.gate.simple_hillclimb_gate import SimpleHillclimbGate
from library.common.operators.rollout.cached_failure_sampler import CachedFailureSampler
from library.common.orchestrators.default import DefaultOrchestrator

from data.delivery import OPTIMIZATION_REPORT
from data.evidence import AcceptanceResult
from log import Progress, attempt_number
from util import require


def passed(report: dict) -> bool:
    """Check that every planned evaluation completed successfully."""
    return bool(report.get("complete")) and report["valid"] == report["planned"]


def normalize_config(config: dict) -> dict:
    """Resolve the optional search stop target."""
    return fields(config, {"target_mfu_percent": None})


def prepare(config: dict, **requirements) -> tuple:
    """Return the search configuration without additional artifacts."""
    return normalize_config(config), {}, False


class PerformanceGate(SimpleHillclimbGate):
    """Compare formal Val scores with a relative MFU improvement margin."""

    def __init__(self, noise_fraction: float):
        super().__init__(strict=True)
        self.noise_fraction = number(noise_fraction, "noise_fraction", inclusive=True)

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        value = fields(config, {}, ("noise_fraction",))
        return {"noise_fraction": cls(**value).noise_fraction}

    def decide(self, candidate_val, parent_val, ctx):
        if ctx.config["primary_metric"] != "mfu_percent" or ctx.config["direction"] != "maximize":
            raise OperatorConfigurationError("Performance gate requires maximizing MFU")

        comparison = super().decide(candidate_val, parent_val, ctx)
        parent = parent_val["metrics"]["mfu_percent"]
        candidate = candidate_val["metrics"]["mfu_percent"]
        threshold = Decimal(str(parent)) * (1 + Decimal(str(self.noise_fraction)))
        accepted = comparison.accepted and Decimal(str(candidate)) > threshold
        return Decision(accepted, json.dumps({
            "metric": "mfu_percent",
            "parent": parent,
            "candidate": candidate,
            "noise_fraction": self.noise_fraction,
            "required_mfu_exclusive": float(threshold),
            "accepted": accepted,
        }, sort_keys=True))


class Orchestrator(DefaultOrchestrator):
    """Require a usable baseline before starting candidate search."""

    def run(self, ctx: OrchestrationContext) -> dict:
        """Run the default search with the MFU stopping and cache policies."""
        return super().run(replace(ctx, runtime=PerformanceRuntime(ctx)))

    @staticmethod
    def attempt(runtime: "PerformanceRuntime", attempt: str, versions: list, history: list) -> None:
        """Record each try, including failures before a candidate exists."""
        with runtime.progress.iteration(attempt) as result:
            DefaultOrchestrator.attempt(runtime, attempt, versions, history)
            event = runtime.terminal(attempt)
            result.update(
                parent=(event.get("parent") or {}).get("snapshot_id"),
                accepted=event["status"] == "promoted",
                outcome=event["status"],
            )


class PerformanceRuntime:
    """Apply MFU stop and cached validation rules to the built-in search."""

    def __init__(self, ctx: OrchestrationContext):
        self.runtime = ctx.runtime
        output = Path(self.runtime.tasks[0].public_input["task"]["output"])
        self.progress = Progress(output, self.runtime.run_id)
        self.target = ctx.config["target_mfu_percent"]
        self.accepted_snapshot: str | None = None

    def __getattr__(self, name):
        # 默认编排仍负责算子调用和恢复，这里仅覆盖本集成的验证与晋级策略。
        return getattr(self.runtime, name)

    def rounds(self, method: str, start: int) -> Iterator[int]:
        """Let the task deadline or MFU target bound the search."""
        return self.runtime.rounds(method, start, limit=None)

    def stop_reason(self) -> str | None:
        """Stop when a retained version has passed full acceptance."""
        versions = self.runtime.version_state()["population"]
        for snapshot_id in versions:
            acceptance = AcceptanceResult.from_record(self.runtime.load_record(AcceptanceResult.key(snapshot_id)))
            if acceptance is not None and acceptance.snapshot_id == snapshot_id and acceptance.passed:
                self.accepted_snapshot = snapshot_id
                return "mfu_target_verified"
        return self.runtime.stop_reason()

    def call(self, operator: Any, *, stage_input: dict, key: str, **options) -> Any:
        """Reuse the parent's diagnosis and log operator calls."""
        if operator.stage == "diagnose":
            return self._diagnose(operator, stage_input, key, **options)
        if operator.stage == "optimize":
            options = self._with_implementation_history(stage_input["attempt"], options)
        return self.progress.call(self.runtime, operator, stage_input=stage_input, key=key, **options)

    def _diagnose(self, operator: Any, stage_input: dict, key: str, **options) -> Any:
        parent = stage_input["parent"]
        cache_key = f"diagnosis:{parent}"
        report = self.runtime.load_state(cache_key)
        if report is not None:
            self.progress.write("diagnose", "reused", parent=parent)
            return report

        options = self._with_implementation_history(stage_input["attempt"], options)
        report = self.progress.call(self.runtime, operator, stage_input=stage_input, key=key, **options)
        return self.runtime.save_state(key=cache_key, value=report)

    def _with_implementation_history(self, attempt: str, options: dict) -> dict:
        index = attempt_number(attempt)
        history = []
        for previous in range(max(0, index - 8), index):
            evidence = self.runtime.load_state(f"implementation:attempt-{previous}")
            if evidence is not None:
                history.append(evidence)
        if not history:
            return options

        adapt = options.get("adapt_inputs")

        def add_history(inputs):
            supplied = adapt(inputs) if adapt is not None else inputs
            return dict(supplied, implementation_history=history)

        return dict(options, adapt_inputs=add_history)

    def evaluate(self, key: str, snapshot_id: str, split: str, *args, **options) -> dict:
        """Check a qualifying baseline immediately after its short validation."""
        with self.progress.stage(key, snapshot_id=snapshot_id) as result:
            report = self.runtime.evaluate(key, snapshot_id, split, *args, **options)
            result.update(self.progress.evaluation(report))
        if key == "baseline" and not passed(report):
            # 默认编排只检查 complete；本集成还要求基线的每次测量均成功评分。
            return dict(report, complete=False)
        if split == "val":
            self._verify_target(snapshot_id, report)
        return report

    def gate_reports(self, attempt: str, parent: str, candidate: str) -> tuple[dict, dict]:
        """Compare short Val reports and reuse the parent's recorded result."""
        parent_report = self.runtime.validation_report(parent)
        with self.progress.stage("val", snapshot_id=candidate) as result:
            reports = self.runtime.gate_reports(attempt, parent, candidate, parent_report=parent_report)
            result.update(self.progress.evaluation(reports[0]))
            return reports

    def record_experience(self, event: dict, **options):
        """Attempt full acceptance after the candidate's promotion is durable."""
        result = self.runtime.record_experience(event, **options)
        self._record_implementation(event)
        if event["status"] == "promoted":
            snapshot_id = event["candidate"]["snapshot_id"]
            # 新执行和恢复执行都会经过此处，覆盖晋级后、验收前中断的情况。
            # 先保留 Val 的提升；验收失败、超时或预算耗尽都不会撤销这次晋级。
            self._verify_target(snapshot_id, self.runtime.validation_report(snapshot_id), event["attempt_id"])
        return result

    def _record_implementation(self, event: dict) -> None:
        attempt = event["attempt_id"]
        key = f"implementation:{attempt}"
        if self.runtime.load_state(key) is not None:
            return
        try:
            artifact = self.runtime.artifact(f"{attempt}:optimize", "agentic-input")
        except InvalidOperatorOutput:
            artifact = None
        try:
            session = (artifact or {}).get("session_id") or self.progress.optimization_session(attempt)
            if session is None:
                return
            session_id = str(UUID(session))
            archive = self.progress.output / "chat" / session_id
            delivery = load_json_strict(read_regular(archive, "delivery.json"))
        except (OSError, TypeError, ValueError):
            return

        if delivery["role"] != "performance_optimize" or OPTIMIZATION_REPORT not in delivery["required_outputs"]:
            return
        changed_files = [item["path"] for item in delivery["files"] if item["path"] != OPTIMIZATION_REPORT]
        evidence = dict(attempt_id=attempt, changed_files=changed_files,
                        delivery_file=str(archive / "delivery.json"))
        if "optimization" in delivery:
            evidence.update(delivery["optimization"], report_file=str(archive / "outputs" / OPTIMIZATION_REPORT))
        if changed_files and event.get("candidate"):
            diff = self.progress.output / "performance" / "run" / "experience" / f"{attempt}-input.json"
            evidence["diff_file"] = str(diff)
        if delivery["validation_errors"]:
            evidence["validation_errors"] = delivery["validation_errors"]
        self.runtime.save_state(key=key, value=evidence)

    def _verify_target(self, snapshot_id: str, validation: dict, attempt_id: str | None = None) -> None:
        """Attempt full acceptance during Val and persist its outcome."""
        if self.target is None:
            return
        if not passed(validation) or validation["metrics"]["mfu_percent"] < self.target:
            return
        acceptance_key = AcceptanceResult.key(snapshot_id)
        if self.runtime.load_record(acceptance_key) is not None:
            return
        tasks = []
        for task in self.runtime.tasks:
            if task.split == "val":
                inputs = dict(task.public_input, verification=True)
                content_id = hashlib.sha256(f"{task.content_id}:full-verification".encode()).hexdigest()
                tasks.append(replace(task, task_id=f"{task.task_id}-verification",
                                     content_id=content_id, public_input=inputs))
        evaluation_id = f"full-verification:{snapshot_id}"
        try:
            verification = self.progress.stage("verification", snapshot_id=snapshot_id, attempt=attempt_number(attempt_id))
            with verification as result:
                report = self.runtime.evaluate(evaluation_id, snapshot_id, "val", tasks_override=tasks)
                accepted = passed(report) and report["metrics"]["mfu_percent"] >= self.target
                result.update(self.progress.evaluation(report), accepted=accepted)
        except (ExecutionFailed, InvalidEvaluationResult, TimeoutError, BudgetExhausted) as error:
            acceptance = AcceptanceResult(snapshot_id, False, evaluation_id, str(error))
        else:
            reason = None
            if not passed(report):
                reason = report.get("warning") or "Full verification did not complete successfully"
            elif not accepted:
                reason = f"Full verification MFU {report['metrics']['mfu_percent']} is below target {self.target}"
            acceptance = AcceptanceResult(snapshot_id, accepted, evaluation_id, reason)
        # 失败也持久化，恢复后不会因为同一个 Val 分数达标而反复验收。
        # 配置或共享设施错误由框架抛出，继续向上传播，保留已经提交的晋级记录。
        self.runtime.record(acceptance_key, acceptance.to_record())

    def finish(self, reason: str, versions: list[str]) -> dict:
        """Select the verified version, even if another version has a higher short score."""
        if reason == "mfu_target_verified":
            snapshot_id = self.accepted_snapshot
            acceptance = AcceptanceResult.from_record(self.runtime.load_record(AcceptanceResult.key(snapshot_id)))
            require(acceptance is not None and acceptance.snapshot_id == snapshot_id and acceptance.passed,
                    "Full acceptance has not passed")
            validation = self.runtime.validation_report(snapshot_id)
            return self.runtime.finish_selected(
                reason, versions, snapshot_id, selected_evaluation=validation["evaluation_id"],
                acceptance_passed=True, acceptance_evaluation=acceptance.evaluation_id,
            )
        return self.runtime.finish(reason, versions)


def _profile_available(report: dict) -> bool:
    items = report.get("items", ())
    for item in items:
        profiles = item.get("public_feedback", {}).get("profiles", ())
        if not profiles or any(
            not profile["profile_artifacts"] or
            not all((Path(profile["directory"]) / path).is_file() for path in profile["profile_artifacts"])
            for profile in profiles
        ):
            return False
    return bool(items)



class ProfileRollout(CachedFailureSampler):
    """Reuse only successful Train profiles."""

    def plan_rollout(
        self, parent: VersionSummary, train_tasks: tuple[TrainTask, ...],
        cached_results: tuple[CachedRollout, ...], ctx: OperatorContext,
    ) -> RolloutPlan:
        """Filter unusable cache entries before planning the rollout."""
        ready = tuple(cache for cache in cached_results if passed(cache.report) and _profile_available(cache.report))
        return super().plan_rollout(parent, train_tasks, ready, ctx)
