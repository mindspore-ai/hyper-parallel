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

"""Performance hooks for Co-RSI's serial search."""

import hashlib
import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from uuid import UUID

from corsi.contracts.models import Decision
from corsi.contracts.validation import InvalidEvaluationResult, OperatorConfigurationError
from corsi.kernel.execution.supervisor import ExecutionFailed
from corsi.substrate.metering.llm_meter import BudgetExhausted
from corsi.substrate.storage._archive_storage import open_regular, read_regular

from library.common.operators.gate.simple_hillclimb_gate import SimpleHillclimbGate
from library.common.operators.rollout.cached_failure_sampler import CachedFailureSampler

from agent import OPTIMIZATION_REPORT_MAX_BYTES, parse_optimization_report
from log import Progress, attempt_number, session_id
from util import json_object, passed

VERIFIED = "mfu_target_verified"


class PerformanceRuntime:
    def __init__(self, ctx):
        self.runtime = ctx.runtime
        self.target = ctx.config["target_mfu_percent"]
        self.verification_task = None
        val_task = next(task for task in self.runtime.tasks if task.split == "val")
        if self.target is not None:
            test_task = next(task for task in self.runtime.tasks if task.split == "test")
            # 搜索中的验收保留 Val 身份，训练步数和精度覆盖复用 Test 的配置。
            execution = test_task.public_input["execution"]
            content_id = hashlib.sha256(f"{val_task.content_id}:full-verification".encode()).hexdigest()
            self.verification_task = replace(
                val_task, task_id=execution["name"], content_id=content_id,
                public_input=dict(val_task.public_input, verification=True, execution=execution),
            )
        self.progress = Progress(Path(val_task.public_input["task"]["output"]), self.runtime.run_id)

    def __getattr__(self, name):
        return getattr(self.runtime, name)

    def rounds(self, method, start):
        return self.runtime.rounds(method, start, limit=None)

    def terminal(self, attempt):
        event = self.runtime.terminal(attempt)
        if event is not None:
            # 原生搜索允许缺少父版本或候选，但读取时需要字典。
            return {key: value for key, value in event.items()
                    if key not in ("parent", "candidate") or value is not None}

    def stop_reason(self):
        return VERIFIED if self.load_record("acceptance") else self.runtime.stop_reason()

    def finish(self, reason, versions):
        if reason != VERIFIED:
            return self.runtime.finish(reason, versions)
        acceptance = self.load_record("acceptance")
        snapshot = acceptance["snapshot_id"]
        return self.finish_selected(
            reason, versions, snapshot, selected_evaluation=self.validation_report(snapshot)["evaluation_id"],
            acceptance_passed=True, acceptance_evaluation=acceptance["evaluation_id"],
        )

    def evaluate(self, key, snapshot, split):
        report = self.evaluation_report(key)
        self.verify_target(snapshot, report)
        # 默认搜索只读取 complete，基线还要求所有子任务都有效。
        return report if passed(report) else dict(report, complete=False)

    def gate_reports(self, attempt, parent, candidate):
        with self.progress.stage("val", snapshot_id=candidate, attempt=attempt_number(attempt)) as result:
            reports = self.runtime.gate_reports(attempt, parent, candidate, parent_report=self.validation_report(parent))
            result["report"] = reports[0]
            return reports

    def record_experience(self, event):
        self.runtime.record_experience(event)
        if event["status"] == "promoted":
            snapshot = event["candidate"]["snapshot_id"]
            # 晋级先落盘，长测失败仅影响验收。同一快照恢复后沿用已有结论。
            self.verify_target(snapshot, self.validation_report(snapshot), event["attempt_id"])

    def verify_target(self, snapshot, validation, attempt_id=None):
        # TODO 这里 val通过的时候，会尝试test吗？
        if self.target is None or not passed(validation) or validation["metrics"]["mfu_percent"] < self.target:
            return
        failure_key = f"acceptance:{snapshot}"
        if self.load_record("acceptance") is not None or self.load_record(failure_key) is not None:
            return
        evaluation_id = f"full-verification:{snapshot}"
        try:
            with self.progress.stage("verification", snapshot_id=snapshot, attempt=attempt_number(attempt_id)) as outcome:
                report = self.runtime.evaluate(
                    evaluation_id, snapshot, "val", tasks_override=[self.verification_task],
                )
                accepted = passed(report) and report["metrics"]["mfu_percent"] >= self.target
                outcome.update(report=report, accepted=accepted)
            reason = outcome.get("error")
            if reason is None and not accepted:
                reason = f"Full verification MFU {report['metrics']['mfu_percent']} is below target {self.target}"
        except (ExecutionFailed, InvalidEvaluationResult, TimeoutError, BudgetExhausted) as error:
            accepted, reason = False, str(error)
        # 验收成功只需一个可恢复的标记；失败按快照记录以免恢复时重复长测。
        self.record(
            "acceptance" if accepted else failure_key,
            dict(snapshot_id=snapshot, evaluation_id=evaluation_id, reason=reason),
        )

    def call(self, operator, *, stage_input, key):
        stage = operator.stage
        if stage not in ("rollout", "diagnose", "optimize"):
            return self.runtime.call(operator, stage_input=stage_input, key=key)
        attempt = stage_input["attempt"]
        number = attempt_number(attempt)
        parent = stage_input.get("parent")
        cache_key = f"diagnosis:{parent}" if stage == "diagnose" else None
        cached = self.load_state(cache_key) if cache_key else None
        if cached is not None:
            self.progress.write(stage, "reused", parent=parent, attempt=number)
            return cached
        name = "train" if stage == "rollout" else stage
        with self.progress.stage(name, parent=parent, attempt=number) as outcome:
            history = self._implementation_history(number) if stage != "rollout" else ()
            adapt = (lambda inputs: dict(inputs, implementation_history=history)) if history else None
            try:
                value = self.runtime.call(operator, stage_input=stage_input, key=key, adapt_inputs=adapt)
            finally:
                if stage != "rollout":
                    outcome["session_id"] = session_id(self.runtime, key, allow_rejected=True)
            if stage == "rollout":
                outcome.update(report=value, profile_reused=value.get("evaluation_id") != f"{attempt}:train")
            elif cache_key:
                value = self.save_state(key=cache_key, value=value)
            else:
                outcome["snapshot_id"] = value.get("snapshot_id")
            return value

    def _implementation_history(self, index):
        history = []
        report_path = "outputs/reports/optimization.json"
        for previous in range(index):
            previous_attempt = f"attempt-{previous}"
            session = session_id(self.runtime, f"{previous_attempt}:optimize")
            if not session:
                continue
            try:
                archive = self.progress.output / "chat" / str(UUID(session))
                delivery = json_object(read_regular(archive, "delivery.json"), "delivery.json")
                if delivery.get("exit_code") != 0:
                    continue
                with open_regular(archive, report_path) as stream:
                    summary = parse_optimization_report(stream.read(OPTIMIZATION_REPORT_MAX_BYTES + 1), report_path)
            except (OSError, TypeError, ValueError):
                continue
            history.append(dict(attempt_id=previous_attempt, delivery_file=str(archive / "delivery.json"), **summary))
        return history


class PerformanceGate(SimpleHillclimbGate):
    """Compare formal Val scores with a relative MFU improvement margin."""

    noise_fraction = Decimal("0.02")

    def decide(self, candidate_val, parent_val, ctx):
        if ctx.config["primary_metric"] != "mfu_percent" or ctx.config["direction"] != "maximize":
            raise OperatorConfigurationError("Performance gate requires maximizing MFU")

        comparison = super().decide(candidate_val, parent_val, ctx)
        facts = json.loads(comparison.reason)
        threshold = Decimal(str(facts["parent"])) * (1 + self.noise_fraction)
        accepted = comparison.accepted and Decimal(str(facts["candidate"])) > threshold
        facts.update(
            noise_fraction=float(self.noise_fraction), required_mfu_exclusive=float(threshold), accepted=accepted,
        )
        return Decision(accepted, json.dumps(facts, sort_keys=True))


class ProfileRollout(CachedFailureSampler):
    def plan_rollout(self, parent, train_tasks, cached_results, ctx):
        ready = tuple(cache for cache in cached_results if passed(cache.report) and profile_available(cache.report))
        return super().plan_rollout(parent, train_tasks, ready, ctx)


def profile_available(report):
    items = report.get("items", ())
    for item in items:
        profiles = item.get("public_feedback", {}).get("profiles", ())
        if not profiles or not all(profile_files_exist(profile) for profile in profiles):
            return False
    return bool(items)


def profile_files_exist(profile):
    artifacts = profile["profile_artifacts"]
    root = Path(profile["directory"])
    return bool(artifacts) and all((root / path).is_file() for path in artifacts)
