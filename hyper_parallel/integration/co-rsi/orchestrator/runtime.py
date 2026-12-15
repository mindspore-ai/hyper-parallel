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
from dataclasses import replace
from pathlib import Path

from corsi.contracts.validation import InvalidEvaluationResult
from corsi.kernel.execution.supervisor import ExecutionFailed
from corsi.substrate.metering.llm_meter import BudgetExhausted

from benchmark import execution_profiles
from experience import ExperienceManager
from log import Progress, attempt_number, session_id
from util import passed

# 兼容旧实验 recipe 中记录的算子模块路径。
from .operators import PerformanceGate as PerformanceGate, ProfileRollout as ProfileRollout

VERIFIED = "mfu_target_verified"


class PerformanceRuntime:
    def __init__(self, ctx):
        self.runtime = ctx.runtime
        self.target = ctx.config["target_mfu_percent"]
        self.verification_task = None
        val_task = next(task for task in self.runtime.tasks if task.split == "val")
        if self.target is not None:
            # 搜索运行时只暴露 Train 和 Val。验收沿用 Val 身份，直接从已冻结的策略构造长测。
            execution = execution_profiles()["test"]
            content_id = hashlib.sha256(f"{val_task.content_id}:full-verification".encode()).hexdigest()
            self.verification_task = replace(
                val_task, task_id=execution["name"], content_id=content_id,
                public_input=dict(val_task.public_input, verification=True, execution=execution),
            )
        self.progress = Progress(Path(val_task.public_input["task"]["output"]), self.runtime.run_id)
        self.experience = ExperienceManager(self.runtime, self.progress.output)
        self.user_prompt = val_task.public_input["task"]["constraints"]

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
        with self.progress.stage(key, snapshot_id=snapshot) as result:
            report = self.runtime.evaluate(key, snapshot, split)
            result["report"] = report
        self.verify_target(snapshot, report)
        # 默认搜索只读取 complete，基线还要求所有子任务都有效。
        return report if passed(report) else dict(report, complete=False)

    def gate_reports(self, attempt, parent, candidate):
        with self.progress.stage("val", snapshot_id=candidate, attempt=attempt_number(attempt)) as result:
            reports = self.runtime.gate_reports(attempt, parent, candidate, parent_report=self.validation_report(parent))
            result["report"] = reports[0]
            return reports

    def record_experience(self, event):
        self.experience.record(event)
        if event["status"] == "promoted":
            snapshot = event["candidate"]["snapshot_id"]
            # 晋级先落盘，长测失败仅影响验收。同一快照恢复后沿用已有结论。
            self.verify_target(snapshot, self.validation_report(snapshot), event["attempt_id"])
        self.experience.summarize(event, self.user_prompt)

    def verify_target(self, snapshot, validation, attempt_id=None):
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
                if attempt_id is not None:
                    self.save_state(key=f"verification:{attempt_id}", value=report["evaluation_id"])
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
        cached = self.experience.load_diagnosis(parent) if stage == "diagnose" else None
        if cached is not None:
            session = self.load_state(f"diagnosis-session:{parent}")
            if session:
                self.save_state(key=f"session:{key}", value=session)
            self.progress.write(stage, "reused", parent=parent, attempt=number, session_id=session)
            return cached
        name = "train" if stage == "rollout" else stage
        with self.progress.stage(name, parent=parent, attempt=number) as outcome:
            inject = self.experience.adapt_inputs(number) if stage != "rollout" else None
            # Co-RSI 将回调的模块和限定名写入调用标识，保留原 lambda 以兼容续跑。
            adapt = (lambda inputs: inject(inputs)) if inject else None
            try:
                value = self.runtime.call(operator, stage_input=stage_input, key=key, adapt_inputs=adapt)
            finally:
                if stage != "rollout":
                    session = session_id(self.runtime, key, allow_rejected=True)
                    outcome["session_id"] = session
                    if session:
                        self.save_state(key=f"session:{key}", value=session)
            if stage == "rollout":
                outcome.update(report=value, profile_reused=value.get("evaluation_id") != f"{attempt}:train")
            elif stage == "diagnose":
                if session:
                    self.save_state(key=f"diagnosis-session:{parent}", value=session)
                value = self.experience.save_diagnosis(parent, value)
            else:
                outcome["snapshot_id"] = value.get("snapshot_id")
            return value
