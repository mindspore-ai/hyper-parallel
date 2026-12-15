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

"""为 Co-RSI 串行搜索增加性能评测和目标验收逻辑。"""

import json
from pathlib import Path

from corsi.contracts.models import DiagnosisReport
from corsi.contracts.validation import InvalidEvaluationResult, InvalidOperatorOutput
from corsi.kernel.execution.supervisor import ExecutionFailed
from corsi.substrate.metering.llm_meter import BudgetExhausted
from corsi.substrate.storage.snapshot_store import ScopeViolation

from experience import ExperienceManager
from log import Progress, attempt_number, evaluation_fields
from util import evaluation_failure, passed, require

VERIFIED = "mfu_target_verified"


class PerformanceRuntime:
    """代理框架运行时，管理各阶段的日志、经验和验收状态。"""

    def __init__(self, ctx):
        """绑定统一 Val 的实验目录、目标和经验记录。"""
        self.runtime = ctx.runtime
        self.target = ctx.config["target_mfu_percent"]
        self.baseline = None
        val_task = next(task for task in self.runtime.tasks if task.split == "val")
        self.progress = Progress(Path(val_task.public_input["task"]["output"]), self.runtime.run_id)
        self.experience = ExperienceManager(self.runtime, self.progress.output)
        self.user_prompt = val_task.public_input["task"]["constraints"]

    def __getattr__(self, name):
        """未定制的操作直接交给原生运行时。"""
        return getattr(self.runtime, name)

    def rounds(self, method, start):
        """不额外限制优化轮次，沿用实验的停止条件。"""
        return self.runtime.rounds(method, start, limit=None)

    def terminal(self, attempt):
        """移除缺失的父版本和候选字段，让框架使用默认空字典。"""
        event = self.runtime.terminal(attempt)
        if event is not None:
            # 原生搜索允许缺少父版本或候选，但读取时需要字典。
            return {key: value for key, value in event.items()
                    if key not in ("parent", "candidate") or value is not None}

    def stop_reason(self):
        """达标后优先结束搜索，其余停止条件由框架判定。"""
        return VERIFIED if self.load_record("acceptance") else self.runtime.stop_reason()

    def finish(self, reason, versions):
        """选取最近晋级的版本，使用其已有 Val 报告确定最终结果。"""
        if not versions:
            return self.runtime.finish(reason, versions)
        snapshot = versions[-1]
        report = self.validation_report(snapshot)
        fields = dict(
            selected_evaluation=report["evaluation_id"], metrics=report["metrics"],
            acceptance_passed=passed(report) and (
                self.target is None or report["metrics"]["mfu_percent"] >= self.target
            ),
        )
        if reason == VERIFIED:
            acceptance = self.load_record("acceptance")
            require(acceptance["snapshot_id"] == snapshot, "Verified version differs from latest accepted version")
            fields.update(acceptance_passed=True, acceptance_evaluation=acceptance["evaluation_id"])
        return self.finish_selected(reason, versions, snapshot, **fields)

    def establish_baseline(self, root):
        """正式 Val 失败后在同一 Run 中修复，保留原快照和每次失败证据。"""
        report = self._baseline_val("baseline", root)
        index = 0
        while not passed(report) and not self.stop_reason():
            attempt = f"repair-{index}"
            previous = f"repair-{index - 1}" if index else None
            index += 1
            parent = report["snapshot_id"]
            self.runtime.start(attempt, parent=parent)
            try:
                candidate = self._repair_baseline(attempt, report, previous)
            except BudgetExhausted as error:
                self.runtime.fail(attempt, str(error))
                break
            except (ExecutionFailed, InvalidOperatorOutput, InvalidEvaluationResult, ScopeViolation) as error:
                self.runtime.fail(attempt, str(error))
                continue
            if not candidate:
                continue

            report = self._baseline_val(f"{attempt}:val", candidate)
            if passed(report):
                self.runtime.retain_update(attempt, parent, candidate, "Baseline Val passed")
            else:
                self.runtime.finish_attempt(attempt, "rejected_gate", evaluation_failure(report), candidate=candidate)

        self.baseline = report
        self._accept_target(report)
        return report

    def _baseline_val(self, key, snapshot):
        """每个新快照使用独立的评测 ID，执行正式 Val。"""
        with self.progress.stage("baseline", snapshot_id=snapshot, evaluation_id=key) as outcome:
            report = self.runtime.evaluate(key, snapshot, "val")
            outcome["report"] = report
            return report

    def _repair_baseline(self, attempt, report, previous):
        """将失败证据交给修复角色，沿用框架的快照、编辑范围和源码检查。"""
        parent = report["snapshot_id"]
        failure = evaluation_fields(report)
        failure.update(error=evaluation_failure(report), evaluation_id=report["evaluation_id"])
        execution_id = failure["execution_id"]
        if execution_id:
            failure["directory"] = str(self.progress.output / "benchmark" / execution_id.split(":")[-1])
        if previous:
            # 未交付改动或源码检查未通过时没有新 Val，需另附上次修复的失败原因。
            failure["previous_repair"] = dict(
                session_id=self.experience.operator_session(f"{previous}:optimize"),
                reason=self.runtime.terminal(previous)["reason"],
            )
        diagnosis = DiagnosisReport(parent, json.dumps(failure, ensure_ascii=False, indent=2))
        common = dict(attempt=attempt, parent=parent, ctx=self.runtime.context(attempt), history=())
        key = f"{attempt}:optimize"
        with self.progress.stage("baseline_repair", parent=parent, repair_id=attempt) as outcome:
            try:
                mutation = self.runtime.call(self.operators.optimize, key=key,
                                             stage_input=dict(common, diagnosis=diagnosis))
            finally:
                outcome["session_id"] = self.experience.operator_session(key)
            candidate = mutation["snapshot_id"]
            if not candidate:
                outcome.update(status="failed", error="No source changes")
                self.runtime.finish_attempt(attempt, "no_change", "No source changes")
                return None
            outcome["snapshot_id"] = candidate
            self.runtime.record_candidate(attempt, parent, mutation, report)
            check = self.runtime.call(self.operators.filter, key=f"{attempt}:filter",
                                      stage_input=dict(common, mutation=mutation, report=report))
            if not check.accepted:
                outcome.update(status="failed", error=check.reason)
                self.runtime.finish_attempt(attempt, "rejected_filter", check.reason, candidate=candidate)
                return None
            return candidate

    def evaluate(self, key, snapshot, split):
        """默认搜索会再次请求基线，直接复用已通过的正式报告。"""
        if key == "baseline" and split == "val" and snapshot == self.baseline["snapshot_id"]:
            return self.baseline
        return self.runtime.evaluate(key, snapshot, split)

    def commit_round(self, method, index, state, snapshots):
        """检查点引用实际通过的基线，避免恢复时引用首次失败的评测。"""
        return self.runtime.commit_round(method, index, state, snapshots, baseline=self.baseline["evaluation_id"])

    def gate_reports(self, attempt, parent, candidate):
        """复用父版本评测，记录当前候选的正式 Val 结果。"""
        with self.progress.stage("val", snapshot_id=candidate, attempt=attempt_number(attempt)) as result:
            reports = self.runtime.gate_reports(
                attempt, parent, candidate, parent_report=self.validation_report(parent),
            )
            result["report"] = reports[0]
            return reports

    def record_experience(self, event):
        """归档本轮事实，按晋级版本的 Val 标记达标状态并总结经验。"""
        self.experience.record(event)
        if event["status"] == "promoted":
            snapshot = event["candidate"]["snapshot_id"]
            self._accept_target(self.validation_report(snapshot))
        self.experience.summarize(event, self.user_prompt)

    def _accept_target(self, validation):
        """Val 有效且 MFU 达标时直接记录验收，不再重复执行候选。"""
        if self.target is None or not passed(validation) or validation["metrics"]["mfu_percent"] < self.target:
            return
        if self.load_record("acceptance") is not None:
            return
        self.record(
            "acceptance", dict(snapshot_id=validation["snapshot_id"],
                               evaluation_id=validation["evaluation_id"], reason=None),
        )

    def call(self, operator, *, stage_input, key):
        """为采集、诊断和优化添加实验逻辑，其余算子交给框架执行。"""
        if operator.stage == "rollout":
            return self._run_profile(operator, stage_input, key)
        if operator.stage == "diagnose":
            return self._run_diagnosis(operator, stage_input, key)
        if operator.stage == "optimize":
            return self._run_agent(operator, stage_input, key)
        return self.runtime.call(operator, stage_input=stage_input, key=key)

    def _run_profile(self, operator, stage_input, key):
        """通过实际评测 ID 区分本轮采集与复用的 Profile。"""
        attempt = stage_input["attempt"]
        with self.progress.stage("train", parent=stage_input.get("parent"), attempt=attempt_number(attempt)) as outcome:
            report = self.runtime.call(operator, stage_input=stage_input, key=key)
            outcome.update(report=report, profile_reused=report.get("evaluation_id") != f"{attempt}:train")
            return report

    def _run_diagnosis(self, operator, stage_input, key):
        """父快照不变时复用诊断结果，将原会话关联到本轮经验。"""
        parent = stage_input["parent"]
        cached = self.experience.load_diagnosis(parent)
        if cached is None:
            return self._run_agent(operator, stage_input, key)

        session = self.load_state(f"diagnosis-session:{parent}")
        if session:
            self.save_state(key=f"session:{key}", value=session)
        self.progress.write("diagnose", "reused", parent=parent,
                            attempt=attempt_number(stage_input["attempt"]), session_id=session)
        return cached

    def _run_agent(self, operator, stage_input, key):
        """为诊断和优化注入历史经验，无论成败都记录可用的会话 ID。"""
        number = attempt_number(stage_input["attempt"])
        parent = stage_input.get("parent")
        with self.progress.stage(operator.stage, parent=parent, attempt=number) as outcome:
            try:
                result = self.runtime.call(operator, stage_input=stage_input, key=key)
            finally:
                # 被拒的候选也需要会话证据，供反思 Agent 定位失败原因。
                session = self.experience.operator_session(key)
                if session:
                    outcome["session_id"] = session
                    self.save_state(key=f"session:{key}", value=session)

            if operator.stage == "diagnose":
                if session:
                    self.save_state(key=f"diagnosis-session:{parent}", value=session)
                return self.experience.save_diagnosis(parent, result)

            outcome["snapshot_id"] = result.get("snapshot_id")
            return result
