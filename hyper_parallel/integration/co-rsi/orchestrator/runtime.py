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

import hashlib
from dataclasses import replace
from pathlib import Path

from corsi.contracts.validation import InvalidEvaluationResult
from corsi.kernel.execution.supervisor import ExecutionFailed
from corsi.substrate.metering.llm_meter import BudgetExhausted

from benchmark import execution_profiles
from experience import ExperienceManager
from log import Progress, attempt_number
from util import evaluation_failure, passed, require

VERIFIED = "mfu_target_verified"


class PerformanceRuntime:
    """代理框架运行时，管理各阶段的日志、经验和验收状态。"""

    def __init__(self, ctx):
        """根据短测任务构造目标验收所需的长测任务，并绑定本轮实验目录。"""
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
        """选取最近晋级的版本，尚未晋级时使用基线，达标时附上长测证据。"""
        if not versions:
            return self.runtime.finish(reason, versions)
        snapshot = versions[-1]
        fields = dict(selected_evaluation=self.validation_report(snapshot)["evaluation_id"])
        if reason == VERIFIED:
            acceptance = self.load_record("acceptance")
            require(acceptance["snapshot_id"] == snapshot, "Verified version differs from latest accepted version")
            fields.update(acceptance_passed=True, acceptance_evaluation=acceptance["evaluation_id"])
        return self.finish_selected(reason, versions, snapshot, **fields)

    def evaluate(self, key, snapshot, split):
        """评测基线，短测达到目标时立即进行长测验收。"""
        with self.progress.stage(key, snapshot_id=snapshot) as result:
            report = self.runtime.evaluate(key, snapshot, split)
            result["report"] = report
        self.verify_target(snapshot, report)
        # 默认搜索只读取 complete，基线还要求所有子任务都有效。
        return report if passed(report) else dict(report, complete=False)

    def gate_reports(self, attempt, parent, candidate):
        """复用父版本评测，记录当前候选的正式短测结果。"""
        with self.progress.stage("val", snapshot_id=candidate, attempt=attempt_number(attempt)) as result:
            reports = self.runtime.gate_reports(
                attempt, parent, candidate, parent_report=self.validation_report(parent),
            )
            result["report"] = reports[0]
            return reports

    def record_experience(self, event):
        """先归档本轮事实，再验收晋级版本，让反思 Agent 能看到长测结果。"""
        self.experience.record(event)
        if event["status"] == "promoted":
            snapshot = event["candidate"]["snapshot_id"]
            # 晋级先落盘，长测失败仅影响验收。同一快照恢复后沿用已有结论。
            self.verify_target(snapshot, self.validation_report(snapshot), event["attempt_id"])
        self.experience.summarize(event, self.user_prompt)

    def verify_target(self, snapshot, validation, attempt_id=None):
        """仅对短测达标且尚未验收的快照执行长测，按快照记录失败结论。"""
        if self.target is None or not passed(validation) or validation["metrics"]["mfu_percent"] < self.target:
            return
        failure_key = f"acceptance:{snapshot}"
        if self.load_record("acceptance") is not None or self.load_record(failure_key) is not None:
            return
        evaluation_id = f"full-verification:{snapshot}"
        try:
            with self.progress.stage(
                "verification", snapshot_id=snapshot, attempt=attempt_number(attempt_id),
            ) as outcome:
                report = self.runtime.evaluate(
                    evaluation_id, snapshot, "val", tasks_override=[self.verification_task],
                )
                if attempt_id is not None:
                    self.save_state(key=f"verification:{attempt_id}", value=report["evaluation_id"])
                reason = self._verification_failure(report)
                accepted = reason is None
                outcome.update(report=report, accepted=accepted)
        except (ExecutionFailed, InvalidEvaluationResult, TimeoutError, BudgetExhausted) as error:
            accepted, reason = False, str(error)
        # 验收成功只需一个可恢复的标记；失败按快照记录以免恢复时重复长测。
        self.record(
            "acceptance" if accepted else failure_key,
            dict(snapshot_id=snapshot, evaluation_id=evaluation_id, reason=reason),
        )

    def _verification_failure(self, report: dict) -> str | None:
        """先确认长测有效，再检查 MFU 是否达标。判定独立于进度日志。"""
        if not passed(report):
            return evaluation_failure(report)
        mfu = report["metrics"]["mfu_percent"]
        if mfu < self.target:
            return f"Full verification MFU {mfu} is below target {self.target}"
        return None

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
            adapt_inputs = self.experience.adapt_inputs(number)
            try:
                result = self.runtime.call(operator, stage_input=stage_input, key=key, adapt_inputs=adapt_inputs)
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
