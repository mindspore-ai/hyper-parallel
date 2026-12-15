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

"""管理当前实验的优化历史和父版本诊断缓存。"""

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import UUID, uuid4

from corsi.substrate.storage._archive_storage import open_regular, read_regular

from agent import run_agent
from log import Progress, attempt_number, session_id
from prompts.checks import EXPERIENCE_FIELDS, experience_summary
from prompts.adapter_protocol import AdapterOutput
from util import json_object, passed


@dataclass(frozen=True)
class Experience:
    """一次尝试的实施说明和正式测量。历史记录及失败尝试可能缺少部分字段。"""

    run_id: str
    attempt_id: str
    parent_id: str | None
    candidate_id: str | None
    status: str
    parent_metrics: dict | None
    candidate_metrics: dict | None
    failed_stage: str | None = None
    what: str | None = None
    reference: str | None = None
    change: str | None = None
    expectation: str | None = None
    actual: str | None = None
    experience: str | None = None
    experience_session_id: str | None = None

    def to_record(self) -> dict:
        """保留框架的字典接口，只有可比较的测量才计算相对提升。"""
        row = asdict(self)
        for key in ("failed_stage", "experience_session_id", *EXPERIENCE_FIELDS):
            if row[key] is None:
                del row[key]
        parent = (self.parent_metrics or {}).get("mfu_percent")
        candidate = (self.candidate_metrics or {}).get("mfu_percent")
        if parent and candidate is not None:
            row["improvement_percent"] = round((candidate / parent - 1) * 100, 4)
        return row


@dataclass(frozen=True)
class ExperienceInput:
    """以一次尝试为边界，关联运行状态和证据，不复制日志或 Profile。"""

    run_id: str
    attempt_id: str
    parent_id: str | None
    candidate_id: str | None
    status: str
    reason: str | None
    failed_stage: str | None
    diagnose_session_id: str | None
    optimize_session_id: str | None
    evaluations: dict[str, dict]


class ExperienceManager:
    """归档本轮证据引用，调度经验 Agent，并为后续迭代读取已交付的记录。"""

    def __init__(self, runtime, output: Path):
        self.runtime = runtime
        self.output = output
        self.progress = Progress(output, runtime.run_id)
        self.history = {}

    def operator_session(self, key: str) -> str | None:
        """失败调用没有已提交的候选，只从本次执行的归档恢复会话和差异证据。"""
        # recipe 禁用算子重试，因此调用序号固定为 0。
        execution = self.runtime.load_record(f"{key}:execution:0") or {}
        if execution.get("status") != "failed" or not execution.get("execution_id"):
            return session_id(self.runtime, key, allow_rejected=True)
        try:
            artifacts = self._failed_artifacts(key, execution["execution_id"])
            if artifacts.get("diff"):
                self.runtime.save_state(key=f"failed-diff:{key}", value=artifacts["diff"])
            return artifacts.get("session")
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"Cannot recover session for {key}: {error}", flush=True)
            return None

    def _failed_artifacts(self, key: str, execution_id: str) -> dict:
        """框架的 artifact 接口只支持已提交调用和部分被拒诊断，失败优化按归档摘要核验。"""
        root = self.output / "run"
        result = {}
        with open_regular(root, "archive.jsonl") as records:
            for line in records:
                event = json_object(line)["event"]
                if (event.get("run_id") != self.runtime.run_id or event.get("call_id") != key
                        or event.get("metadata", {}).get("execution_id") != execution_id):
                    continue
                for ref in event.get("artifacts", ()):
                    name = Path(ref["path"]).name
                    if name not in ("agentic-input.json", "agentic-diff.json"):
                        continue
                    raw = read_regular(root, ref["path"])
                    if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
                        raise ValueError(f"Invalid digest for {name}")
                    if name == "agentic-input.json":
                        result["session"] = str(UUID(json_object(raw)["session_id"]))
                    else:
                        result["diff"] = ref["path"]
        return result

    def _summary(self, attempt: str) -> dict | None:
        ref = self.runtime.load_state(f"reflection:{attempt}")
        if ref:
            session = ref["session_id"]
            name = "experience"
        else:
            # 兼容由优化 Agent 直接交付文档的旧实验。
            session = session_id(self.runtime, f"{attempt}:optimize")
            name = "optimization"
        if not session:
            return None
        try:
            archive = self.output / "chat" / str(UUID(session))
            delivery = json_object(read_regular(archive, "delivery.json"))
            if delivery.get("exit_code") != 0:
                return None
            raw = read_regular(archive, f"outputs/reports/{name}.json")
            if ref:
                experience_summary(raw, archive)
            summary = json_object(raw)
        except (OSError, TypeError, ValueError):
            return None
        if not ref:
            summary.setdefault("what", summary.get("mechanism"))
        fields = {key: summary[key] for key in EXPERIENCE_FIELDS if summary.get(key)}
        if not fields:
            return None
        if ref:
            fields["experience_session_id"] = session
        return dict(attempt_id=attempt, **fields)

    def implementation_history(self, index: int) -> list[dict]:
        """会话成功交付后不再改写，每轮只读取新增的历史。"""
        for previous in range(index):
            attempt = f"attempt-{previous}"
            if attempt not in self.history:
                self.history[attempt] = self._summary(attempt)
        return [self.history[f"attempt-{i}"] for i in range(index) if self.history[f"attempt-{i}"]]

    def adapt_inputs(self, index: int) -> Callable[[dict], dict] | None:
        """有历史摘要时，为诊断和优化追加相同的上下文字段。"""
        history = self.implementation_history(index)
        if not history:
            return None

        def inject(inputs):
            return dict(inputs, implementation_history=history)

        return inject

    def record(self, event):
        """父版本短测通常直接复用，将其评测 ID 交给框架一起归档。"""
        parent = (event.get("parent") or {}).get("snapshot_id")
        parent_val = self.runtime.validation_report(parent)["evaluation_id"] if parent else None
        self.runtime.record_experience(event, parent_val_evaluation=parent_val)

    def collect_inputs(self, event: dict) -> ExperienceInput:
        """按框架记录的实际评测 ID 查询执行，覆盖复用的 Train 和父版本 Val。"""
        attempt = event["attempt_id"]
        evidence = json_object(read_regular(self.output / "run" / "experience", f"{attempt}-input.json"))
        if evidence["run_id"] != self.runtime.run_id or evidence["attempt_id"] != attempt:
            raise ValueError("Experience belongs to another attempt")
        refs = {}
        for entry in evidence["evaluations"]:
            key = entry["evaluation_id"]
            if entry["split"] == "train":
                refs["profile"] = key
            elif entry["split"] == "val":
                refs["candidate" if key == f"{attempt}:candidate-val" else "parent"] = key
        verification = self.runtime.load_state(f"verification:{attempt}")
        if verification:
            refs["verification"] = verification

        evaluations = {}
        for role, key in refs.items():
            item = evaluations[role] = dict(evaluation_id=key, execution_ids=[])
            try:
                report = self.runtime.evaluation_report(key)
            except (OSError, ValueError):
                continue
            item["snapshot_id"] = report["snapshot_id"]
            item["valid"] = passed(report)
            if role != "profile" and item["valid"]:
                item["metrics"] = report["metrics"]
            for result in report["items"]:
                for call in result.get("calls", ()):
                    execution = call.get("execution") or {}
                    if execution.get("method") == "execute" and execution.get("execution_id"):
                        item["execution_ids"].append(execution["execution_id"])

        return ExperienceInput(
            run_id=self.runtime.run_id, attempt_id=attempt, parent_id=evidence["parent_id"],
            candidate_id=evidence["candidate_id"], status=event["status"], reason=event.get("reason"),
            failed_stage=event.get("stage"), evaluations=evaluations,
            diagnose_session_id=self.runtime.load_state(f"session:{attempt}:diagnose"),
            optimize_session_id=self.runtime.load_state(f"session:{attempt}:optimize"),
        )

    def resolve_evidence(self, inputs: ExperienceInput) -> dict:
        """仅提供与本轮关联的会话、公开评测和框架 Diff 位置。"""
        paths = {"attempt": str(self.output / "run" / "experience" / f"{inputs.attempt_id}-input.json")}
        for role, session in (("diagnose", inputs.diagnose_session_id), ("optimize", inputs.optimize_session_id)):
            if session:
                paths[role] = str(self.output / "chat" / str(UUID(session)))
        if inputs.failed_stage in ("optimize", "diagnose"):
            diff = self.runtime.load_state(f"failed-diff:{inputs.attempt_id}:{inputs.failed_stage}")
            if diff:
                paths["rejected_diff"] = str(self.output / "run" / diff)
        for role, evaluation in inputs.evaluations.items():
            paths[role] = [str(self.output / "benchmark" / key.split(":")[1])
                           for key in evaluation["execution_ids"] if re.fullmatch(r"evaluation:[0-9a-f]{64}", key)]
        return paths

    def summarize(self, event: dict, user_prompt: str) -> None:
        """每轮调用一次反思 Agent。反思失败只记录错误，不改变正式评测和晋级结果。"""
        attempt = event["attempt_id"]
        number = attempt_number(attempt)
        key = f"reflection:{attempt}"
        previous = self.runtime.load_state(key)
        if previous and self._summary(attempt):
            self.progress.write("experience", "reused", attempt=number, session_id=previous["session_id"])
            return
        reason = self.runtime.stop_reason()
        if reason:
            self.progress.write("experience", "skipped", attempt=number, reason=reason)
            return

        session = previous["session_id"] if previous else str(uuid4())
        archive = self.output / "chat" / session
        try:
            with self.progress.stage("experience", attempt=number, session_id=session):
                inputs = self.collect_inputs(event)
                if not previous:
                    self.runtime.save_state(key=key, value=dict(session_id=session, inputs=asdict(inputs)))
                prompt = json.dumps(dict(attempt=asdict(inputs), paths=self.resolve_evidence(inputs)),
                                    ensure_ascii=False, indent=2)
                deadline = self.runtime.load_record("run").get("deadline")
                timeout = None if deadline is None else deadline - time.time()
                if timeout is not None and timeout <= 0:
                    raise TimeoutError("Search time budget exhausted")
                if run_agent(archive, prompt, archive=archive, role="performance_experience",
                             user_prompt=user_prompt, timeout=timeout):
                    raise ValueError(f"Experience delivery failed: {archive}")
                self.history.pop(attempt, None)
        except Exception as error:
            # Progress.stage 已将失败写入进度日志，下一轮仍能读取原生经验。
            print(f"Experience unavailable for {attempt}: {error}", flush=True)

    def load_diagnosis(self, parent):
        """按父快照复用诊断结果。"""
        return self.runtime.load_state(f"diagnosis:{parent}")

    def save_diagnosis(self, parent, diagnosis):
        """返回 Co-RSI 持久化后的诊断结果。"""
        return self.runtime.save_state(key=f"diagnosis:{parent}", value=diagnosis)


def merge_history(ctx, attempts=()):
    """在算子进程内合并本次运行的实现说明和框架评测，保留其他输入。"""
    inputs = dict(ctx.inputs)
    summaries = {item["attempt_id"]: item for item in inputs.pop("implementation_history", ())}
    failed_stages = {item.attempt_id: item.failed_stage for item in attempts if item.failed_stage}
    run_id = ctx.config["run_id"]
    rows = []
    promoted = {}
    for record in ctx.experiences:
        attempt = record["attempt_id"]
        current_run = record["run_id"] == run_id
        summary = summaries.get(attempt, {}) if current_run else {}

        # 旧归档可能没有单独的父版本评测，按同一实验的晋级快照回查。
        parent = promoted.get((record["run_id"], record["parent_id"]))
        candidate = None
        for evaluation in record["evaluations"]:
            if evaluation["split"] != "val" or not evaluation["complete"] or evaluation["coverage"] != 1:
                continue
            metrics = dict(evaluation["metrics"])
            if metrics.get("peak_host_memory_gib") == 0:
                metrics["peak_host_memory_gib"] = None
            if evaluation["evaluation_id"] == f"{attempt}:candidate-val":
                candidate = metrics
            else:
                parent = metrics
        if candidate is not None and record["status"] == "promoted":
            promoted[record["run_id"], record["candidate_id"]] = candidate
        experience = Experience(
            run_id=record["run_id"], attempt_id=attempt, status=record["status"],
            parent_id=record["parent_id"], candidate_id=record["candidate_id"],
            parent_metrics=parent, candidate_metrics=candidate,
            failed_stage=failed_stages.get(attempt) if current_run else None,
            what=summary.get("what"), reference=summary.get("reference"),
            change=summary.get("change"), expectation=summary.get("expectation"),
            actual=summary.get("actual"), experience=summary.get("experience"),
            experience_session_id=summary.get("experience_session_id"),
        )
        rows.append(experience.to_record())
    return replace(ctx, inputs=inputs, experiences=tuple(rows))


def render_history(records) -> str:
    """诊断和优化使用同一份历史，每行对应一次尝试。"""
    header = "## 优化历史\n历史记录仅供参考。parent_metrics 和 candidate_metrics 来自正式 Val。improvement_percent 只计算 MFU 相对提升，null 表示无有效测量。"
    lines = [json.dumps(row, ensure_ascii=False) for row in records]
    return "\n".join([header, *lines])


def public_feedback(execution: dict, receipt: dict, data: AdapterOutput, directory: Path) -> dict:
    """组装可公开的资源测量和 Profile 信息，正式评分由 benchmark 计算。"""
    feedback = _summarize_ranks(data)
    measurements = feedback["measurements"]
    measurements.update(
        execution_name=execution["name"], elapsed_seconds=receipt["elapsed_seconds"],
        adapter_sha256=receipt["adapter_sha256"],
    )
    if execution["profile"]:
        measurements["profiled_step_count"] = len(data.profiled_steps)
        feedback["profiles"] = [dict(directory=str(directory), summary=data.profile_summary,
                                     profile_artifacts=data.profile_artifacts)]
    return feedback


def _summarize_ranks(data: AdapterOutput) -> dict:
    """汇总所有 rank 的设备内存和主机 RSS 峰值。"""
    device = {
        str(rank.rank): dict(peak_allocated_bytes=rank.memory.peak_allocated_bytes,
                             peak_reserved_bytes=rank.memory.peak_reserved_bytes)
        for rank in data.ranks
    }
    host = {str(rank.rank): rank.peak_host_rss_bytes
            for rank in data.ranks if rank.peak_host_rss_bytes is not None}
    workload = data.workload
    measurements = dict(
        gbs=workload.gbs, mbs=workload.mbs, seq=workload.seq, world_size=data.world_size,
        allocator_conf=data.ranks[0].memory.allocator_conf,
        peak_rank_host_rss_bytes=max(host.values()) if len(host) == data.world_size else None,
    )
    for kind in ("allocated", "reserved"):
        measurements[f"peak_device_{kind}_bytes"] = max(rank[f"peak_{kind}_bytes"] for rank in device.values())
    return dict(measurements=measurements, device_memory_by_rank=device, host_rss_by_rank=host)
