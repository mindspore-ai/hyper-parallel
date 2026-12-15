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
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import UUID, uuid4

from corsi.substrate.storage._archive_storage import open_regular, read_regular

from agent import run_agent
from log import Progress, attempt_number, session_id
from prompts.checks import EXPERIENCE_FIELDS, experience_history
from prompts.adapter_protocol import AdapterOutput
from util import json_object, passed, require, write_readable_json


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
        """绑定实验顶层的经验文件及框架运行状态。"""
        self.runtime = runtime
        self.output = output
        self.progress = Progress(output, runtime.run_id)
        self.path = (output / "experience.json").resolve()
        if not self.path.exists():
            write_readable_json(self.path, [])

    def record(self, event):
        """父版本短测通常直接复用，将其评测 ID 交给框架一起归档。"""
        parent = (event.get("parent") or {}).get("snapshot_id")
        parent_val = self.runtime.validation_report(parent)["evaluation_id"] if parent else None
        self.runtime.record_experience(event, parent_val_evaluation=parent_val)

    def summarize(self, event: dict, user_prompt: str) -> None:
        """让反思 Agent 追加本轮经验；交付失败不改变正式评测和晋级结果。"""
        attempt = event["attempt_id"]
        number = attempt_number(attempt)
        try:
            history = experience_history(read_regular(self.output, self.path.name), self.output)
            existing = next((row for row in history
                             if (row["run_id"], row["attempt_id"]) == (self.runtime.run_id, attempt)), None)
            if existing is not None:
                self.progress.write("experience", "reused", attempt=number,
                                    session_id=existing["experience_session_id"])
                return
            reason = self.runtime.stop_reason()
            if reason:
                self.progress.write("experience", "skipped", attempt=number, reason=reason)
                return

            key = f"reflection:{attempt}"
            previous = self.runtime.load_state(key)
            session = previous["session_id"] if previous else str(uuid4())
            with self.progress.stage("experience", attempt=number, session_id=session):
                inputs = self.collect_inputs(event)
                if not previous:
                    self.runtime.save_state(key=key, value=dict(session_id=session))
                self._append_experience(inputs, session, history, user_prompt)
        except Exception as error:
            self.progress.write("experience", "unavailable", attempt=number, error=str(error))
            print(f"Experience unavailable for {attempt}: {error}", flush=True)

    def _append_experience(self, inputs: ExperienceInput, session: str, history: list[dict], user_prompt: str) -> None:
        """校验只新增本轮记录，失败时恢复旧内容，成功后统一保存为可读 JSON。"""
        archive = self.output / "chat" / session
        facts = dict(asdict(inputs), experience_session_id=session, evidence=self.resolve_evidence(inputs))
        # Gate 的原因是 JSON 字符串，展开后可直接阅读三项指标及决定晋级的那一项。
        if isinstance(inputs.reason, str):
            try:
                decision = json.loads(inputs.reason)
            except ValueError:
                decision = None
            if isinstance(decision, dict):
                facts["reason"] = decision
        prompt = json.dumps(dict(experience_file=str(self.path), record=facts), ensure_ascii=False, indent=2)
        deadline = self.runtime.load_record("run").get("deadline")
        timeout = None if deadline is None else deadline - time.time()
        if timeout is not None and timeout <= 0:
            raise TimeoutError("Search time budget exhausted")

        try:
            exit_code = run_agent(self.output, prompt, archive=archive, role="performance_experience",
                                  user_prompt=user_prompt, timeout=timeout, archive_outputs=False)
            if exit_code:
                raise ValueError(f"Experience update failed: {archive}")
            updated = experience_history(read_regular(self.output, self.path.name), self.output)
            require(len(updated) == len(history) + 1 and updated[:-1] == history,
                    "Experience must append one record without changing history")
            current = updated[-1]
            require(current.keys() == facts.keys() | set(EXPERIENCE_FIELDS), "Unexpected experience fields")
            require(all(current[key] == value for key, value in facts.items()),
                    "Experience identities, measurements or evidence differ from this attempt")
            write_readable_json(self.path, updated)
        except BaseException:
            write_readable_json(self.path, history)
            raise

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

        evaluations = {
            role: self._evaluation_info(refs[role], include_metrics=role != "profile")
            for role in ("parent", "candidate", "verification", "profile") if role in refs
        }
        return ExperienceInput(
            run_id=self.runtime.run_id, attempt_id=attempt, parent_id=evidence["parent_id"],
            candidate_id=evidence["candidate_id"], status=event["status"], reason=event.get("reason"),
            failed_stage=event.get("stage"), evaluations=evaluations,
            diagnose_session_id=self.runtime.load_state(f"session:{attempt}:diagnose"),
            optimize_session_id=self.runtime.load_state(f"session:{attempt}:optimize"),
        )

    def _evaluation_info(self, evaluation_id: str, *, include_metrics: bool) -> dict:
        """即使评测失败也保留执行 ID，以便反思时查阅原始运行日志。"""
        info = dict(evaluation_id=evaluation_id, execution_ids=[])
        try:
            report = self.runtime.evaluation_report(evaluation_id)
        except (OSError, ValueError):
            return info

        info["snapshot_id"] = report["snapshot_id"]
        info["valid"] = passed(report)
        # 采集任务中的 MFU 和步时是占位值，不能作为性能证据传入。
        if include_metrics and info["valid"]:
            info["metrics"] = report["metrics"]
        for result in report["items"]:
            for call in result.get("calls", ()):
                execution = call.get("execution") or {}
                if execution.get("method") == "execute" and execution.get("execution_id"):
                    info["execution_ids"].append(execution["execution_id"])
        return info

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

    def load_diagnosis(self, parent):
        """按父快照复用诊断结果。"""
        return self.runtime.load_state(f"diagnosis:{parent}")

    def save_diagnosis(self, parent, diagnosis):
        """返回 Co-RSI 持久化后的诊断结果。"""
        return self.runtime.save_state(key=f"diagnosis:{parent}", value=diagnosis)



def public_feedback(execution: dict, execution_info: dict, output: AdapterOutput, directory: Path) -> dict:
    """组装可公开的资源测量和 Profile 信息，正式评分由 benchmark 计算。"""
    feedback = _summarize_ranks(output)
    measurements = feedback["measurements"]
    measurements.update(
        execution_name=execution["name"], elapsed_seconds=execution_info["elapsed_seconds"],
        adapter_sha256=execution_info["adapter_sha256"],
    )
    if execution["profile"]:
        measurements["profiled_step_count"] = len(output.profiled_steps)
        feedback["profiles"] = [dict(directory=str(directory), summary=output.profile_summary,
                                     profile_artifacts=output.profile_artifacts)]
    return feedback


def _summarize_ranks(output: AdapterOutput) -> dict:
    """汇总所有 rank 的设备内存和主机 RSS 峰值。"""
    device = {
        str(rank.rank): dict(peak_allocated_bytes=rank.memory.peak_allocated_bytes,
                             peak_reserved_bytes=rank.memory.peak_reserved_bytes)
        for rank in output.ranks
    }
    host = {str(rank.rank): rank.peak_host_rss_bytes for rank in output.ranks}
    workload = output.workload
    measurements = dict(
        gbs=workload.gbs, mbs=workload.mbs, seq=workload.seq, world_size=output.world_size,
        allocator_conf=output.ranks[0].memory.allocator_conf,
        peak_rank_host_rss_bytes=max(host.values()),
    )
    for kind in ("allocated", "reserved"):
        measurements[f"peak_device_{kind}_bytes"] = max(rank[f"peak_{kind}_bytes"] for rank in device.values())
    return dict(measurements=measurements, device_memory_by_rank=device, host_rss_by_rank=host)
