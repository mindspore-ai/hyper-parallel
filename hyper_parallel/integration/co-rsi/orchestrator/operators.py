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

"""定义性能搜索的采集、诊断、优化和晋级算子。"""

import json
import math
from copy import copy
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from corsi.adapters.workers.agentic.workspace import scan, staging
from corsi.contracts.interfaces import DiagnoseOperator, GateOperator
from corsi.contracts.models import Decision, DiagnosisReport
from corsi.contracts.validation import InvalidOperatorOutput, OperatorConfigurationError
from corsi.kernel.execution.supervisor import encode
from corsi.substrate.configuration import fields, integer, number, text
from corsi.substrate.storage._archive_storage import read_regular
from library.common.operators.optimize.agentic_mutator import AgenticMutator
from library.common.operators.rollout.cached_failure_sampler import CachedFailureSampler

from config import (
    GATE_DEVICE_MEMORY_TOLERANCE, GATE_HOST_MEMORY_TOLERANCE, GATE_MFU_TOLERANCE, MAX_PRODUCT_BYTES,
)
from agent import run_agent
from prompts.checks import load_experience
from util import passed, require


class ProfileRollout(CachedFailureSampler):
    """只复用仍可读取采集文件的成功评测。"""

    def plan_rollout(self, parent, train_tasks, cached_results, ctx):
        """剔除失效的采集缓存，再由框架决定是否需要重新采集。"""
        ready = tuple(
            cache for cache in cached_results if passed(cache.report) and self._profile_available(cache.report)
        )
        return super().plan_rollout(parent, train_tasks, ready, ctx)

    @staticmethod
    def _profile_available(report):
        """检查每个任务是否都有可用的采集证据。"""
        items = report.get("items", ())
        for item in items:
            profiles = item.get("public_feedback", {}).get("profiles", ())
            if not profiles or not all(ProfileRollout._profile_files_exist(profile) for profile in profiles):
                return False
        return bool(items)

    @staticmethod
    def _profile_files_exist(profile):
        """确认采集清单非空且列出的文件仍在磁盘上。"""
        artifacts = profile["profile_artifacts"]
        root = Path(profile["directory"])
        return bool(artifacts) and all((root / path).is_file() for path in artifacts)


class PerformanceDiagnoser(DiagnoseOperator):
    """为父快照生成诊断报告，禁止修改候选源码。"""

    @staticmethod
    def normalize_config(config, *, base_dir):
        """诊断 Agent 支持无超时，显式指定时只接受正数秒。"""
        options = fields(config, dict(timeout=None, max_product_bytes=MAX_PRODUCT_BYTES, user_prompt=""),
                         required=("objective", "archive_root"))
        text(options["archive_root"], "archive_root")
        integer(options["max_product_bytes"], "max_product_bytes", minimum=1)
        if options["timeout"] is not None:
            number(options["timeout"], "timeout")
        return options

    def __init__(self, objective: str, archive_root: str, timeout: float | None,
                 max_product_bytes: int = MAX_PRODUCT_BYTES, user_prompt: str = ""):
        """保存诊断所需的实验目标、归档路径和执行限制。"""
        self.objective = objective
        self.user_prompt = user_prompt
        self.archive_root = Path(archive_root)
        self.timeout = timeout
        self.max_product_bytes = max_product_bytes

    def diagnose(self, parent, rollout, ctx) -> DiagnosisReport:
        """在临时目录中读取父快照，将诊断报告交付到独立会话目录。"""
        require(rollout["split"] == "train" and rollout["snapshot_id"] == parent.snapshot_id,
                "Diagnosis requires this parent's Train feedback")
        archive = self.archive_root / str(uuid4())
        files = dict(parent.files)
        # 临时工作区仅提供源码阅读，诊断报告直接交付到独立会话目录。
        with staging(files, self.max_product_bytes) as (_, workspace, _):
            evidence = json.dumps(encode(dict(rollout=rollout, inputs=dict(ctx.inputs))), ensure_ascii=False, indent=2)
            prompt = (
                f"{self.objective}\n\n## 源码目录\n\n{workspace}\n\n"
                f"## 本轮证据\n\n{evidence}\n\n"
            )
            ctx.record("agentic-input", dict(session_id=archive.name, prompt=prompt, backend="codex"))
            exit_code, _ = run_agent(
                workspace, prompt, archive=archive, role="performance_diagnose",
                user_prompt=self.user_prompt, timeout=self.timeout,
                variables={"experience": load_experience(self.archive_root.parent),
                           "optimization": json.loads(self.objective)},
            )
            if exit_code:
                raise InvalidOperatorOutput(f"Diagnosis failed: {archive}; see stderr.log")
            require(scan(workspace, self.max_product_bytes) == files, "Diagnosis modified source files")
        report = read_regular(archive, "outputs/reports/diagnosis.md").decode("utf-8")
        return DiagnosisReport(parent.snapshot_id, report)


class PerformanceOptimizer(AgenticMutator):
    """将诊断和历史经验交给优化 Agent，沿用框架的源码交付流程。"""

    def optimize(self, candidate, diagnosis, ctx):
        """基线修复复用候选交付流程，只替换本次调用的角色模板。"""
        if not ctx.call_id.startswith("repair-"):
            return super().optimize(candidate, diagnosis, ctx)

        repair = copy(self)
        agent = self.config["agent"]
        args = list(agent["args"])
        args[args.index("performance_optimize")] = "prepare_baseline_repair"
        repair.config = dict(self.config, agent=dict(agent, args=args))
        return AgenticMutator.optimize(repair, candidate, diagnosis, ctx)

    def history_prompt(self, ctx, state):
        """历史由程序填入 COMMON 的经验小节，不重复拼接框架历史。"""
        return ""

    def platform_instructions(self) -> str:
        """通用执行规范由公共模板提供，此处不再追加指令。"""
        return ""


@dataclass(frozen=True)
class MetricRule:
    """定义晋级指标的优化方向和相对容差。"""

    name: str
    tolerance: float
    maximize: bool

    def compare(self, parent_metrics: dict, candidate_metrics: dict) -> dict:
        """将不同优化方向统一为正值代表改善，恰好达到容差时继续比较下一项。"""
        parent = Decimal(str(parent_metrics[self.name]))
        candidate = Decimal(str(candidate_metrics[self.name]))
        improvement = candidate - parent if self.maximize else parent - candidate
        # 直接比较绝对差值和容差对应的差值，避免浮点误差改变边界判定。
        margin = parent * Decimal(str(self.tolerance))
        outcome = "within_tolerance"
        if improvement > margin:
            outcome = "improved"
        elif improvement < -margin:
            outcome = "regressed"
        return dict(
            metric=self.name, parent=float(parent), candidate=float(candidate), tolerance=self.tolerance,
            relative_improvement=float(improvement / parent), outcome=outcome,
        )


class PerformanceGate(GateOperator):
    """按 MFU、设备显存、主机内存的顺序，以首个超出容差的指标决定晋级。"""

    retry_safe = True
    priorities = (
        MetricRule("mfu_percent", GATE_MFU_TOLERANCE, maximize=True),
        MetricRule("peak_device_memory_gib", GATE_DEVICE_MEMORY_TOLERANCE, maximize=False),
        MetricRule("peak_host_memory_gib", GATE_HOST_MEMORY_TOLERANCE, maximize=False),
    )

    @classmethod
    def normalize_config(cls, config, *, base_dir):
        """所有实验共用指标容差，拒绝额外配置。"""
        return fields(config, {})

    def decide(self, candidate_val, parent_val, ctx):
        """校验两份正式 Val 结果，保留全部指标的对比供事后分析。"""
        if ctx.config["primary_metric"] != "mfu_percent" or ctx.config["direction"] != "maximize":
            raise OperatorConfigurationError("Performance gate requires maximizing MFU")

        for role, report in (("candidate", candidate_val), ("parent", parent_val)):
            rejection = self._validate_report(role, report)
            if rejection:
                return rejection

        comparisons = [rule.compare(parent_val["metrics"], candidate_val["metrics"]) for rule in self.priorities]
        decisive = next((item for item in comparisons if item["outcome"] != "within_tolerance"), None)
        accepted = decisive is not None and decisive["outcome"] == "improved"
        return Decision(accepted, json.dumps(dict(
            accepted=accepted, decisive_metric=decisive["metric"] if decisive else None,
            reason=decisive["outcome"] if decisive else "all_within_tolerance", comparisons=comparisons,
        )))

    def _validate_report(self, role: str, report: dict) -> Decision | None:
        """评测不完整或缺少有效测量时直接拒绝，防止零占位值被当成资源节省。"""
        items = report.get("items", ())
        if (report.get("split") != "val" or report.get("complete") is not True
                or report.get("coverage") != 1 or not items
                or any(item.get("status") != "graded" for item in items)):
            return Decision(False, json.dumps(dict(accepted=False, reason=f"Invalid {role} evaluation")))
        for rule in self.priorities:
            value = report.get("metrics", {}).get(rule.name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                return Decision(False, json.dumps(dict(
                    accepted=False, reason=f"Invalid {role} measurement", metric=rule.name,
                )))
        return None
