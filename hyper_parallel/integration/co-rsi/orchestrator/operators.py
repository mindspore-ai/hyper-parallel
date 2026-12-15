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

"""Rollout, diagnosis, optimization and promotion operators for performance search."""

import json
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from corsi.adapters.workers.agentic.workspace import scan, staging
from corsi.contracts.interfaces import DiagnoseOperator
from corsi.contracts.models import Decision, DiagnosisReport
from corsi.contracts.validation import InvalidOperatorOutput, OperatorConfigurationError
from corsi.kernel.execution.supervisor import encode
from corsi.substrate.configuration import fields, integer, number, text
from corsi.substrate.storage._archive_storage import read_regular
from library.common.operators.gate.simple_hillclimb_gate import SimpleHillclimbGate
from library.common.operators.optimize.agentic_mutator import AgenticMutator
from library.common.operators.rollout.cached_failure_sampler import CachedFailureSampler

from config import GATE_MIN_RELATIVE_IMPROVEMENT, MAX_PRODUCT_BYTES
from agent import run_agent
from experience import merge_history, render_history
from util import passed, require


class ProfileRollout(CachedFailureSampler):
    def plan_rollout(self, parent, train_tasks, cached_results, ctx):
        ready = tuple(cache for cache in cached_results if passed(cache.report) and self._profile_available(cache.report))
        return super().plan_rollout(parent, train_tasks, ready, ctx)

    @staticmethod
    def _profile_available(report):
        items = report.get("items", ())
        for item in items:
            profiles = item.get("public_feedback", {}).get("profiles", ())
            if not profiles or not all(ProfileRollout._profile_files_exist(profile) for profile in profiles):
                return False
        return bool(items)

    @staticmethod
    def _profile_files_exist(profile):
        artifacts = profile["profile_artifacts"]
        root = Path(profile["directory"])
        return bool(artifacts) and all((root / path).is_file() for path in artifacts)


class PerformanceDiagnoser(DiagnoseOperator):
    """Run a read-only diagnosis and return its validated session report."""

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
        self.objective = objective
        self.user_prompt = user_prompt
        self.archive_root = Path(archive_root)
        self.timeout = timeout
        self.max_product_bytes = max_product_bytes

    def diagnose(self, parent, rollout, ctx) -> DiagnosisReport:
        """Stage the parent source and deliver the report directly to chat."""
        require(rollout["split"] == "train" and rollout["snapshot_id"] == parent.snapshot_id,
                "Diagnosis requires this parent's Train feedback")
        ctx = merge_history(ctx)
        archive = self.archive_root / str(uuid4())
        files = {name: parent.read_bytes(name) for name in parent.list_paths()}
        # 临时工作区仅提供源码阅读，诊断报告直接交付到独立会话目录。
        with staging(files, self.max_product_bytes) as (_, workspace, _):
            evidence = json.dumps(encode(dict(rollout=rollout, inputs=dict(ctx.inputs))), ensure_ascii=False)
            prompt = (
                f"{self.objective}\n\n## 源码目录\n\n{workspace}\n\n"
                f"## 本轮证据\n\n{evidence}\n\n"
                + render_history(ctx.experiences)
            )
            ctx.record("agentic-input", dict(session_id=archive.name, prompt=prompt, backend="codex"))
            exit_code = run_agent(workspace, prompt, archive=archive,
                                  role="performance_diagnose", user_prompt=self.user_prompt, timeout=self.timeout)
            if exit_code:
                raise InvalidOperatorOutput(f"Diagnosis delivery failed: {archive / 'delivery.json'}")
            require(scan(workspace, self.max_product_bytes) == files, "Diagnosis modified source files")
        report = read_regular(archive, "outputs/reports/diagnosis.md").decode("utf-8")
        return DiagnosisReport(parent.snapshot_id, report)


class PerformanceOptimizer(AgenticMutator):
    """Use common execution instructions with the framework's source delivery."""

    def optimize(self, candidate, diagnosis, ctx):
        return super().optimize(candidate, diagnosis, merge_history(ctx, ctx.history))

    def history_prompt(self, ctx, state):
        return render_history(ctx.experiences)

    def platform_instructions(self) -> str:
        """Leave execution permissions to the shared system prompt."""
        return ""


class PerformanceGate(SimpleHillclimbGate):
    """Compare formal Val scores with a relative MFU improvement margin."""

    noise_fraction = Decimal(str(GATE_MIN_RELATIVE_IMPROVEMENT))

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
