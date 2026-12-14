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

"""先准备精度交付，再运行 Co-RSI 性能搜索。"""

import json
import shutil
import time
from uuid import uuid4

from corsi.run.run_format import create_run

from agent import run_agent
from data.plan import EvaluationPlan, PrecisionDelivery
from data.recipe import PerformanceRecipe
from data.task import DEFAULT_TIMEOUT, OptimizationTask
from log import Progress
from orchestrator import passed
from util import ROOT, render_prompt


BUDGET_STOP_REASONS = {"deadline", "attempt_limit"}


def optimize_precision(task: OptimizationTask, started: float, session_id: str | None = None) -> PrecisionDelivery:
    """在独立副本中执行一次精度准备，返回通过校验的源码。"""
    directory = task.output / "precision"
    workspace = directory / "source"
    # 新任务的精度结果必须由本次调用生成，不能沿用源码里的旧交付。
    excluded = shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "hf_mfu_artifacts")
    shutil.copytree(task.source_root, workspace, symlinks=True, ignore=excluded)
    remaining = task.remaining(started)
    timeout = DEFAULT_TIMEOUT if remaining is None else remaining
    prompt = render_prompt(
        "precision.md", **task.input_paths, evidence_contract=ROOT / "README.md",
        plan_draft=json.dumps(EvaluationPlan.draft(), ensure_ascii=False, indent=2),
    )
    run_agent(directory, prompt, chat_root=task.output / "chat", role="precision", timeout=timeout,
              session_id=session_id)
    return PrecisionDelivery.from_path(directory)


def optimize_performance(
    task: OptimizationTask, precision: PrecisionDelivery, started: float, *, outcome: dict | None = None,
) -> int:
    """记录搜索结果，同时保留直接从精度交付继续运行的入口。"""
    progress = Progress(task.output)
    with progress.stage("performance") as search:
        code = _run_performance(task, precision, started, progress, search)
        if code and "status" not in search:
            search["status"] = "stopped" if search.get("reason") in BUDGET_STOP_REASONS else "failed"
        if outcome is not None:
            outcome.update(search)
        return code


def _run_performance(
    task: OptimizationTask, precision: PrecisionDelivery, started: float, progress: Progress, outcome: dict,
) -> int:
    deadline = None if task.time_budget_minutes is None else started + task.time_budget_minutes * 60

    def expired() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    if expired():
        outcome.update(status="stopped", reason="deadline")
        return 1
    directory = task.output / "performance" / "run"
    recipe = PerformanceRecipe(task, precision, directory, task.remaining(started)).resolve()
    with create_run(recipe, run_dir=directory, cancelled=expired) as run:
        result = run.run()
        outcome["reason"] = result.get("reason")
        selected = result.get("selected_version")
        if not selected:
            return 1
        if task.target_mfu_percent is not None:
            return 0 if result.get("acceptance_passed") is True else 1
        if result["reason"] not in BUDGET_STOP_REASONS:
            return 1
        with progress.stage("verification", snapshot_id=selected) as verification:
            report = run.audit(selected)
            verification.update(progress.evaluation(report))
            if not passed(report):
                outcome.update(status="failed", reason="verification_failed", error=verification.get("error"))
                return 1
            return 0


def main(argv: list[str] | None = None) -> int:
    """精度证据通过后才分配剩余预算给性能搜索。"""
    task = OptimizationTask.parse(argv)
    started = time.monotonic()
    task.archive()
    if task.time_budget_minutes is None:
        print("未指定时间预算，单阶段超时默认为 7 天。", flush=True)

    progress = Progress(task.output)
    with progress.stage("task", gbs=task.gbs, mbs=task.mbs, seq=task.seq,
                        budget_minutes=task.time_budget_minutes, target_mfu=task.target_mfu_percent) as outcome:
        session_id = str(uuid4())
        with progress.stage("precision", session_id=session_id):
            precision = optimize_precision(task, started, session_id)

        return optimize_performance(task, precision, started, outcome=outcome)


if __name__ == "__main__":
    raise SystemExit(main())
