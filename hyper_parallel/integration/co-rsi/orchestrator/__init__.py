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

"""串联精度准备、性能搜索和统一 Val 验收。"""

import dataclasses
import json
import shutil
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from corsi.orchestration.context import OrchestrationContext
from corsi.run.run_format import create_run
from corsi.substrate.configuration import fields
from corsi.substrate.evaluation.evaluator import Evaluator
from corsi.substrate.storage._archive_storage import read_regular
from library.common.orchestrators.default import DefaultOrchestrator

from agent import run_agent
from config import EVALUATION_SEED
from log import Progress, attempt_number
from prompts.adapter_protocol import AdapterHardware
from recipe import performance_recipe
from task import OptimizationTask
from util import json_object, passed, write_readable_json

from .runtime import VERIFIED, PerformanceRuntime


SINGLE_DEVICE = "prepare_single_device_check"
DISTRIBUTED = "prepare_distributed_check"
NORMAL_SEARCH_ENDINGS = {VERIFIED, "deadline", "attempt_limit"}


class PerformanceEvaluator(Evaluator):
    """为正式评测和评分条件提供相同的默认种子，避免覆盖 Benchmark 的固定种子。"""

    def conditions(self, split: str, *, seed: int | None = None, **options) -> dict:
        """评分条件记录实际执行使用的种子。"""
        return super().conditions(split, seed=EVALUATION_SEED if seed is None else seed, **options)

    def iterate(self, *, seed: int | None = None, **options) -> Iterator:
        """未指定评测级种子时沿用集成配置，显式传入的种子优先。"""
        return super().iterate(seed=EVALUATION_SEED if seed is None else seed, **options)


def normalize_config(config):
    """解析编排器配置，未指定 MFU 目标时仅按时间预算运行。"""
    return fields(config, {"target_mfu_percent": None})


def prepare(config, **requirements):
    """按 Co-RSI 接口返回编排配置，本流程无需额外准备资源。"""
    return normalize_config(config), {}, False


class Orchestrator(DefaultOrchestrator):
    """在精度准备和基线评测通过后执行串行搜索。"""

    def run_experiment(self, task: OptimizationTask) -> int:
        """创建独立的实验目录，按同一时间预算完成准备和搜索。"""
        started = time.monotonic()
        try:
            progress = Progress.create(task.output)
        except FileExistsError:
            print(f"请指定新的或空的实验目录：{task.output}", flush=True)
            return 1
        write_readable_json(task.output / "experience.json", [])
        # 准备阶段只负责模型适配和精度，性能目标留给后续搜索。
        context = task.context
        context.pop("target_mfu_percent")
        preparation = Preparation(context, progress, partial(task.remaining, started), task.constraints)

        try:
            with progress.stage("task", task=task.inputs, runtime=context["runtime"]) as outcome:
                evaluation = preparation.prepare_evaluation_settings(task.source_root)
                remaining = preparation.remaining()
                if remaining == 0:
                    raise TimeoutError("Time budget exhausted before search started")
                recipe = performance_recipe(task, evaluation, remaining)
                with create_run(recipe, run_dir=task.output / "run",
                                cancelled=lambda: preparation.remaining() == 0) as run:
                    progress.run_id = run.run_id
                    return self._search(run, outcome)
        except (InterruptedError, TimeoutError, ValueError) as error:
            print(str(error), flush=True)
            return 1

    @staticmethod
    def _search(run, outcome):
        """使用选中快照已有的 Val 结果确定退出码。"""
        result = run.run()
        reason = result.get("reason")
        outcome["reason"] = reason
        selected = result.get("selected_version")
        if not selected or reason not in NORMAL_SEARCH_ENDINGS:
            outcome["status"] = "failed"
            return 1

        accepted = result["acceptance_passed"]
        outcome.update(
            status="completed" if accepted else "failed", snapshot_id=selected,
            evaluation_id=result["selected_evaluation"]["evaluation_id"], mfu=result["metrics"]["mfu_percent"],
        )
        return 0 if accepted else 1

    def run(self, ctx: OrchestrationContext) -> dict:
        """用 Co-RSI 的串行搜索，注入性能评测和验收策略。"""
        # Recipe 不接受 evaluation.seed，在本次编排内同时补齐执行与评分条件的默认值。
        with patch("corsi.kernel.runtime.Evaluator", PerformanceEvaluator):
            runtime = PerformanceRuntime(ctx)
            baseline = runtime.establish_baseline(ctx.root)
            if not passed(baseline):
                return runtime.finish(runtime.stop_reason() or "baseline_failed", [])
            return super().run(replace(ctx, runtime=runtime, root=baseline["snapshot_id"]))

    @staticmethod
    def attempt(policy, attempt, versions, history):
        """执行一轮原生搜索，并将父快照和晋级结果写入进度日志。"""
        with policy.progress.stage("attempt", attempt=attempt_number(attempt)) as result:
            DefaultOrchestrator.attempt(policy, attempt, versions, history)
            event = policy.terminal(attempt)
            result.update(parent=(event.get("parent") or {}).get("snapshot_id"),
                          accepted=event["status"] == "promoted", outcome=event["status"])


@dataclass(frozen=True)
class Preparation:
    """共享各准备阶段的任务参数、进度记录与剩余时间。"""

    task_context: dict
    progress: Progress
    remaining: Callable[[], float | None]
    user_prompt: str

    def prepare_evaluation_settings(self, source_root: Path) -> dict:
        """按 S0 至 S3 完成模型适配和精度验证，交付候选源码。"""
        shutil.copytree(
            source_root, self.progress.output / "source", symlinks=True,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "hf_mfu_artifacts"),
        )
        self._stage("prepare_model_analysis")
        self._stage("prepare_model_integration")
        self._stage(SINGLE_DEVICE)
        self._stage(DISTRIBUTED)
        return self.evaluation_settings()

    def evaluation_settings(self) -> dict:
        """正式评测沿用分布式对齐阶段的设备数和分配器配置。"""
        directory = self.progress.output / "prepare_model_analysis"
        parallel = load_record(directory, "parallel.json")
        # 调研报告可包含额外证据，适配器请求只接收协议声明的字段。
        report = load_record(directory, "hardware.json")
        hardware = {item.name: report[item.name] for item in dataclasses.fields(AdapterHardware)}
        return dict(hardware=hardware,
                    allocator_conf=parallel.get("allocator_conf", ""), world_size=parallel["world_size"])

    def _stage(self, name):
        """调用准备角色并记录结果，失败重试统一由 run_agent 负责。"""
        prompt = json.dumps(dict(task=self.task_context), ensure_ascii=False, indent=2)
        output = self.progress.output
        remaining = self.remaining()
        if remaining == 0:
            raise TimeoutError(f"Time budget exhausted during {name}")
        session_id = str(uuid4())
        archive = output / "chat" / session_id
        with self.progress.stage(name, session_id=session_id) as result:
            exit_code, reason = run_agent(
                output, prompt, archive=archive, role=name, user_prompt=self.user_prompt, timeout=remaining,
            )
            if exit_code:
                raise ValueError(reason)
            result["artifact_dir"] = str(output / name)


def load_record(directory: Path, name: str) -> dict:
    """从指定目录读取必需的 JSON 对象，并在解析错误中标明路径。"""
    return json_object(read_regular(directory, name), str(directory / name))
