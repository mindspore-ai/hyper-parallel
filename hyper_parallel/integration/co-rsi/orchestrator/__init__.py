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

"""串联精度准备、性能搜索和最终审计。"""

import dataclasses
import json
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from uuid import uuid4

from corsi.orchestration.context import OrchestrationContext
from corsi.run.run_format import create_run
from corsi.substrate.configuration import fields
from corsi.substrate.storage._archive_storage import read_regular
from library.common.orchestrators.default import DefaultOrchestrator

from agent import run_agent
from log import Progress, attempt_number
from prompts.adapter_protocol import AdapterHardware
from recipe import performance_recipe
from task import OptimizationTask
from util import json_object, passed, write_readable_json

from .runtime import VERIFIED, PerformanceRuntime


SINGLE_DEVICE = "prepare_single_device_check"
DISTRIBUTED = "prepare_distributed_check"
NORMAL_SEARCH_ENDINGS = {VERIFIED, "deadline", "attempt_limit"}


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
        preparation = Preparation(task.context, progress, partial(task.remaining, started), task.constraints)

        try:
            with progress.stage("task", task=task.inputs) as outcome:
                evaluation = preparation.prepare_evaluation_settings(task.source_root)
                remaining = preparation.remaining()
                if remaining == 0:
                    raise TimeoutError("Time budget exhausted before search started")
                recipe = performance_recipe(task, evaluation, remaining)
                with create_run(recipe, run_dir=task.output / "run",
                                cancelled=lambda: preparation.remaining() == 0) as run:
                    progress.run_id = run.run_id
                    return self._search(run, progress, outcome)
        except (InterruptedError, TimeoutError, ValueError) as error:
            print(str(error), flush=True)
            return 1

    @staticmethod
    def _search(run, progress, outcome):
        """搜索正常结束后对选中的快照执行最终 Test，按审计结果确定退出码。"""
        result = run.run()
        reason = result.get("reason")
        outcome["reason"] = reason
        selected = result.get("selected_version")
        if not selected or reason not in NORMAL_SEARCH_ENDINGS:
            outcome["status"] = "failed"
            return 1

        # 搜索结束原因决定何时审计，最终 Test 报告决定退出码。
        with progress.stage("verification", snapshot_id=selected) as verification:
            report = run.audit(selected)
            verification["report"] = report
        audit_passed = passed(report)
        outcome["status"] = "completed" if audit_passed else "failed"
        return 0 if audit_passed else 1

    def run(self, ctx: OrchestrationContext) -> dict:
        """用 Co-RSI 的串行搜索，注入性能评测和验收策略。"""
        return super().run(replace(ctx, runtime=PerformanceRuntime(ctx)))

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
        """获取原生 HF 参考数据并交付通过精度对齐的候选源码。"""
        shutil.copytree(
            source_root, self.progress.output / "source", symlinks=True,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", "hf_mfu_artifacts"),
        )
        # 原生 HF 只生成一次有效参考。后续分布式循环只训练适配版，直接对照这份证据。
        self._stage("baseline_hf", retry=True)
        self._stage("prepare_model_analysis")
        self._stage("prepare_model_integration")
        self._stage(SINGLE_DEVICE, retry=True)
        self._stage(DISTRIBUTED, retry=True)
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

    def _stage(self, name, *, retry=False):
        """执行一次准备任务，允许重试时将上次失败信息交给新会话。"""
        failure = "无"
        output = self.progress.output
        while True:
            remaining = self.remaining()
            if remaining == 0:
                raise TimeoutError(f"Time budget exhausted during {name}")
            prompt = json.dumps(
                dict(task=self.task_context, failure=failure),
                ensure_ascii=False, indent=2,
            )
            session_id = str(uuid4())
            archive = output / "chat" / session_id
            try:
                with self.progress.stage(name, session_id=session_id) as result:
                    if run_agent(output, prompt, archive=archive, role=name,
                                 user_prompt=self.user_prompt, timeout=remaining):
                        raise ValueError(f"Agent {name} failed: {archive / 'chat.jsonl'}")
                    result["artifact_dir"] = str(output / name)
                    return
            except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                if not retry:
                    raise
                failure = f"{error}. 失败会话：{session_id}"


def load_record(directory: Path, name: str) -> dict:
    """从指定目录读取必需的 JSON 对象，并在解析错误中标明路径。"""
    return json_object(read_regular(directory, name), str(directory / name))
