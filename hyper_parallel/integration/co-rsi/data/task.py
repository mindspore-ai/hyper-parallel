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

"""Task inputs, archive and shared time budget."""

import argparse
import time
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

from corsi.substrate.configuration import number
from corsi.substrate.json_io import write_json_atomic

DEFAULT_TIMEOUT = 7 * 24 * 60 * 60


@dataclass(frozen=True)
class OptimizationTask:
    """精度准备和性能搜索共享的任务输入。"""

    model_dir: Path
    source_root: Path
    constraints_file: Path
    output: Path
    gbs: int
    mbs: int
    seq: int
    time_budget_minutes: float | None
    target_mfu_percent: float | None

    @classmethod
    def parse(cls, argv: list[str] | None) -> "OptimizationTask":
        """解析参数并验证任务边界。"""
        parser = argparse.ArgumentParser(description="Optimize model MFU")
        for name in ("model-dir", "source-root", "constraints-file", "output"):
            parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
        for name in ("gbs", "mbs", "seq"):
            parser.add_argument(f"--{name}", type=int, required=True)
        parser.add_argument("--time-budget-minutes", type=float)
        parser.add_argument("--target-mfu-percent", type=float)
        task = cls(**vars(parser.parse_args(argv)))
        budget, target = task.time_budget_minutes, task.target_mfu_percent
        if budget is None and target is None:
            parser.error("Provide a time budget, an MFU target, or both")
        if budget is not None and (not isfinite(budget * 60) or budget <= 0):
            parser.error("Time budget must be a finite positive number of minutes")
        if not task.model_dir.is_dir() or not task.source_root.is_dir():
            parser.error("Model and source directories must exist")
        if min(task.gbs, task.mbs, task.seq) <= 0 or task.gbs % task.mbs:
            parser.error("Invalid training dimensions")
        if target is not None and not 0 < target <= 100:
            parser.error("Invalid MFU target")
        if task.output.is_relative_to(task.source_root) or task.source_root.is_relative_to(task.output):
            parser.error("Output overlaps source")
        return task

    @property
    def input_paths(self) -> dict[str, str]:
        """返回传入 Agent 和 Benchmark 的归档路径。"""
        return {
            "task_file": str(self.output / "task.json"),
        }

    def archive(self) -> None:
        """将任务与约束写到输出根目录。"""
        constraints = self.constraints_file.read_text(encoding="utf-8")
        self.output.mkdir(parents=True)
        record = {key: str(value) if isinstance(value, Path) else value for key, value in asdict(self).items()}
        write_json_atomic(self.output / "task.json", dict(record, constraints=constraints))

    def remaining(self, started: float) -> float | None:
        """从同一起点扣除已用时间，避免性能阶段重新计时。"""
        if self.time_budget_minutes is None:
            return None
        return number(self.time_budget_minutes * 60 - (time.monotonic() - started), "remaining budget")
