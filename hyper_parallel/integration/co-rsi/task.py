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

"""解析实验输入并管理精度准备与性能搜索共享的时间预算。"""

import argparse
import time
from dataclasses import asdict, dataclass, field
from functools import cached_property
from math import isfinite
from pathlib import Path

from config import PRECISION_RTOL


@dataclass(frozen=True)
class OptimizationTask:
    """精度准备和性能搜索共享的任务输入。"""

    model_dir: Path
    source_root: Path
    constraints: str
    output: Path
    gbs: int
    mbs: int
    seq: int
    time_budget_minutes: float | None
    target_mfu_percent: float | None
    runtime: dict = field(default_factory=dict)

    @classmethod
    def parse(cls, argv: list[str] | None) -> "OptimizationTask":
        """解析参数并验证任务边界。"""
        parser = argparse.ArgumentParser(description="Optimize model MFU")
        for name in ("model-dir", "source-root", "output"):
            parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
        constraints = parser.add_mutually_exclusive_group()
        constraints.add_argument("--constraints", default="")
        constraints.add_argument("--constraints-file", type=Path)
        for name in ("gbs", "mbs", "seq"):
            parser.add_argument(f"--{name}", type=int, required=True)
        parser.add_argument("--time-budget-minutes", type=float)
        parser.add_argument("--target-mfu-percent", type=float)
        runtime = parser.add_argument_group("训练环境和硬件参考")
        runtime.add_argument("--training-python")
        runtime.add_argument("--training-env")
        runtime.add_argument("--preferred-fsdp-size", type=int)
        runtime.add_argument("--device")
        runtime.add_argument("--peak-tflops-per-device", type=float)
        runtime.add_argument("--peak-source")
        args = vars(parser.parse_args(argv))
        settings = {key: args.pop(key) for key in (
            "training_python", "training_env", "preferred_fsdp_size", "device", "peak_tflops_per_device", "peak_source",
        )}
        size = settings["preferred_fsdp_size"]
        peak = settings["peak_tflops_per_device"]
        if size is not None and size <= 0:
            parser.error("Preferred FSDP size must be positive")
        if peak is not None and (not isfinite(peak) or peak <= 0):
            parser.error("Peak TFLOPS must be finite and positive")
        args["runtime"] = {key: value for key, value in settings.items() if value is not None}
        constraints_file = args.pop("constraints_file")
        if constraints_file is not None:
            try:
                args["constraints"] = constraints_file.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                parser.error(f"Cannot read constraints file {constraints_file}: {error}")
        task = cls(**args)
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

    @cached_property
    def inputs(self) -> dict:
        """将路径转换为字符串，供任务归档和评测配置复用。"""
        # 启动环境只供编排和 Agent 使用，保持 AdapterTask 的输入协议不变。
        inputs = asdict(self)
        inputs.pop("runtime")
        return {key: str(value) if isinstance(value, Path) else value for key, value in inputs.items()}

    @property
    def context(self) -> dict:
        """用户约束通过 USER 单独传递，其余实验参数作为任务上下文。"""
        context = {key: value for key, value in self.inputs.items() if key != "constraints"}
        context["runtime"] = dict(self.runtime, precision_rtol=PRECISION_RTOL,
                                  adapter_protocol=str(Path(__file__).parent / "prompts" / "adapter_protocol.py"))
        return context

    def remaining(self, started: float) -> float | None:
        """从同一起点扣除已用时间，避免性能阶段重新计时。"""
        if self.time_budget_minutes is None:
            return None
        return max(0.0, self.time_budget_minutes * 60 - (time.monotonic() - started))
