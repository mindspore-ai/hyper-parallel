#!/usr/bin/env python3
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

"""统一解析角色交付声明并校验实际产物。"""

import math
import re
from dataclasses import dataclass
from pathlib import Path

from corsi.contracts.models import validate_relative_path
from corsi.substrate.configuration import integer
from corsi.substrate.json_io import load_json_strict
from corsi.substrate.storage._archive_storage import read_regular

from config import PRECISION_RTOL, VAL_STEPS
from util import checked_type, json_object, require


def _finite(value):
    """只接受有限整数或浮点数，排除布尔值。"""
    return type(value) in (int, float) and math.isfinite(value)


def _check_first_loss(record: dict, actual: float) -> None:
    """对照同批次的原生 HF 首次损失，参考值为零时要求相等。"""
    reference = record.get("hf_first_loss")
    require(_finite(reference), "Missing HF first loss")
    require(abs(actual - reference) <= PRECISION_RTOL * abs(reference),
            "First loss differs from HF beyond tolerance")


def validate_single_device(record: dict) -> dict:
    """检查单卡前向精度和训练损失，显存不足时要求提供失败原因。"""
    if record.get("status") == "OUT_OF_MEMORY":
        reason = record.get("reason")
        require(isinstance(reason, str) and bool(reason.strip()), "Missing single-card OOM evidence")
        return record
    require(record.get("forward_parity") is True, "Single-device forward parity failed")
    losses = record.get("smoke_loss")
    require(isinstance(losses, list) and len(losses) >= 2 and all(_finite(v) for v in losses)
             and losses[-1] < losses[0], "Single-device smoke loss did not decrease")
    _check_first_loss(record, losses[0])
    return record


def python_compile(content, workspace):
    """文件为合法 Python 源码，必须通过静态编译，检查不执行源码。"""
    compile(content, "<delivered Python>", "exec")


def layout_pass(content, workspace):
    """文件为 JSON 对象，status 字段必须为字符串 PASS。"""
    require(json_object(content).get("status") == "PASS", "Layout pin did not pass")


def parallel_config(content, workspace):
    """文件为 JSON 对象，world_size 必须为大于等于 1 的整数，记录推荐并行配置。"""
    parallel = json_object(content)
    require(isinstance(parallel.get("allocator_conf", ""), str), "Invalid allocator_conf")
    size = parallel.get("world_size")
    require(type(size) is int and size >= 1, "Invalid world_size")


def hardware_info(content, workspace):
    """JSON 对象包含非空 device、source、source_quote，unit 为 dense_tflops_per_die，
    peak_tflops_per_device 为有限正数。
    """
    validate_hardware(json_object(content))


def validate_hardware(record: dict) -> None:
    """核对 MFU 计算所需的设备峰值、单位和来源。"""
    for key in ("device", "source", "source_quote"):
        require(isinstance(record.get(key), str) and bool(record[key].strip()), f"Missing {key}")
    require(record.get("unit") == "dense_tflops_per_die", "Invalid hardware unit")
    peak = record.get("peak_tflops_per_device")
    require(_finite(peak) and peak > 0, "Invalid peak_tflops_per_device")


def validate_evaluation(settings: dict) -> None:
    """在评分前校验硬件、分配器与参与设备数。"""
    validate_hardware(settings["hardware"])
    require(isinstance(settings["allocator_conf"], str), "Expected an allocator configuration string")
    integer(settings.get("world_size"), "world_size", 1)


def single_device(content, workspace):
    """检查 S2 的前向对齐、首次损失和训练冒烟结果。"""
    validate_single_device(json_object(content))


def distributed_replay(content, workspace):
    """校验 S3 等价性判定和正式评测将复用的逐步训练记录。"""
    record = json_object(content)
    parallel = json_object(read_regular(workspace, "prepare_model_analysis/parallel.json"))
    require(record.get("parallel") == parallel, "Replay differs from recommended layout")
    verdicts = record.get("equivalence")
    require(isinstance(verdicts, list) and verdicts, "Missing distributed equivalence results")
    for verdict in verdicts:
        require(isinstance(verdict, str) and verdict.startswith("[judge] PASS | "),
                "Distributed equivalence check did not pass")

    initial = record.get("initial_state")
    require(isinstance(initial, str) and bool(initial.strip()), "Missing initial state digest")
    steps = record.get("steps")
    require(isinstance(steps, list) and len(steps) == VAL_STEPS,
            f"Expected {VAL_STEPS} replay steps")
    for index, step in enumerate(steps, start=1):
        require(isinstance(step, dict) and isinstance(step.get("input_hash"), str)
                and bool(step["input_hash"].strip()), f"Missing step {index} input hash")
        require(all(_finite(step.get(key)) for key in ("loss", "grad_norm", "learning_rate")),
                f"Invalid step {index} metrics")

    # 单卡无法完成对比时，在分布式布局补验首次损失。
    single = json_object(read_regular(workspace, "prepare_single_device_check/precision.json"))
    if single.get("status") == "OUT_OF_MEMORY":
        _check_first_loss(record, steps[0]["loss"])


EXPERIENCE_FIELDS = ("reference", "change", "expectation", "actual", "experience")


def load_experience(output: Path) -> list[dict]:
    """从实验目录读取已校验的优化历史。"""
    return experience_history(read_regular(output, "experience.json"), output)


def experience_history(content: bytes, workspace: Path) -> list[dict]:
    """顶层经验文件为 JSON 数组，每轮 ID 唯一，五个经验字段均为非空文本。"""
    records = checked_type(load_json_strict(content), list, "experience history")
    identities = set()
    for record in records:
        checked_type(record, dict, "experience record")
        for key in ("run_id", "attempt_id", "status", "experience_session_id", *EXPERIENCE_FIELDS):
            value = record.get(key)
            require(isinstance(value, str) and bool(value.strip()), f"Invalid experience field: {key}")
        require(re.fullmatch(r"attempt-[0-9]+", record["attempt_id"]) is not None, "Invalid experience attempt_id")
        identity = (record["run_id"], record["attempt_id"])
        require(identity not in identities, f"Duplicate experience: {identity}")
        identities.add(identity)
        checked_type(record.get("evaluations"), dict, "experience evaluations")
        checked_type(record.get("evidence"), dict, "experience evidence")
    return records


CHECKS = {check.__name__: check for check in (
    python_compile, layout_pass, parallel_config, hardware_info,
    single_device, distributed_replay, experience_history,
)}


def check_output(content: bytes, *, checks: list | tuple, workspace) -> None:
    """按声明的检查名称校验产物内容。"""
    require(bool(content.strip()), "Empty output file")
    for name in checks:
        CHECKS[name](content, workspace)


def split_prompt_sections(prompt: str) -> tuple[str, str, str]:
    """校验三段式模板并返回目标、任务和产物正文。"""
    headings = re.findall(r"^## [^\r\n]+", prompt, flags=re.MULTILINE)
    require([heading.rstrip() for heading in headings] == ["## 目标", "## 任务", "## 产物"],
            "Expected goal, task and products")
    prefix, goal, task, products = re.split(r"^## (?:目标|任务|产物)[ \t]*\r?$", prompt, flags=re.MULTILINE)
    require(not prefix.strip() and bool(goal.strip()) and bool(task.strip()), "Missing goal or task")
    return goal.strip(), task.strip(), products.strip()


def parse_output_declarations(prompt: str) -> list[dict]:
    """从三段式角色模板的产物段读取 JSON 声明，空段表示没有必需文件。"""
    _, _, content = split_prompt_sections(prompt)
    outputs = load_json_strict(content) if content else []
    require(isinstance(outputs, list) and all(isinstance(item, dict) for item in outputs),
             "Expected a list of output declarations")
    return outputs


@dataclass(frozen=True)
class RequiredOutput:
    """描述一个必需产物的路径、归属范围和校验方式。"""

    path: str
    scope: str
    checks: tuple[str, ...]
    description: str

    @property
    def artifact(self) -> str:
        """返回产物相对于当前会话归档目录的路径。"""
        return f"outputs/{self.path}"

    def validate(self, content: bytes, workspace: Path) -> None:
        """按模板声明的顺序执行该文件的全部检查。"""
        check_output(content, checks=self.checks, workspace=workspace)


def parse_required_outputs(prompt: str) -> list[RequiredOutput]:
    """校验文件声明、检查名称和路径唯一性。"""
    declarations = parse_output_declarations(prompt)
    outputs = []
    for item in declarations:
        require(item.keys() <= {"path", "scope", "checks", "description"}, "Unknown output field")
        path = item.get("path")
        validate_relative_path(path)
        scope = item.get("scope", "workspace")
        require(scope in ("workspace", "session"), f"Invalid output scope: {path}")
        checks = checked_type(item.get("checks", []), list, "output checks")
        require(all(isinstance(name, str) and name in CHECKS for name in checks), f"Unknown check: {path}")
        description = item.get("description")
        require(isinstance(description, str) and bool(description.strip()), f"Missing output description: {path}")
        outputs.append(RequiredOutput(path=path, scope=scope, checks=tuple(checks), description=description))
    require(len({output.path for output in outputs}) == len(outputs), "Duplicate required output path")
    return outputs
