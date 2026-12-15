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

"""Share output checks between prompt generation and delivery validation."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

from corsi.contracts.models import validate_relative_path
from corsi.substrate.configuration import integer
from corsi.substrate.json_io import load_json_strict
from corsi.substrate.storage._archive_storage import read_regular

from config import LONG_VAL_STEPS, PRECISION_RTOL
from util import checked_type, json_object, require


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_reference(record: dict, steps: int, reference: dict | None = None) -> dict:
    """Validate contiguous reference records and optional HF precision parity."""
    initial = record.get("initial_state")
    require(isinstance(initial, str) and bool(initial), "Missing initial state digest")
    records = record.get("steps")
    require(isinstance(records, list) and len(records) == steps, f"Expected {steps} reference steps")
    if reference is not None:
        require(initial == reference["initial_state"], "Initial state differs from HF")
    for index, step in enumerate(records):
        require(isinstance(step, dict) and isinstance(step.get("input_hash"), str)
                 and bool(step["input_hash"]), f"Missing step {index + 1} input hash")
        require(all(_finite(step.get(key)) for key in ("loss", "grad_norm", "learning_rate")),
                 f"Invalid step {index + 1} metrics")
        if reference is not None:
            expected = reference["steps"][index]
            for key in ("input_hash", "learning_rate"):
                require(step[key] == expected[key], f"Step {index + 1}: {key} differs from HF")
            for key in ("loss", "grad_norm"):
                require(abs(step[key] - expected[key]) <= PRECISION_RTOL * abs(expected[key]),
                         f"Step {index + 1}: {key} differs from HF beyond {PRECISION_RTOL:.0%}")
    return record


def validate_single_device(record: dict) -> dict:
    """Validate forward parity and smoke loss, or a documented OOM."""
    if record.get("status") == "OUT_OF_MEMORY":
        reason = record.get("reason")
        require(isinstance(reason, str) and bool(reason.strip()), "Missing single-card OOM evidence")
        return record
    require(record.get("forward_parity") is True, "Single-device forward parity failed")
    losses = record.get("smoke_loss")
    require(isinstance(losses, list) and len(losses) >= 2 and all(_finite(v) for v in losses)
             and losses[-1] < losses[0], "Single-device smoke loss did not decrease")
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
    """Validate the hardware fields consumed by MFU scoring."""
    for key in ("device", "source", "source_quote"):
        require(isinstance(record.get(key), str) and bool(record[key].strip()), f"Missing {key}")
    require(record.get("unit") == "dense_tflops_per_die", "Invalid hardware unit")
    peak = record.get("peak_tflops_per_device")
    require(_finite(peak) and peak > 0, "Invalid peak_tflops_per_device")


def validate_evaluation(settings: dict) -> None:
    """Validate the grading configuration before scoring any snapshots."""
    validate_hardware(settings["hardware"])
    require(isinstance(settings["allocator_conf"], str), "Expected an allocator configuration string")
    integer(settings.get("world_size"), "world_size", 1)


def hf_reference(content, workspace):
    """JSON 对象包含非空 initial_state 和 配置指定数量的连续 steps 记录。
    每步包含非空 input_hash，以及有限数值 learning_rate、loss、grad_norm。
    """
    validate_reference(json_object(content), LONG_VAL_STEPS)


def single_device(content, workspace):
    """JSON 对象的 forward_parity 为 true，smoke_loss 至少包含两个有限数值且末值小于首值。
    实跑 OOM 时，可改为 status=OUT_OF_MEMORY，并提供非空 reason 和实际运行证据。
    """
    validate_single_device(json_object(content))


def distributed_replay(content, workspace):
    """JSON 对象包含非空 initial_state 和 配置指定数量的逐步 steps 记录，
    每步包含非空 input_hash 和有限数值 learning_rate、loss、grad_norm。
    parallel 等于 prepare_model_analysis/parallel.json 的推荐配置。
    对照 baseline_hf/reference.json，initial_state、逐步 input_hash 和 learning_rate 相同，
    每步 loss 和 grad_norm 相对误差不超过 {PRECISION_RTOL:.0%}，参考值为零时要求相等。
    """
    record = json_object(content)
    parallel = json_object(read_regular(workspace, "prepare_model_analysis/parallel.json"))
    reference = json_object(read_regular(workspace, "baseline_hf/reference.json"))
    validate_replay(record, parallel, reference, LONG_VAL_STEPS)


def validate_replay(record: dict, parallel: dict, reference: dict, steps: int) -> dict:
    """Validate recommended layout and per-step HF parity together."""
    require(record.get("parallel") == parallel, "Replay differs from recommended layout")
    return validate_reference(record, steps, reference)


EXPERIENCE_FIELDS = ("what", "reference", "change", "expectation", "actual", "experience")


def experience_summary(content, workspace):
    """经验记录的六个字段均为非空白文本，允许用自然语言说明信息缺失。"""
    record = json_object(content)
    for key in EXPERIENCE_FIELDS:
        value = record.get(key)
        require(isinstance(value, str) and bool(value.strip()), f"Invalid {key}: expected nonblank text")


CHECKS = {check.__name__: check for check in (
    python_compile, layout_pass, parallel_config, hardware_info, hf_reference,
    single_device, distributed_replay, experience_summary,
)}


def check_output(content: bytes, *, checks: list | tuple, workspace) -> None:
    """Validate any declared output through the same named check functions."""
    require(bool(content.strip()), "Empty output file")
    for name in checks:
        CHECKS[name](content, workspace)


def parse_output_declarations(prompt: str) -> list[dict]:
    """Read output declarations directly from the role prompt."""
    sections = re.split(r"^## 输出[ \t]*\r?$", prompt, flags=re.MULTILINE)
    require(len(sections) == 2, "Expected one required output section")
    output_sections = re.split(r"^## 要求[ \t]*\r?$", sections[1], flags=re.MULTILINE)
    require(len(output_sections) == 2, "Expected requirements after outputs")
    content = output_sections[0].strip()
    outputs = load_json_strict(content) if content else []
    require(isinstance(outputs, list) and all(isinstance(item, dict) for item in outputs),
             "Expected a list of output declarations")
    return outputs


@dataclass(frozen=True)
class RequiredOutput:
    """One file declared by the prompt, with its destination and content rules."""

    path: str
    scope: str
    checks: tuple[str, ...]
    description: str

    @property
    def artifact(self) -> str:
        """Return the file's path relative to the session archive."""
        return f"outputs/{self.path}"

    def validate(self, content: bytes, workspace: Path) -> None:
        """Run the checks described in the rendered prompt."""
        check_output(content, checks=self.checks, workspace=workspace)


def parse_required_outputs(prompt: str) -> list[RequiredOutput]:
    """Validate file declarations before rendering or agent execution."""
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
