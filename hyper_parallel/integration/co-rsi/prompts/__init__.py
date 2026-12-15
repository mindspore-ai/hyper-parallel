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

"""渲染角色交付要求，并按来源组装 Agent 的完整提示词。"""

import json
import time
from dataclasses import asdict
from pathlib import Path
from string import Template

import config

from .checks import RequiredOutput, parse_required_outputs

PROMPTS = Path(__file__).resolve().parent


def render_prompt(
    *, user: str, role: str, context: str, workspace: Path, archive: Path, variables: dict | None = None,
) -> tuple[str, list[RequiredOutput]]:
    """渲染角色和 COMMON，返回完整提示词及必需产物；残留占位符时抛出异常。"""
    values = {"experience": [], "failure": "无", **(variables or {}), "archive": str(archive)}
    optimization = values.pop("optimization", None)
    if optimization is not None:
        target = optimization["target_mfu_percent"]
        goal = f"MFU 达到 {target:g}%" if target is not None else "尽量提高 MFU，未设置达标阈值"
        total = optimization["time_budget_minutes"]
        deadline = optimization["deadline_epoch"]
        budget = "时间预算：不限。"
        if deadline is not None:
            remaining = max(0, deadline - time.time()) / 60
            elapsed = max(0, total - remaining)
            budget = f"时间预算：共 {total:g} 分钟，已用约 {elapsed:.1f} 分钟，剩余约 {remaining:.1f} 分钟。"
        values["OPTIMIZATION_POLICY"] = (
            f"优化目标：精度通过，{goal}。优先按预计完整步 MFU 收益选择方案。\n\n"
            f"{budget}\n\n"
            "Gate 相对父版本依次比较："
            f"MFU（越高越好，容差 {config.GATE_MFU_TOLERANCE * 100:g}%）、"
            f"显存（越低越好，{config.GATE_DEVICE_MEMORY_TOLERANCE * 100:g}%）、"
            f"主机内存（越低越好，{config.GATE_HOST_MEMORY_TOLERANCE * 100:g}%）。"
            "改善超过容差则晋级，退化超过则淘汰，容差内（含边界）比较下一项；全部在容差内则淘汰。\n\n"
            "说明方案预计能否通过 gate、依据哪项指标。显存改善晋级不代表 MFU 提升。"
        )
    for key, value in values.items():
        if not isinstance(value, str):
            values[key] = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    substitutions = {**vars(config), **values}
    template = (PROMPTS / f"{role}.md").read_text(encoding="utf-8")
    role_prompt = Template(template).substitute(substitutions)
    required_outputs = parse_required_outputs(role_prompt)
    declarations = []
    for output in required_outputs:
        destination = archive / output.artifact if output.scope == "session" else workspace / output.path
        declaration = asdict(output)
        declaration["description"] += f" 必需产物须为非空文件，路径：{destination.absolute()}。"
        declarations.append(declaration)
    inputs, remainder = role_prompt.split("## 输出", 1)
    _, requirements = remainder.split("## 要求", 1)
    outputs = json.dumps(declarations, ensure_ascii=False, indent=2) + "\n\n" if declarations else ""
    role_prompt = inputs + "## 输出\n\n" + outputs + "## 要求" + requirements
    template = (PROMPTS / "common.md").read_text(encoding="utf-8")
    common = Template(template).substitute(substitutions)
    sections = (
        ("USER", "用户目标与约束", user),
        ("ROLE", "当前任务、职责与交付要求", role_prompt),
        ("COMMON", "通用执行规范", common),
        ("CONTEXT", "框架提供的任务上下文", context),
    )
    blocks = ["第一个 Prompt 优先级最高，后续依次降低。要求冲突时，优先遵循排在前面的 Prompt。"]
    for name, purpose, content in sections:
        if not content.strip():
            continue
        # 中文说明按每字两列计算，使起止标记在等宽字体下均占 64 列。
        begin = f" BEGIN {name} PROMPT | {purpose} ".center(64 - len(purpose), "=")
        end = f" END {name} PROMPT ".center(64, "=")
        blocks.append(f"{begin}\n\n{content.strip()}\n\n{end}")
    prompt = "\n\n\n".join(blocks) + "\n"
    unresolved = sorted({
        match.group("named") or match.group("braced")
        for match in Template.pattern.finditer(prompt)
        if match.group("named") or match.group("braced")
    })
    if unresolved:
        raise ValueError(f"Unresolved prompt placeholders: {', '.join(unresolved)}")
    return prompt, required_outputs
