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
import re
import time
from dataclasses import asdict
from pathlib import Path

import config

from .checks import RequiredOutput, parse_required_outputs, split_prompt_sections

PROMPTS = Path(__file__).resolve().parent
PLACEHOLDER = re.compile(r"\{\{占位符:([A-Za-z_][A-Za-z0-9_]*)\}\}")


def _render_template(template: str, substitutions: dict, path: Path) -> str:
    """渲染模板占位符并检查残留或缺失字段。"""
    if "{{占位符" in PLACEHOLDER.sub("", template):
        raise ValueError(f"Invalid placeholder format in {path}")
    missing = sorted({match[1] for match in PLACEHOLDER.finditer(template)} - substitutions.keys())
    if missing:
        raise ValueError(f"Missing prompt parameters in {path}: {', '.join(missing)}")
    rendered = PLACEHOLDER.sub(lambda match: str(substitutions[match[1]]), template)
    if "{{占位符" in rendered:
        raise ValueError(f"Unresolved prompt placeholders in {path}")
    return rendered


def _failure_context(archive: Path, values: dict) -> str:
    """注入会话信息及该角色实际已有的失败记录和优化经验。"""
    blocks = [f"当前会话归档目录为 `{archive}`。任务配置与本轮证据见 CONTEXT，"
              "历史会话见实验目录的 `progress.jsonl` 和 `chat/<session_id>/`。"]
    if values["failure"] not in ("无", "[]", ""):
        blocks.append(f"本次角色之前尝试的失败历史：\n\n{values['failure']}")
    if values["experience"] not in ("[]", "", "无"):
        blocks.append(f"优化经验：\n\n{values['experience']}")
    return "\n\n".join(blocks)


def _artifact_checks(outputs: list[RequiredOutput], workspace: Path) -> str:
    """根据当前角色的产物声明生成自检要求。"""
    if not outputs:
        return ""
    instructions = ["按 scope 与实际路径逐项读取必需产物，核对文件非空、字段及 description 要求。"]
    if any(output.checks for output in outputs):
        instructions.append(
            f"按声明的 checks 实际调用 `{PROMPTS / 'checks.py'}` 的 "
            f"`check_output(content, checks=..., workspace=...)`，workspace 使用 `{workspace.absolute()}`。"
            "执行全部声明检查，禁止用其他检查替代。"
        )
    instructions.append("检查失败时修复并复验。自检仅核对当前角色产物，禁止因此新增完整训练或 Profile。")
    return "\n\n".join(instructions)


def _prompt_block(name: str, purpose: str, content: str) -> str:
    """保留内容来源，方便 Agent 识别约束优先级。"""
    if "{{占位符" in content:
        raise ValueError(f"Unresolved prompt placeholders in {name}")
    begin = f" BEGIN {name} PROMPT | {purpose} ".center(64 - len(purpose), "=")
    end = f" END {name} PROMPT | {purpose} ".center(64 - len(purpose), "=")
    return f"{begin}\n\n{content.strip()}\n\n{end}"


def render_prompt(
    *, user: str, role: str, context: str, workspace: Path, archive: Path, variables: dict | None = None,
) -> tuple[str, str, list[RequiredOutput]]:
    """分别渲染角色目标、任务正文和必需产物。"""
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
            f"优化目标：精度通过，{goal}。在剩余预算内，优先验证预计能最大幅度提高完整步 MFU、"
            "缩小目标差距的方向，结合实现成本、精度和容量风险判断预算内能否完成。"
            "Gate 只决定候选是否保留，不作为方案排序依据。"
            "证据不足但潜力较大的方向，可优先安排最小探针；区分待验证假设与已测收益。"
            "选择小收益方案时，说明为何暂缓更高潜力方向，不能仅以成本低或容易过 gate 为由。\n\n"
            f"{budget}\n\n"
            "局部实验以快速验证优化假设为目的，优先使用算子、单层或最小执行路径，"
            "检查正确性、优化是否生效，并估算对完整训练步的收益。"
            "给出有依据的收益区间、假设和不确定性即可，不要求自行测出完整 MFU。"
            "若必须使用完整模型探针，先说明必要性，使用最少步数；"
            "缩短步数的完整训练仍属于完整模型探针。"
            "获得支持或否定假设的证据后及时停止，尽量避免反复运行父版本、候选版本或额外采集完整 Profile。"
            "完整训练的精度、性能、显存、主机内存及 gate 验收以正式 Val 为准，排除 Train 占位值。\n\n"
            "Gate 相对父版本依次比较："
            f"MFU（越高越好，容差 {config.GATE_MFU_TOLERANCE * 100:g}%）、"
            f"显存（越低越好，{config.GATE_DEVICE_MEMORY_TOLERANCE * 100:g}%）、"
            f"主机内存（越低越好，{config.GATE_HOST_MEMORY_TOLERANCE * 100:g}%）。"
            "改善超过容差则晋级，退化超过则淘汰，容差内（含边界）比较下一项；全部在容差内则淘汰。\n\n"
            "工作量和硬件不变时，以父版本正式 Val 步时 T、MFU M 为基准，"
            "预计净省时 ΔT 对应 MFU=M×T/(T−ΔT)，相对提升=ΔT/(T−ΔT)。"
            f"按 MFU 晋级需 ΔT/T > ε/(1+ε)，ε={config.GATE_MFU_TOLERANCE:g}"
            f"（所需省时比例约 {config.GATE_MFU_TOLERANCE / (1 + config.GATE_MFU_TOLERANCE) * 100:.2f}%）。"
            "分别说明能否通过 gate、能否达到目标；显存改善晋级不代表 MFU 提升。"
        )
    for key, value in values.items():
        if callable(value):
            value = value()
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
        values[key] = value
    substitutions = {**vars(config), **values}
    role_path = PROMPTS / f"{role}.md"
    role_prompt = _render_template(role_path.read_text(encoding="utf-8"), substitutions, role_path)
    required_outputs = parse_required_outputs(role_prompt)
    common_path = PROMPTS / "common.md"
    common_values = {
        **substitutions,
        "FAILURE_CONTEXT": _failure_context(archive, values),
        "ARTIFACT_CHECKS": _artifact_checks(required_outputs, workspace),
    }
    common_template = common_path.read_text(encoding="utf-8")
    if parse_required_outputs(common_template):
        raise ValueError("Common prompt must have an empty artifact declaration")
    common_goal_template, common_task_template, _ = split_prompt_sections(common_template)
    common_goal = _render_template(common_goal_template, common_values, common_path)
    common_task = _render_template(common_task_template, common_values, common_path)
    declarations = []
    for output in required_outputs:
        destination = archive / output.artifact if output.scope == "session" else workspace / output.path
        declaration = asdict(output)
        declaration["description"] += f" 实际路径：{destination.absolute()}。"
        declarations.append(declaration)
    role_goal, role_task, _ = split_prompt_sections(role_prompt)
    objective = f"{role_goal}\n\n{common_goal}"
    outputs = json.dumps(declarations, ensure_ascii=False, indent=2)
    sections = (
        ("USER", "用户目标与约束", user),
        ("ROLE", "当前任务与职责", role_task),
        ("COMMON", "通用执行规范", common_task),
        ("CONTEXT", "框架提供的任务上下文", context),
    )
    blocks = ["## 任务\n\n要求冲突时，按 USER、ROLE（含产物声明）、COMMON、CONTEXT 的顺序遵循。"]
    blocks.extend(_prompt_block(name, purpose, content) for name, purpose, content in sections if content.strip())
    blocks.extend(("## 产物", outputs))
    prompt = "\n\n".join(blocks) + "\n"
    return objective, prompt, required_outputs
