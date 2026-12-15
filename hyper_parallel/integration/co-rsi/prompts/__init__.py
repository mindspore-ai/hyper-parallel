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
from dataclasses import asdict
from pathlib import Path
from string import Template

import config

from .checks import parse_required_outputs

PROMPTS = Path(__file__).resolve().parent


def render_role_prompt(role: str, workspace: Path, archive: Path) -> str:
    """渲染角色模板，在每项交付说明中标明目标文件的绝对路径。"""
    template = (PROMPTS / f"{role}.md").read_text(encoding="utf-8")
    prompt = Template(template).substitute(vars(config))
    declarations = []
    for output in parse_required_outputs(prompt):
        destination = archive / output.artifact if output.scope == "session" else workspace / output.path
        declaration = asdict(output)
        declaration["description"] += f" 本轮须创建或修改非空文件，写入：{destination.absolute()}。"
        declarations.append(declaration)
    inputs, remainder = prompt.split("## 输出", 1)
    _, requirements = remainder.split("## 要求", 1)
    outputs = json.dumps(declarations, ensure_ascii=False, indent=2) + "\n\n" if declarations else ""
    return inputs + "## 输出\n\n" + outputs + "## 要求" + requirements


def render_prompt(
    *, user: str, role: str, context: str, archive: Path, experience: list[dict] | None = None,
) -> str:
    """按优先顺序拼接四类提示词，保留各来源内部的格式。"""
    template = (PROMPTS / "common.md").read_text(encoding="utf-8")
    history = json.dumps(experience if experience is not None else [], ensure_ascii=False, indent=2, allow_nan=False)
    common = Template(template).substitute(archive=archive, experience=history)
    sections = (
        ("USER", "用户目标与约束", user),
        ("ROLE", "当前任务、职责与交付要求", role),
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
    return "\n\n\n".join(blocks) + "\n"
