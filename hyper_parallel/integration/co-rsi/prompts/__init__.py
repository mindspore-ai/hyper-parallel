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

"""Render stage prompts with required artifact descriptions and destinations."""

import json
from dataclasses import asdict
from pathlib import Path
from string import Template

import config

from .checks import parse_required_outputs

PROMPTS = Path(__file__).resolve().parent


def render_role_prompt(role: str, workspace: Path, archive: Path) -> str:
    """Keep artifact requirements and absolute destinations in the output section."""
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
