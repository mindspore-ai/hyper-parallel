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

"""Helpers shared by the integration's data models and scoring."""

from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parent
PROMPTS = ROOT / "prompts"


def render_prompt(name: str, **values: str | Path) -> str:
    return Template((PROMPTS / name).read_text(encoding="utf-8")).substitute(values)


def require(condition: bool, message: str) -> None:
    """Reject invalid input or evidence."""
    if not condition:
        raise ValueError(message)
