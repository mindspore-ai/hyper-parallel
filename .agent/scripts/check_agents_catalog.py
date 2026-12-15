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
"""Check the skill, command, agent and rule tables in .agent/AGENTS.md.

Exit 0 if catalogs match; non-zero with a short report otherwise.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def _check_table(section: str, body: str, expected: dict[str, str]) -> list[str]:
    """Check the entry names and relative links, preserving duplicates for diagnostics."""
    errors = []
    seen = set()
    rows = [line.strip() for line in body.splitlines() if line.lstrip().startswith("|")]
    if len(rows) < 2 or not re.fullmatch(r"\|(?:\s*:?-+:?\s*\|){2}", rows[1]):
        return [f"{section}: expected a two-column catalog table"]
    for row in rows[2:]:
        match = re.fullmatch(r"\|\s*\*\*([\w-]+)\*\*\s*\|\s*\[[^\]]+\]\(([^)]+)\)\s*\|", row)
        if not match:
            errors.append(f"{section}: malformed row {row}")
            continue
        name, target = match.groups()
        if name in seen:
            errors.append(f"{section}: duplicate entry {name}")
        seen.add(name)
        if name not in expected:
            errors.append(f"{section}: no entry point for {name}")
        elif target != expected[name]:
            errors.append(f"{section}: {name} links to {target}, expected {expected[name]}")
    for name in sorted(expected.keys() - seen):
        errors.append(f"{section}: missing entry for {expected[name]}")
    return errors


def _has_skill_metadata(path: Path) -> bool:
    """Check the plain name and inline or indented description used by repository skills."""
    parts = re.split(r"^---[ \t]*$", path.read_text(encoding="utf-8"), maxsplit=2, flags=re.MULTILINE)
    if len(parts) != 3 or parts[0].strip():
        return False
    names = re.findall(r"^name:[ \t]*(.+?)[ \t]*$", parts[1], re.MULTILINE)
    descriptions = re.findall(r"^description:([^\n]*(?:\n[ \t]+[^\n]*)*)", parts[1], re.MULTILINE)
    if names != [path.parent.name] or len(descriptions) != 1:
        return False
    return bool(descriptions[0].strip(" \t\n>|+-'\""))


def main() -> int:
    """Compare the workflow catalog to its entry points."""
    root = Path(__file__).resolve().parents[1]
    catalog = root / "AGENTS.md"
    if not catalog.is_file():
        print(f"Missing catalog: {catalog}")
        return 1

    skills = sorted((root / "skills").glob("*/SKILL.md"))
    entries = {"Skills": {p.parent.name: p.relative_to(root).as_posix() for p in skills}}
    for section in ("Commands", "Agents", "Rules"):
        entries[section] = {
            p.stem: p.relative_to(root).as_posix() for p in (root / section.lower()).glob("*.md")
            if section != "Agents" or not p.stem.endswith("-guide")
        }

    errors = []
    for path in skills:
        if not _has_skill_metadata(path):
            errors.append(f"{path.relative_to(root)}: expected name '{path.parent.name}' and a nonempty description")

    parts = re.split(r"^(#{1,3} .+?)[ \t]*$", catalog.read_text(encoding="utf-8"), flags=re.MULTILINE)
    headings = parts[1::2]
    tables = dict(zip(headings, parts[2::2]))
    for section, expected in entries.items():
        heading = f"### {section}"
        if headings.count(heading) != 1:
            errors.append(f"Expected one '{heading}' heading, found {headings.count(heading)}")
            continue
        errors.extend(_check_table(section, tables[heading], expected))

    if errors:
        print("AGENTS catalog check FAILED:")
        for line in errors:
            print(" ", line)
        return 1
    counts = ", ".join(f"{len(paths)} {name.lower()}" for name, paths in entries.items())
    print(f"AGENTS catalog OK ({counts})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
