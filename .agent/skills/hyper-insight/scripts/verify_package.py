#!/usr/bin/env python3
# Copyright 2026 HyperInsight contributors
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
"""Check the skill's bundled runtime files without reading any profiling data."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def verify(check_hashes=False, full_skill=False):
    """Check input artifacts against the expected report invariants."""
    manifest = json.loads((ROOT / "references/source_manifest.json").read_text(encoding="utf-8"))
    errors = []
    rows = list(manifest["files"])
    if full_skill:
        extra = manifest.get("skill_files", [])
        required = {
            "SKILL.md",
            "README.md",
            "references/assistant.md",
            "references/commands.md",
            "scripts/requirements-web.txt",
            "scripts/check_agent.py",
            "scripts/check_topology.py",
            "scripts/features/parallel/script/check_rules.cjs",
            "scripts/check_offline.py",
            "scripts/features/parallel/script/check_rank_groups.cjs",
            "scripts/features/parallel/script/check_cases.cjs",
        }
        for missing in sorted(required.difference(row["packaged"] for row in extra)):
            errors.append("完整 Skill 清单缺项：" + missing)
        rows.extend(extra)
    required_runtime = {
        "scripts/features/parallel/script/case_study.html",
        "scripts/features/parallel/script/case_windows.json",
        "scripts/features/parallel/script/case_diagrams.js",
        "scripts/features/parallel/script/case_search.js",
        "scripts/offline_checks.py",
        "scripts/agent_setup.py",
        "scripts/analysis_evidence.py",
        "scripts/serve_analysis.py",
        "scripts/analysis_cli.py",
        "scripts/local_agents.py",
        "scripts/features/parallel/script/balance_rules.js",
    }
    for missing in sorted(required_runtime.difference(row["packaged"] for row in manifest["files"])):
        errors.append("运行清单缺项：" + missing)
    for row in rows:
        path = ROOT / row["packaged"]
        if not path.is_file():
            errors.append("缺少文件：" + row["packaged"])
        elif check_hashes:
            content = path.read_bytes()
            matches = hashlib.sha256(content).hexdigest() == row["sha256"]
            if not matches and path.suffix in {
                ".py",
                ".js",
                ".html",
                ".txt",
                ".sh",
                ".md",
                ".yaml",
                ".json",
                ".cjs",
            }:
                # Git may check out the canonical LF files as CRLF on Windows.
                matches = hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest() == row["sha256"]
            if not matches:
                errors.append("内容与发布清单不同：" + row["packaged"])
    if sys.version_info < (3, 10):
        errors.append("需要Python 3.10或以上")
    if importlib.util.find_spec("ijson") is None:
        errors.append(
            "缺少ijson；执行 python3 -m pip install -r "
            + str(Path(__file__).resolve().parent / "requirements.txt")
        )
    return {
        "passed": not errors,
        "files_checked": len(rows),
        "hashes_checked": check_hashes,
        "errors": errors,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-hashes", action="store_true")
    p.add_argument(
        "--full-skill", action="store_true", help="同时核对完整 Skill 入口、文档、资源与维护脚本"
    )
    args = p.parse_args()
    result = verify(args.check_hashes, args.full_skill)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
