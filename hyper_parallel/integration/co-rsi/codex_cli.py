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

"""Keep Codex reconnect notices distinct from failed delivery events."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _files(root: Path) -> dict:
    files = {}
    for directory, dirs, names in os.walk(root):
        dirs[:] = [name for name in dirs if name not in {".git", "__pycache__"}]
        for name in names + [name for name in dirs if (Path(directory) / name).is_symlink()]:
            path = Path(directory) / name
            if name.endswith(".pyc"):
                continue
            if path.is_symlink():
                value = ("link", os.readlink(path))
            elif path.is_file():
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                value = ("file", digest.hexdigest(), path.stat().st_mode & 0o777)
            else:
                value = ("special",)
            files[path.relative_to(root).as_posix()] = value
    return files


def main() -> int:
    """Archive the exact Codex input before starting the session."""
    prompt_root, session_id, role, *args = sys.argv[1:]
    directory = Path(prompt_root) / session_id
    directory.mkdir(parents=True, mode=0o700)
    prompt = directory / "prompt.md"
    prompt.write_bytes(sys.stdin.buffer.read())

    workspace = Path.cwd()
    before = _files(workspace)
    with prompt.open("rb") as stdin, (directory / "chat.jsonl").open("w", encoding="utf-8") as chat, subprocess.Popen(
        ["codex", *args], stdin=stdin, stdout=subprocess.PIPE, text=True
    ) as agent:
        for line in agent.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                event = {}
            if (isinstance(event, dict) and event.get("type") == "error"
                    and str(event.get("message", "")).startswith("Reconnecting... ")):
                event["type"] = "transport.retry"
                line = json.dumps(event) + "\n"
            print(line, end="", flush=True)
            chat.write(line)
            chat.flush()
        code = agent.wait()

    after = _files(workspace)
    changes = []
    for path in sorted(before.keys() | after.keys()):
        if before.get(path) == after.get(path):
            continue
        operation = "add" if path not in before else "delete" if path not in after else "modify"
        change = dict(path=path, operation=operation)
        if path in after and after[path][0] == "file":
            original = workspace / path
            artifact = directory / "outputs" / path
            artifact.parent.mkdir(parents=True, exist_ok=True)
            if role == "prepare":
                # 精度工作区会保留，使用相对链接避免复制大型证据。
                artifact.symlink_to(os.path.relpath(original, artifact.parent))
            else:
                shutil.copyfile(original, artifact)
            change["artifact"] = artifact.relative_to(directory).as_posix()
        changes.append(change)
    if code == 0 and role == "diagnose" and not (workspace / ".diagnosis/REPORT.md").is_file():
        code = 1
    (directory / "delivery.json").write_text(
        json.dumps(dict(role=role, exit_code=code, files=changes), indent=2) + "\n", encoding="utf-8"
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
