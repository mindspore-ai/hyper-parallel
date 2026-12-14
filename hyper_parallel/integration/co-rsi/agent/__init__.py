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

"""Run agents and archive their prompts, events and deliveries."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Literal
from uuid import uuid4

from corsi.adapters.workers.agentic import cli as agent_cli
from corsi.contracts.models import validate_relative_path
from corsi.substrate.json_io import load_json_strict
from corsi.substrate.process.command import terminate
from corsi.substrate.storage._archive_storage import open_regular

from .delivery import OPTIMIZATION_REPORT, AgentDelivery, AgentFileChange, OptimizationReport


FileState = tuple[Literal["file"], str, int] | tuple[Literal["link"], str] | tuple[Literal["special"]]


def run_agent(workspace: Path, prompt: str, *, chat_root: Path, role: str, timeout: float | None,
              session_id: str | None = None) -> None:
    """Archive an agent call. With no local timeout, Co-RSI owns its process group."""
    session_id = session_id or str(uuid4())
    archive = chat_root / session_id
    archive.mkdir(parents=True, mode=0o700, exist_ok=True)
    command = [sys.executable, "-m", "agent", str(archive.parent), session_id, role, "-"]
    chat_path = archive / "chat.jsonl"
    error_path = archive / "stderr.log"
    with (
        error_path.open("wb") as errors,
        subprocess.Popen(command, cwd=workspace, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
                         start_new_session=timeout is not None) as agent,
    ):
        try:
            agent.communicate(prompt.encode("utf-8"), timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            if timeout is not None:
                terminate(agent)
                agent.wait()
            raise
    if agent.returncode != 0:
        raise ValueError(f"Agent {role} failed: {chat_path}")


def _snapshot(workspace: Path, excluded: set[str]) -> dict[str, FileState]:
    files = {}
    for directory, subdirs, filenames in os.walk(workspace):
        folder = Path(directory)
        subdirs[:] = [name for name in subdirs if name not in {".git", "__pycache__"}]
        if folder == workspace:
            subdirs[:] = [name for name in subdirs if name not in excluded]
        linked_dirs = [name for name in subdirs if (folder / name).is_symlink()]
        for name in filenames + linked_dirs:
            if folder == workspace and excluded and name == "progress.jsonl":
                continue
            if not name.endswith(".pyc"):
                path = folder / name
                files[path.relative_to(workspace).as_posix()] = _file_state(path)
    return files


def _file_state(path: Path) -> FileState:
    if path.is_symlink():
        return "link", os.readlink(path)
    if path.is_file():
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return "file", digest, path.stat().st_mode & 0o777
    return ("special",)


def _run_and_log(workspace: Path, archive: Path, prompt: Path) -> int:
    command = [
        "codex", "exec", "--json", "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check", "--output-last-message", str(archive / "last-message.txt"), "-",
    ]
    chat_path = archive / "chat.jsonl"
    # Agent 终态从实时事件取得，会话日志只用于事后回看。
    completed = failed = False
    with (
        prompt.open("rb") as stdin,
        chat_path.open("w", encoding="utf-8") as chat,
        (archive / "stderr.log").open("ab") as errors,
        subprocess.Popen(command, cwd=workspace, stdin=stdin, stdout=subprocess.PIPE,
                         stderr=errors, text=True) as agent,
    ):
        for line in agent.stdout:
            event = next(agent_cli.json_events(line), {})
            if event.get("type") == "error" and str(event.get("message", "")).startswith("Reconnecting... "):
                event["type"] = "transport.retry"
                line = json.dumps(event) + "\n"
            kind = event.get("type")
            completed |= kind == "turn.completed"
            failed |= kind in ("turn.failed", "error")
            print(line, end="", flush=True)
            chat.write(line)
            chat.flush()
        exit_code = agent.wait()
    return 0 if exit_code == 0 and completed and not failed else (exit_code or 1)


def _archive_changes(workspace: Path, archive: Path, before: dict[str, FileState],
                     after: dict[str, FileState]) -> list[AgentFileChange]:
    changes: list[AgentFileChange] = []
    for name in sorted(before.keys() | after.keys()):
        old, new = before.get(name), after.get(name)
        if old == new:
            continue
        if old is None:
            operation = "add"
        elif new is None:
            operation = "delete"
        else:
            operation = "modify"
        change = AgentFileChange(path=name, operation=operation)
        if new is not None and new[0] == "file":
            original = workspace / name
            artifact = archive / "outputs" / name
            artifact.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, artifact)
            change["artifact"] = artifact.relative_to(archive).as_posix()
        changes.append(change)
    return changes


def _required_outputs(prompt: str) -> list[str]:
    sections = re.split(r"^## 必需产物[ \t]*\r?$", prompt, flags=re.MULTILINE)
    if len(sections) != 2:
        raise ValueError("Prompt must contain exactly one '## 必需产物' section")
    block = re.match(r"\s*```json[ \t]*\r?\n(.*?)\r?\n```[ \t]*(?:\r?\n|$)", sections[1], re.DOTALL)
    if block is None:
        raise ValueError("Required outputs must be declared in a fenced JSON block")
    paths = json.loads(block[1])
    if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
        raise ValueError("Required outputs must be a JSON array of relative file paths")
    for path in paths:
        validate_relative_path(path)
    return paths


def _validate_outputs(
    workspace: Path, required_outputs: list[str], before: dict[str, FileState], after: dict[str, FileState],
) -> list[str]:
    errors = []
    for name in required_outputs:
        try:
            with open_regular(workspace, name) as output:
                if not output.read(1):
                    errors.append(f"{name}: empty file")
                elif name not in after or after[name] == before.get(name):
                    errors.append(f"{name}: not created or modified by this call")
        except FileNotFoundError:
            errors.append(f"{name}: missing file")
        except (OSError, ValueError) as error:
            errors.append(f"{name}: {error}")
    return errors


def _read_optimization_report(archive: Path) -> OptimizationReport:
    with open_regular(archive, f"outputs/{OPTIMIZATION_REPORT}") as output:
        raw = output.read(8193)
    if len(raw) > 8192:
        raise ValueError("optimization report exceeds 8 KiB")
    report = load_json_strict(raw)
    if not isinstance(report, dict) or report.keys() != {"change", "mechanism"}:
        raise ValueError("expected exactly the change and mechanism fields")
    for name, value in report.items():
        if not isinstance(value, str) or not value.strip() or len(value) > 300:
            raise ValueError(f"{name} must be nonempty text of at most 300 characters")
    return OptimizationReport(change=report["change"].strip(), mechanism=report["mechanism"].strip())


def main(argv: list[str] | None = None) -> int:
    """Run one session and save its delivery record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat_root", type=Path)
    parser.add_argument("session_id")
    parser.add_argument("role")
    parser.add_argument("prompt_source")
    args = parser.parse_args(argv)
    content = sys.stdin.buffer.read() if args.prompt_source == "-" else Path(args.prompt_source).read_bytes()
    required_outputs = _required_outputs(content.decode("utf-8"))
    workspace = Path.cwd()
    for name in required_outputs:
        path = workspace / name
        if path.resolve() != path:
            parser.error(f"Required output must not traverse a symbolic link: {name}")
    report_required = OPTIMIZATION_REPORT in required_outputs
    if report_required and (workspace / OPTIMIZATION_REPORT).exists():
        parser.error(f"Reserved optimization report already exists: {OPTIMIZATION_REPORT}")

    archive = args.chat_root / args.session_id
    archive.mkdir(parents=True, mode=0o700, exist_ok=True)
    prompt = archive / "prompt.md"
    prompt.write_bytes(content)

    excluded = {"chat", "run", "benchmark"} if workspace == args.chat_root.parent.resolve() else set()
    before = _snapshot(workspace, excluded)
    exit_code = _run_and_log(workspace, archive, prompt)
    after = _snapshot(workspace, excluded)
    changes = _archive_changes(workspace, archive, before, after)
    errors = _validate_outputs(workspace, required_outputs, before, after)
    optimization = None
    if report_required and not errors and exit_code == 0:
        try:
            optimization = _read_optimization_report(archive)
            (workspace / OPTIMIZATION_REPORT).unlink()
        except (OSError, ValueError) as error:
            errors.append(f"{OPTIMIZATION_REPORT}: {error}")
    if errors and exit_code == 0:
        exit_code = 1
    delivery = AgentDelivery(
        session_id=args.session_id, role=args.role, exit_code=exit_code, files=changes,
        required_outputs=required_outputs, validation_errors=errors,
    )
    if optimization is not None:
        delivery["optimization"] = optimization
    (archive / "delivery.json").write_text(json.dumps(delivery, indent=2) + "\n", encoding="utf-8")
    return exit_code
