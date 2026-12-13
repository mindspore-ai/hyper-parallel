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

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Literal
from uuid import uuid4

from corsi.adapters.workers.agentic import cli as agent_cli
from corsi.substrate.process.command import terminate

from data.delivery import AgentCommand, AgentDelivery, AgentFileChange


RUNNER = Path(__file__).resolve()
FileState = tuple[Literal["file"], str, int] | tuple[Literal["link"], str] | tuple[Literal["special"]]


def run_agent(backend: str, workspace: Path, prompt: str, *, chat_root: Path, role: str, timeout: float) -> None:
    """Run a standalone agent with the same archive as managed workers."""
    session_id = str(uuid4())
    archive = chat_root / session_id
    archive.mkdir(parents=True, mode=0o700)
    command = [sys.executable, str(RUNNER), str(archive.parent), session_id, role, backend, "-"]
    chat_path = archive / "chat.jsonl"
    error_path = archive / "stderr.log"
    with (
        error_path.open("wb") as errors,
        subprocess.Popen(command, cwd=workspace, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
                         start_new_session=True) as agent,
    ):
        try:
            agent.communicate(prompt.encode("utf-8"), timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            terminate(agent)
            agent.wait()
            raise
    with chat_path.open(encoding="utf-8", errors="replace") as log:
        if not agent_cli.completion(backend, agent.returncode, log):
            raise ValueError(f"Agent {role} failed: {chat_path}")


def _snapshot(workspace: Path) -> dict[str, FileState]:
    files = {}
    for directory, subdirs, filenames in os.walk(workspace):
        folder = Path(directory)
        subdirs[:] = [name for name in subdirs if name not in {".git", "__pycache__"}]
        linked_dirs = [name for name in subdirs if (folder / name).is_symlink()]
        for name in filenames + linked_dirs:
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


def _agent_command(backend: str, args: list[str], workspace: Path, archive: Path,
                   prompt: Path) -> AgentCommand:
    if args:
        # Co-RSI has already expanded the backend arguments for a managed call.
        return AgentCommand([agent_cli.COMMANDS[backend], *args], workspace, backend == "codex")
    agent = agent_cli.normalize_agent({"backend": backend})
    launch = agent_cli.launch(agent, workspace, archive, prompt, archive.name)
    return AgentCommand(launch["argv"], launch["cwd"], launch["stdin"] is not None)


def _run_and_log(backend: str, args: list[str], workspace: Path, archive: Path, prompt: Path) -> int:
    command = _agent_command(backend, args, workspace, archive, prompt)
    with (
        prompt.open("rb") as stdin,
        (archive / "chat.jsonl").open("w", encoding="utf-8") as chat,
        (archive / "stderr.log").open("ab") as errors,
        subprocess.Popen(command.argv, cwd=command.cwd, stdin=stdin if command.use_stdin else subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=errors, text=True) as agent,
    ):
        for line in agent.stdout:
            if backend == "codex":
                event = next(agent_cli.json_events(line), {})
                if event.get("type") == "error" and str(event.get("message", "")).startswith("Reconnecting... "):
                    event["type"] = "transport.retry"
                    line = json.dumps(event) + "\n"
            print(line, end="", flush=True)
            chat.write(line)
            chat.flush()
        return agent.wait()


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


def main(argv: list[str] | None = None) -> int:
    """Run one session and save its delivery record."""
    chat_root, session_id, role, backend, prompt_source, *args = sys.argv[1:] if argv is None else argv
    archive = Path(chat_root) / session_id
    archive.mkdir(parents=True, mode=0o700, exist_ok=True)
    prompt = archive / "prompt.md"
    stdin_prompt = sys.stdin.buffer.read()
    prompt.write_bytes(stdin_prompt if prompt_source == "-" else Path(prompt_source).read_bytes())

    workspace = Path.cwd()
    before = _snapshot(workspace)
    exit_code = _run_and_log(backend, args, workspace, archive, prompt)
    after = _snapshot(workspace)
    changes = _archive_changes(workspace, archive, before, after)
    if exit_code == 0 and role == "diagnose" and not (workspace / ".diagnosis/REPORT.md").is_file():
        exit_code = 1
    delivery = AgentDelivery(session_id=session_id, role=role, exit_code=exit_code, files=changes)
    (archive / "delivery.json").write_text(json.dumps(delivery, indent=2) + "\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
