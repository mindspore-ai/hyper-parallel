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

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from string import Template

from corsi.adapters.workers.agentic import cli as agent_cli
from corsi.substrate.json_io import write_json_atomic
from corsi.substrate.process.command import terminate
from corsi.substrate.storage._archive_storage import checked_path, read_regular

from prompts import PROMPTS, render_role_prompt
from prompts.checks import RequiredOutput, parse_required_outputs
from util import require


def _run_codex(workspace, archive, system_prompt, combined_prompt, timeout):
    command = [
        "codex", "exec", "--json", "--dangerously-bypass-approvals-and-sandbox",
        "--config", "developer_instructions=" + json.dumps(system_prompt, ensure_ascii=False),
        "--skip-git-repo-check", "--output-last-message", str(archive / "last-message.txt"), "-",
    ]
    chat_path = archive / "chat.jsonl"
    with (
        chat_path.open("wb") as chat,
        (archive / "stderr.log").open("wb") as errors,
        subprocess.Popen(
            command, cwd=workspace, stdin=subprocess.PIPE, stdout=chat, stderr=errors,
            # 候选目录的全部变更都会被检查，避免本地探针导入源码时写入字节码。
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
            start_new_session=timeout is not None,
        ) as agent,
    ):
        try:
            # CLI 的末尾参数为 -，标准输入承载完整 user prompt。
            agent.communicate(combined_prompt.encode("utf-8"), timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            if timeout is not None:
                terminate(agent)
                agent.wait()
            raise
    if agent.returncode:
        return agent.returncode
    completed = False
    with chat_path.open(encoding="utf-8") as chat:
        for event in agent_cli.json_events(chat):
            kind = event.get("type")
            if kind == "error" and str(event.get("message", "")).startswith("Reconnecting... "):
                continue
            if kind in ("turn.failed", "error"):
                return 1
            completed = completed or kind == "turn.completed"
    return int(not completed)


def _existing_output(workspace: Path, name: str) -> bytes | None:
    # 必需产物可能位于尚未生成的目录。Co-RSI 同时校验相对路径和符号链接。
    checked_path(workspace, name, create_parents=True)
    try:
        return read_regular(workspace, name)
    except FileNotFoundError:
        return None


def _archive_outputs(
    workspace: Path, archive: Path, before: list[tuple[RequiredOutput, bytes | None]],
) -> tuple[list, list]:
    """Archive all declared outputs and collect delivery errors."""
    files, errors = [], []
    for output, previous in before:
        name = output.path
        root, relative = (archive, output.artifact) if output.scope == "session" else (workspace, name)
        try:
            content = read_regular(root, relative)
            require(content != previous, "not created or modified by this call")
        except (OSError, ValueError) as error:
            errors.append(f"{name}: {error}")
            continue
        try:
            if output.scope == "workspace":
                checked_path(archive, output.artifact, create_parents=True).write_bytes(content)
            operation = "add" if previous is None else "modify"
            files.append(dict(path=name, operation=operation, artifact=output.artifact))
            output.validate(content, workspace)
        except (OSError, SyntaxError, ValueError) as error:
            errors.append(f"{name}: {error}")
    return files, errors


def run_agent(
    workspace: Path, context_prompt: str, *, archive: Path, role: str,
    user_prompt: str = "", timeout: float | None = None,
) -> int:
    """Run Codex and archive one preparation or search session."""
    started = time.monotonic()
    archive = archive.absolute()
    archive.mkdir(parents=True, mode=0o700, exist_ok=True)
    system_prompt = Template((PROMPTS / "system.md").read_text(encoding="utf-8")).substitute(archive=archive)
    role_prompt = render_role_prompt(role, workspace, archive)
    outputs = parse_required_outputs(role_prompt)
    before = []
    for output in outputs:
        if output.scope == "session":
            # 会话文件直接写入快照外的归档，避免被计入候选源码改动。
            previous = _existing_output(archive, output.artifact)
        else:
            previous = _existing_output(workspace, output.path)
        before.append((output, previous))
    # 模板已完成渲染，这里只拼接用户约束、本轮上下文和角色任务。
    combined_prompt = "\n\n".join((user_prompt, context_prompt, role_prompt))
    (archive / "prompt.md").write_text(system_prompt + "\n\n" + combined_prompt, encoding="utf-8")
    if timeout is not None:
        timeout = max(0, timeout - (time.monotonic() - started))
    exit_code = _run_codex(workspace, archive, system_prompt, combined_prompt, timeout)
    files, errors = _archive_outputs(workspace, archive, before)
    delivery = dict(session_id=archive.name, role=role, files=files,
                    required_outputs=[output.path for output in outputs], validation_errors=errors)
    delivery["exit_code"] = exit_code or int(bool(errors))
    write_json_atomic(archive / "delivery.json", delivery)
    return delivery["exit_code"]


def main() -> int:
    """Run the command declared by the performance recipe."""
    archive, role, prompt_file, user_prompt = sys.argv[1:]
    print(f"Agent archive: {archive}", flush=True)
    context_prompt = Path(prompt_file).read_text(encoding="utf-8")
    return run_agent(Path.cwd(), context_prompt, archive=Path(archive), role=role, user_prompt=user_prompt)


if __name__ == "__main__":
    raise SystemExit(main())
