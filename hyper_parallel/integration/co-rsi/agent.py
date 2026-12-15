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

"""调用 Agent 并归档完整提示词、会话事件及必需产物。"""

import os
import subprocess
import sys
import time
from pathlib import Path

from corsi.adapters.workers.agentic import cli as agent_cli
from corsi.substrate.process.command import terminate
from corsi.substrate.storage._archive_storage import checked_path, read_regular

from prompts import render_prompt, render_role_prompt
from prompts.checks import RequiredOutput, experience_history, parse_required_outputs
from util import require


def _run_codex(workspace, archive, prompt, timeout):
    """启动 Codex 并检查事件流，只有正常退出且收到回合完成事件才算成功。"""
    command = [
        "codex", "exec", "--json", "--dangerously-bypass-approvals-and-sandbox",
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
            agent.communicate(prompt.encode("utf-8"), timeout=timeout)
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
    """读取调用前的文件内容，供交付时确认产物确实发生了变化。"""
    checked_path(workspace, name, create_parents=True)
    try:
        return read_regular(workspace, name)
    except FileNotFoundError:
        return None


def _archive_outputs(
    workspace: Path, archive: Path, before: list[tuple[RequiredOutput, bytes | None]], *, archive_outputs: bool = True,
) -> list[str]:
    """校验并归档全部必需产物，汇总各文件的错误以便一次修复。"""
    errors = []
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
            if output.scope == "workspace" and archive_outputs:
                checked_path(archive, output.artifact, create_parents=True).write_bytes(content)
            output.validate(content, workspace)
        except (OSError, SyntaxError, ValueError) as error:
            errors.append(f"{name}: {error}")
    return errors


def run_agent(
    workspace: Path, context_prompt: str, *, archive: Path, role: str,
    user_prompt: str = "", timeout: float | None = None, archive_outputs: bool = True,
) -> int:
    """组装提示词、运行一次会话，并按角色声明校验本轮交付。"""
    started = time.monotonic()
    archive = archive.absolute()
    archive.mkdir(parents=True, mode=0o700, exist_ok=True)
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
    # 所有会话归档均为 <experiment>/chat/<session_id>，程序统一读取经验内容。
    history_file = archive.parent.parent / "experience.json"
    history = []
    if history_file.exists():
        history = experience_history(read_regular(history_file.parent, history_file.name), history_file.parent)
    prompt = render_prompt(
        user=user_prompt, role=role_prompt, context=context_prompt, archive=archive, experience=history,
    )
    (archive / "prompt.md").write_text(prompt, encoding="utf-8")
    if timeout is not None:
        timeout = max(0, timeout - (time.monotonic() - started))
    exit_code = _run_codex(workspace, archive, prompt, timeout)
    errors = _archive_outputs(workspace, archive, before, archive_outputs=archive_outputs)
    if errors:
        with (archive / "stderr.log").open("a", encoding="utf-8") as log:
            log.write("\n".join(errors) + "\n")
    return exit_code or int(bool(errors))


def main() -> int:
    """读取 Co-RSI 传入的任务文件，在候选工作区执行优化。"""
    archive, role, prompt_file, user_prompt = sys.argv[1:]
    print(f"Agent archive: {archive}", flush=True)
    context_prompt = Path(prompt_file).read_text(encoding="utf-8")
    return run_agent(Path.cwd(), context_prompt, archive=Path(archive), role=role, user_prompt=user_prompt)


if __name__ == "__main__":
    raise SystemExit(main())
