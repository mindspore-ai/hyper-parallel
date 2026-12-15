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

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from corsi.adapters.workers.agentic import cli as agent_cli
from corsi.substrate.process.command import terminate
from corsi.substrate.storage._archive_storage import checked_path, read_regular

from config import AGENT_MAX_ATTEMPTS
from prompts import render_prompt
from prompts.checks import RequiredOutput, load_experience
from util import write_readable_json


def _run_codex(workspace, archive, prompt, timeout):
    """启动 Codex 并检查事件流，只有正常退出且收到回合完成事件才算成功。"""
    command = [
        "codex", "exec", "--json", "--dangerously-bypass-approvals-and-sandbox",
        "--model", "gpt-6.1-sol", "--config", 'model_reasoning_effort="low"',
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


def _archive_outputs(
    workspace: Path, archive: Path, outputs: list[RequiredOutput], *, archive_outputs: bool = True,
) -> list[str]:
    """仅校验和归档声明的必需产物，允许额外文件及已满足要求的产物。"""
    errors = []
    for output in outputs:
        name = output.path
        root, relative = (archive, output.artifact) if output.scope == "session" else (workspace, name)
        try:
            content = read_regular(root, relative)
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


def _archive_failed_attempt(archive: Path, attempt: int, outputs: list[RequiredOutput]) -> Path:
    """保留失败会话的日志与声明产物，根目录留给下一次尝试。"""
    destination = archive / "attempts" / f"attempt-{attempt}"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("prompt.md", "chat.jsonl", "stderr.log", "last-message.txt"):
        path = archive / name
        if path.exists():
            path.replace(destination / name)
    # 声明产物仍留在原路径供下一次修复，额外文件不参与失败快照。
    for output in outputs:
        try:
            content = read_regular(archive, output.artifact)
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as error:
            with (destination / "stderr.log").open("a", encoding="utf-8") as log:
                log.write(f"Cannot archive {output.artifact}: {error}\n")
            continue
        checked_path(destination, output.artifact, create_parents=True).write_bytes(content)
    return destination


def run_agent(
    workspace: Path, context_prompt: str, *, archive: Path, role: str,
    user_prompt: str = "", timeout: float | None = None, archive_outputs: bool = True,
    variables: dict | None = None,
) -> tuple[int, str]:
    """默认重试失败调用和产物验收，共用时间预算并注入本次调用的全部失败记录。"""
    started = time.monotonic()
    archive = archive.absolute()
    archive.mkdir(parents=True, mode=0o700, exist_ok=True)
    failures = []
    exit_code = 1
    for attempt in range(1, AGENT_MAX_ATTEMPTS + 1):
        remaining = None if timeout is None else max(0, timeout - (time.monotonic() - started))
        if remaining == 0:
            break
        prompt_variables = dict(variables or {}, failure=failures or "无")
        prompt, outputs = render_prompt(
            user=user_prompt, role=role, context=context_prompt, workspace=workspace,
            archive=archive, variables=prompt_variables,
        )
        (archive / "prompt.md").write_text(prompt, encoding="utf-8")
        errors = []
        try:
            remaining = None if timeout is None else max(0, timeout - (time.monotonic() - started))
            if remaining == 0:
                break
            exit_code = _run_codex(workspace, archive, prompt, remaining)
            errors = _archive_outputs(workspace, archive, outputs, archive_outputs=archive_outputs)
            if exit_code:
                errors.insert(0, f"Agent 执行失败，退出码 {exit_code}")
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            exit_code = 1
            errors.append(str(error))
        if not errors:
            return 0, ""
        with (archive / "stderr.log").open("a", encoding="utf-8") as log:
            log.write("\n".join(errors) + "\n")
        try:
            message = read_regular(archive, "last-message.txt").decode("utf-8", errors="replace").strip()
        except (OSError, ValueError):
            message = ""
        retry = attempt < AGENT_MAX_ATTEMPTS and (timeout is None or time.monotonic() - started < timeout)
        failure_archive = _archive_failed_attempt(archive, attempt, outputs) if retry else archive
        failures.append(dict(stage=role, attempt=attempt, archive=str(failure_archive),
                             errors=errors, last_message=message))
        write_readable_json(archive / "failures.json", failures)
        if not retry:
            break
    reason = json.dumps(failures, ensure_ascii=False, indent=2) if failures else "Agent 时间预算已耗尽"
    return exit_code or 1, reason


def main() -> int:
    """读取 Co-RSI 传入的任务文件，在候选工作区执行优化。"""
    archive, role, prompt_file, user_prompt, objective = sys.argv[1:]
    print(f"Agent archive: {archive}", flush=True)
    context_prompt = Path(prompt_file).read_text(encoding="utf-8")
    archive = Path(archive)
    exit_code, _ = run_agent(
        Path.cwd(), context_prompt, archive=archive, role=role, user_prompt=user_prompt,
        variables={"experience": load_experience(archive.parent.parent), "optimization": json.loads(objective)},
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
