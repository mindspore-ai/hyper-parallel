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
import re
import selectors
import subprocess
import sys
import time
from pathlib import Path
from typing import TextIO

from corsi.substrate.process.command import terminate
from corsi.substrate.storage._archive_storage import checked_path, read_regular

from config import AGENT_MAX_ATTEMPTS
from prompts import render_prompt
from prompts.checks import RequiredOutput, load_experience
from util import json_object, write_readable_json


class CodexSession:
    """管理单个角色的 JSON-RPC 请求、Goal 状态及实时日志。"""

    def __init__(
        self, process: subprocess.Popen, archive: Path, timeout: float | None,
        raw_log: TextIO, chat_log: TextIO, selector: selectors.BaseSelector,
    ) -> None:
        self.process = process
        self.archive = archive
        self.timeout = timeout
        self.deadline = None if timeout is None else time.monotonic() + timeout
        self.raw_log = raw_log
        self.chat_log = chat_log
        self.selector = selector
        self.buffer = bytearray()
        self.request_id = 0
        self.thread_id = None
        self.goal = None
        self.active_turns = set()
        self.completed_turns = set()
        self.failed_turn = None

    @staticmethod
    def _log(stream: TextIO, value: dict) -> None:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()

    def _send(self, message: dict) -> None:
        self._log(self.raw_log, dict(direction="request", message=message))
        self.process.stdin.write((json.dumps(message, ensure_ascii=False) + "\n").encode())
        self.process.stdin.flush()

    def _receive(self) -> dict:
        while True:
            remaining = None if self.deadline is None else max(0, self.deadline - time.monotonic())
            if remaining == 0:
                raise subprocess.TimeoutExpired("codex app-server", self.timeout)
            if b"\n" in self.buffer:
                break
            if not self.selector.select(remaining):
                raise subprocess.TimeoutExpired("codex app-server", self.timeout)
            data = os.read(self.process.stdout.fileno(), 65536)
            if not data:
                raise ValueError("Codex App Server exited before the goal finished")
            self.buffer.extend(data)
        index = self.buffer.index(b"\n")
        line = bytes(self.buffer[:index])
        del self.buffer[:index + 1]
        message = json_object(line, "Codex App Server response")
        self._log(self.raw_log, dict(direction="response", message=message))
        return message

    def _update_goal(self, goal: dict) -> None:
        self.goal = goal
        write_readable_json(self.archive / "goal.json", goal)

    def _event(self, message: dict) -> None:
        method = message.get("method")
        if method is None:
            raise ValueError(f"Unexpected Codex RPC response: {message.get('id')}")
        if "id" in message:
            # Non-interactive workers cannot provide user approvals or input.
            self._send(dict(id=message["id"], error=dict(code=-32601, message="Unsupported server request")))
            return
        params = message.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError(f"Invalid Codex event parameters: {method}")
        if self.thread_id and params.get("threadId") not in (None, self.thread_id):
            return
        event = {**params, "type": method.replace("/", ".")}
        if method == "thread/started":
            event["thread_id"] = params["thread"]["id"]
        elif method == "thread/goal/updated":
            self._update_goal(params["goal"])
        elif method == "thread/goal/cleared":
            raise ValueError("Codex goal cleared before completion")
        elif method == "turn/started":
            self.active_turns.add(params["turn"]["id"])
        elif method == "turn/completed":
            turn = params["turn"]
            self.active_turns.discard(turn["id"])
            self.completed_turns.add(turn["id"])
            if turn["status"] != "completed":
                self.failed_turn = turn
                event["type"] = "turn.failed"
        elif method.startswith("item/") and "item" in params:
            item = params["item"]
            normalized = {self._snake(key): value for key, value in item.items()}
            normalized["type"] = self._snake(item["type"])
            if isinstance(normalized.get("status"), str):
                normalized["status"] = self._snake(normalized["status"])
            event["item"] = normalized
            if method == "item/completed" and item["type"] == "agentMessage":
                (self.archive / "last-message.txt").write_text(item["text"], encoding="utf-8")
        self._log(self.chat_log, event)

    @staticmethod
    def _snake(value: str) -> str:
        return re.sub(r"(?<!^)(?=[A-Z])", "_", value).lower()

    def request(self, method: str, params: dict) -> dict:
        """发送 RPC 请求，处理等待响应期间的异步通知。"""
        self.request_id += 1
        request_id = self.request_id
        self._send(dict(id=request_id, method=method, params=params))
        while True:
            message = self._receive()
            if message.get("id") == request_id and "method" not in message:
                if "error" in message:
                    raise ValueError(f"Codex {method} failed: {message['error']}")
                return message["result"]
            self._event(message)

    def run(self, workspace: Path, objective: str, prompt: str) -> None:
        """启动角色会话并等待 Goal 与最终回合均成功完成。"""
        self.request("initialize", dict(clientInfo=dict(name="co-rsi", version="1"),
                                        capabilities=dict(experimentalApi=True)))
        self._send(dict(method="initialized"))
        thread = self.request("thread/start", dict(cwd=str(workspace), model="gpt-6.1-sol",
                                                   approvalPolicy="never", sandbox="danger-full-access"))
        self.thread_id = thread["thread"]["id"]
        goal = self.request("thread/goal/set", dict(threadId=self.thread_id, objective=objective,
                                                    status="active", origin="user"))
        self._update_goal(goal["goal"])
        turn = self.request("turn/start", dict(threadId=self.thread_id, effort="low",
                                               input=[dict(type="text", text=prompt)]))["turn"]
        if turn["id"] not in self.completed_turns:
            self.active_turns.add(turn["id"])
        checked_turns = 0
        while True:
            if self.failed_turn is not None:
                raise ValueError(f"Codex turn {self.failed_turn['status']}: {self.failed_turn.get('error')}")
            if len(self.completed_turns) > checked_turns:
                checked_turns = len(self.completed_turns)
                goal = self.request("thread/goal/get", dict(threadId=self.thread_id))
                if goal.get("goal") is None:
                    raise ValueError("Codex goal disappeared before completion")
                self._update_goal(goal["goal"])
                continue
            status = self.goal["status"]
            if status not in ("active", "complete"):
                raise ValueError(f"Codex goal ended with status {status}")
            if status == "complete" and self.completed_turns and not self.active_turns:
                return
            self._event(self._receive())

    def shutdown(self) -> None:
        """请求中断活动回合，关闭传输并清理 App Server 进程。"""
        if self.process.poll() is not None:
            return
        try:
            # Give the server a short opportunity to cancel tools before closing its transport.
            self.deadline = time.monotonic() + 3
            for turn_id in tuple(self.active_turns):
                self.request("turn/interrupt", dict(threadId=self.thread_id, turnId=turn_id))
            while self.active_turns:
                self._event(self._receive())
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
        try:
            self.process.stdin.close()
            self.process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            if self.timeout is not None:
                terminate(self.process)
            else:
                self.process.kill()
            self.process.wait()


def run_codex_goal(workspace: Path, archive: Path, objective: str, prompt: str, timeout: float | None) -> int:
    """执行 Goal 并保留原始 RPC、兼容日志和最终目标状态。"""
    command = ["codex", "app-server", "--listen", "stdio://", "--enable", "goals",
               "-c", 'model_reasoning_effort="low"']
    with ((archive / "rpc.jsonl").open("w", encoding="utf-8") as raw_log,
          (archive / "chat.jsonl").open("w", encoding="utf-8") as chat_log,
          (archive / "stderr.log").open("wb") as errors,
          selectors.DefaultSelector() as selector):
        process = subprocess.Popen(command, cwd=workspace, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=errors, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                                   start_new_session=timeout is not None)
        selector.register(process.stdout, selectors.EVENT_READ)
        session = CodexSession(process, archive, timeout, raw_log, chat_log, selector)
        try:
            session.run(workspace, objective, prompt)
            return 0
        finally:
            session.shutdown()
            process.stdout.close()
            process.stdin.close()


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
    for name in ("prompt.md", "chat.jsonl", "rpc.jsonl", "goal.json", "stderr.log", "last-message.txt"):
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
        objective, prompt, outputs = render_prompt(
            user=user_prompt, role=role, context=context_prompt, workspace=workspace,
            archive=archive, variables=prompt_variables,
        )
        (archive / "prompt.md").write_text(f"## 目标\n\n{objective}\n\n{prompt}", encoding="utf-8")
        errors = []
        try:
            remaining = None if timeout is None else max(0, timeout - (time.monotonic() - started))
            if remaining == 0:
                break
            exit_code = run_codex_goal(workspace, archive, objective, prompt, remaining)
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            exit_code = 1
            errors.append(str(error))
        if exit_code and not errors:
            errors.append(f"Agent 执行失败，退出码 {exit_code}")
        errors.extend(_archive_outputs(workspace, archive, outputs, archive_outputs=archive_outputs))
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
