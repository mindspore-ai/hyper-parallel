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

import ast
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from corsi.adapters.workers.agentic import cli as agent_cli
from corsi.contracts.models import validate_relative_path
from corsi.substrate.json_io import load_json_strict, write_json_atomic
from corsi.substrate.process.command import terminate
from corsi.substrate.storage._archive_storage import checked_path, read_regular

from util import checked_type, json_object, require


OPTIMIZATION_REPORT_MAX_BYTES = 8192


def _compile_python(content: bytes, path: str) -> None:
    compile(content, path, "exec")


def _check_layout(content: bytes, path: str) -> None:
    require(json_object(content, path).get("status") == "PASS", "Layout pin did not pass")


def parse_optimization_report(raw: bytes, path: str) -> dict[str, str]:
    """Validate and normalize the optimization summary for delivery and history."""
    require(len(raw) <= OPTIMIZATION_REPORT_MAX_BYTES, "optimization report exceeds 8 KiB")
    report = json_object(raw, path)
    require(report.keys() == {"change", "mechanism"}, "expected exactly the change and mechanism fields")
    for field, value in report.items():
        require(isinstance(value, str) and value.strip() and len(value) <= 300,
                f"{field} must be nonempty text of at most 300 characters")
    return {field: value.strip() for field, value in report.items()}


OUTPUT_CHECKS = {
    "json_object": json_object,
    "layout_pass": _check_layout,
    "optimization_report": parse_optimization_report,
    "python_compile": _compile_python,
}


@dataclass(frozen=True)
class RequiredOutput:
    """One file declared by the prompt, with its destination and content rules."""

    path: str
    scope: str
    checks: tuple[str, ...]
    required_functions: tuple[str, ...]

    @property
    def artifact(self) -> str:
        """Return the file's path relative to the session archive."""
        return f"outputs/{self.path}"

    def validate(self, content: bytes) -> None:
        """Check file contents without executing any delivered code."""
        require(bool(content), "empty file")
        for check in self.checks:
            OUTPUT_CHECKS[check](content, self.path)
        if self.required_functions:
            tree = ast.parse(content, filename=self.path)
            functions = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
            missing = [name for name in self.required_functions if name not in functions]
            require(not missing, f"Missing top-level functions: {', '.join(missing)}")


def _run_codex(workspace, archive, prompt_text, timeout):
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
            start_new_session=timeout is not None,
        ) as agent,
    ):
        try:
            agent.communicate(prompt_text.encode("utf-8"), timeout=timeout)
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


def _required_outputs(prompt: str) -> list[RequiredOutput]:
    sections = re.split(r"^## 必需产物[ \t]*\r?$", prompt, flags=re.MULTILINE)
    if len(sections) != 2:
        raise ValueError("Prompt must contain exactly one '## 必需产物' section")
    block = re.match(r"\s*```json[ \t]*\r?\n(.*?)\r?\n```[ \t]*(?:\r?\n|$)", sections[1], re.DOTALL)
    if not block:
        raise ValueError("Required outputs must be declared in a fenced JSON block")
    declarations = checked_type(load_json_strict(block[1]), list, "required output list")
    outputs = []
    for item in declarations:
        item = checked_type(item, dict, "required output declaration")
        require(item.keys() <= {"path", "scope", "checks", "required_functions"}, "Unknown output field")
        path = item.get("path")
        validate_relative_path(path)
        scope = item.get("scope", "workspace")
        require(scope in ("workspace", "session"), f"Invalid output scope: {path}")
        checks = checked_type(item.get("checks", []), list, "output checks")
        require(all(isinstance(name, str) and name in OUTPUT_CHECKS for name in checks), f"Unknown check: {path}")
        functions = checked_type(item.get("required_functions", []), list, "required functions")
        require(all(isinstance(name, str) and name.isidentifier() for name in functions),
                f"Invalid required function name: {path}")
        outputs.append(RequiredOutput(path, scope, tuple(checks), tuple(functions)))
    require(len({output.path for output in outputs}) == len(outputs), "Duplicate required output path")
    return outputs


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
            if previous is not None and isinstance(error, FileNotFoundError):
                files.append(dict(path=name, operation="delete"))
            continue
        try:
            if output.scope == "workspace":
                checked_path(archive, output.artifact, create_parents=True).write_bytes(content)
            operation = "add" if previous is None else "modify"
            files.append(dict(path=name, operation=operation, artifact=output.artifact))
            output.validate(content)
        except (OSError, SyntaxError, ValueError) as error:
            errors.append(f"{name}: {error}")
    return files, errors


def run_agent(
    workspace: Path, prompt_text: str, *, archive: Path, role: str, timeout: float | None = None,
) -> int:
    """Run Codex and archive one preparation or search session."""
    started = time.monotonic()
    outputs = _required_outputs(prompt_text)
    archive = archive.absolute()
    archive.mkdir(parents=True, mode=0o700, exist_ok=True)
    before = []
    session_paths = []
    for output in outputs:
        if output.scope == "session":
            # 会话文件直接写入快照外的归档，避免被计入候选源码改动。
            previous = _existing_output(archive, output.artifact)
            session_paths.append(f"- `{output.path}` → `{archive / output.artifact}`")
        else:
            previous = _existing_output(workspace, output.path)
        before.append((output, previous))
    if session_paths:
        prompt_text += "\n\n## 本轮会话产物写入位置\n\n直接写入以下绝对路径。\n\n" + "\n".join(session_paths) + "\n"
    (archive / "prompt.md").write_text(prompt_text, encoding="utf-8")
    if timeout is not None:
        timeout = max(0, timeout - (time.monotonic() - started))
    exit_code = _run_codex(workspace, archive, prompt_text, timeout)
    files, errors = _archive_outputs(workspace, archive, before)
    delivery = dict(session_id=archive.name, role=role, files=files,
                    required_outputs=[output.path for output in outputs], validation_errors=errors)
    delivery["exit_code"] = exit_code or int(bool(errors))
    write_json_atomic(archive / "delivery.json", delivery)
    return delivery["exit_code"]


def main() -> int:
    """Run the command declared by the performance recipe."""
    archive, role, prompt_file = sys.argv[1:]
    print(f"Agent archive: {archive}", flush=True)
    prompt = Path(prompt_file).read_text(encoding="utf-8")
    return run_agent(Path.cwd(), prompt, archive=Path(archive), role=role)


if __name__ == "__main__":
    raise SystemExit(main())
