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
"""Discover local clients and bind each report turn to its selected capabilities."""

import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import uuid
from urllib.request import getproxies

from analysis_cli import AgentCLI, CliError
from analysis_report import safe_text


def find_binary(kind: str) -> Path | None:
    """Resolve trusted launch-time overrides, desktop installs and PATH clients."""
    override = os.getenv(f"HYPERINSIGHT_{kind.upper()}")
    if override:
        target = Path(override)
        return target.resolve() if target.is_absolute() and target.is_file() else None
    if kind == "codex" and os.name == "nt":
        folder = Path(os.environ["LOCALAPPDATA"]) / "OpenAI/Codex/bin"
        choices = list(folder.glob("*/codex.exe"))
        if choices:
            return max(choices, key=lambda x: x.stat().st_mtime)
    binary = shutil.which(kind + (".exe" if os.name == "nt" else ""))
    return Path(binary).resolve() if binary else None


def environment(kind: str) -> dict:
    """Use the desktop user's profile, without forwarding the host agent's private environment."""
    keys = (
        "HOME",
        "USERPROFILE",
        "HOMEPATH",
        "HOMEDRIVE",
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "LOCALAPPDATA",
        "APPDATA",
        "PROGRAMDATA",
        "LANG",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_GIT_BASH_PATH",
    )
    env = {key: os.environ[key] for key in keys if key in os.environ}
    if os.name == "nt":
        for protocol, url in getproxies().items():
            if protocol in ("http", "https"):
                env.setdefault(protocol.upper() + "_PROXY", url)
        env.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")
    if kind == "codex":
        home = os.getenv("HYPERINSIGHT_CODEX_HOME") or (
            os.getenv("CODEX_HOME") if os.name != "nt" else None
        )
        if home:
            env["CODEX_HOME"] = home
    return env


def claude_args(binary: str) -> list[str]:
    """Keep user authentication but disable tools, project hooks and external tool servers."""
    return [
        binary,
        "-p",
        "--tools",
        "",
        "--disable-slash-commands",
        "--strict-mcp-config",
        "--setting-sources",
        "user",
        "--settings",
        '{"disableAllHooks":true}',
        "--output-format",
        "stream-json",
        "--verbose",
    ]


async def discover(kind: str, binary: str) -> dict:
    """Query the native protocol without sending an inference request."""
    command = (
        [binary, "app-server"]
        if kind == "codex"
        else [*claude_args(binary), "--input-format", "stream-json", "--no-session-persistence"]
    )
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=Path.home(),
        env=environment(kind),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=4194304,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    async def exchange(request: dict) -> dict:
        process.stdin.write((json.dumps(request) + "\n").encode())
        await process.stdin.drain()
        async for raw in process.stdout:
            reply = json.loads(raw)
            if kind == "codex" and reply.get("id") == request["id"]:
                return reply["result"]
            if kind == "claude" and reply.get("type") == "control_response":
                return reply["response"]["response"]
        raise ValueError("无法读取本机模型目录")

    try:
        if kind == "codex":
            await exchange(
                {
                    "id": 1,
                    "method": "initialize",
                    "params": {"clientInfo": {"name": "hyperinsight", "version": "1"}},
                }
            )
            process.stdin.write(b'{"method":"initialized"}\n')
            result = await exchange({"id": 2, "method": "model/list", "params": {}})
            rows = [
                (x["model"], [item["reasoningEffort"] for item in x["supportedReasoningEfforts"]])
                for x in result["data"]
                if not x.get("hidden")
            ]
        else:
            result = await exchange(
                {"type": "control_request", "request_id": "init", "request": {"subtype": "initialize"}}
            )
            rows = [(x["value"], x.get("supportedEffortLevels") or []) for x in result["models"]]
        return {
            name: [v for v in levels if re.fullmatch("[a-z0-9_-]{1,40}", v)]
            for name, levels in rows
            if re.fullmatch(r"[a-zA-Z0-9][\w.:/-]{0,127}", name)
        }
    finally:
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), 2)
        except asyncio.TimeoutError:
            process.kill()
            await process.wait()
        await process.stdout.read()


class NativeClient(AgentCLI):
    """Use HyperInsight evidence queries with a tool-free native client session."""

    def __init__(self, binary: str, options: dict, evidence: dict):
        super().__init__()
        self.kind = options["agent"]
        self.codex = True  # Both clients use the built-in structured evidence protocol.
        self.binary = binary
        self.name = "Codex" if self.kind == "codex" else "Claude Code"
        self.env = environment(self.kind)
        self.options = options
        self.evidence = evidence

    def command(self, session: str | None) -> list[str]:
        """Keep all overrides scoped to this process."""
        model, effort = self.options["model"], self.options["effort"]
        if self.kind == "codex":
            args = super().command(session)
            options = ["-m", model] if model else []
            if effort:
                options.extend(["-c", "model_reasoning_effort=" + json.dumps(effort)])
            return [*args[:2], *options, *args[2:]]
        args = claude_args(self.binary)
        if model and model != "default":
            args.extend(["--model", model])
        if effort:
            args.extend(["--effort", effort])
        if session:
            args.extend(["--resume", str(uuid.UUID(session))])
        return args

    async def read_reply(self, process, session, progress) -> dict:
        if self.kind == "codex":
            return await super().read_reply(process, session, progress)
        result = None
        async for line in process.stdout:
            event = json.loads(line)
            if event.get("subtype") == "api_retry":
                if event.get("attempt", 0) >= 4:
                    raise CliError("Claude Code 多次重试失败，请检查本机服务连接、登录和模型权限")
                progress("Claude Code 正在重试连接")
            if event.get("type") == "result":
                result = event
        if await process.wait() or not result or result.get("is_error"):
            raise CliError("Claude Code 问答失败，请检查本机登录、网络和模型权限")
        thread = str(uuid.UUID(result["session_id"]))
        if session and session != thread:
            raise CliError("Claude Code 会话不匹配")
        return {"text": safe_text(result["result"]), "session": thread}


class LocalAgents:
    """Validate each request against the locally discovered model catalog."""

    name = "本机 Agent"
    database = "questions-local.sqlite"
    codex = True

    def __init__(self):
        self.catalog = {}
        self.binaries = {}
        self.evidence = {}

    async def detect(self, only=None) -> None:
        """Query installed clients for their available models."""

        async def inspect(kind):
            try:
                binary = find_binary(kind)
                if not binary:
                    return
                models = await asyncio.wait_for(discover(kind, str(binary)), 20)
                if models:
                    self.catalog[kind] = models
                    self.binaries[kind] = str(binary)
            except (asyncio.TimeoutError, OSError, ValueError, TypeError, KeyError, AttributeError):
                return

        if only:
            await inspect(only)
        else:
            await asyncio.gather(inspect("codex"), inspect("claude"))
        if not self.catalog:
            raise ValueError("未发现可用客户端，请检查本机 Codex 或 Claude Code 的安装及版本")

    def validate(self, options: dict) -> dict:
        if not isinstance(options, dict) or set(options) != {"agent", "model", "effort"}:
            raise ValueError("请选择本机 Agent")
        agent, model, effort = (options[key] for key in ("agent", "model", "effort"))
        if not all(isinstance(x, str) for x in (agent, model, effort)) or agent not in self.catalog:
            raise ValueError("未知 Agent")
        models = self.catalog[agent]
        if (model and model not in models) or (effort and effort not in models.get(model, [])):
            raise ValueError("模型或思考强度已不可用")
        return options

    async def ask(self, packet, session, directory, progress):
        options = self.validate(packet.get("options"))
        client = NativeClient(self.binaries[options["agent"]], options, self.evidence)
        return await client.ask(packet, session, directory, progress)
