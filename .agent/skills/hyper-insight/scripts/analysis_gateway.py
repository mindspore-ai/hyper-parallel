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
"""Model configuration for a trusted, same-account HyperInsight server."""

import asyncio
import contextlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
import tempfile
import time
import uuid

from aiohttp import ClientError, ClientSession, ClientTimeout
from cryptography.fernet import Fernet, InvalidToken
from yarl import URL

from analysis_cli import AgentCLI, CliError
from analysis_queue import private_directory


class SettingsError(ValueError):
    pass


MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:+@-]{0,159}")


def approved_gateways():
    policy = os.environ.get("HYPERINSIGHT_ALLOWED_BASE_URLS")
    if policy is None:
        return None
    addresses = (value.strip().rstrip("/") for value in policy.split(","))
    return tuple(dict.fromkeys(base for base in addresses if valid_gateway(base)))


def valid_gateway(base):
    """Check the URL scheme and authority before allowing model requests."""
    if len(base) > 512 or not re.fullmatch(r"[A-Za-z0-9_./:-]+", base):
        return False
    try:
        url = URL(base)
        return bool(
            url.host
            and url.port
            and url.user is None
            and url.password is None
            and re.fullmatch(r"[A-Za-z0-9_.-]+(?::[0-9]+)?", url.raw_authority)
            and not any(part in (".", "..") for part in base.split("/"))
            and not url.path.endswith(("/responses", "/completions", "/models"))
            and (str(url.scheme) == "https" or (str(url.scheme) == "http" and str(url.host) == "127.0.0.1"))
        )
    except (ValueError, UnicodeError):
        return False


def gateway_allowed(base):
    gateways = approved_gateways()
    if gateways is not None:
        return base in gateways
    return valid_gateway(base) and str(URL(base).scheme) == "https"


def validated(data, current, catalog=False):
    """Validate model options and gateway configuration."""
    if not isinstance(data, dict):
        raise SettingsError("请检查配置字段。")
    data = {"model": "", "effort": "", "context": "", **data}
    if set(data) != {"base", "model", "key", "mode", "effort", "context"} or not all(
        isinstance(value, str) for value in data.values()
    ):
        raise SettingsError("请检查配置字段。")
    base = data["base"].strip().rstrip("/")
    if data["mode"] != "codex":
        raise SettingsError("仅支持服务端 Codex Agent。")
    if not gateway_allowed(base):
        if approved_gateways() is not None:
            raise SettingsError("该网关不在服务端允许的地址列表中。")
        raise SettingsError("请填写 HTTPS 网关根地址，可含版本前缀，不含凭据、参数或具体请求路径。")
    model = data["model"].strip()
    if not catalog and not MODEL_ID.fullmatch(model):
        raise SettingsError("请检查接口类型及模型名称。")
    if data["effort"] not in ("", "none", "minimal", "low", "medium", "high", "xhigh"):
        raise SettingsError("思考强度无效。")
    context = data["context"]
    if context and (not re.fullmatch(r"[0-9]{4,7}", context) or not 4096 <= int(context) <= 2000000):
        raise SettingsError("上下文长度须为 4096 至 2000000 之间的整数。")
    key = data["key"].strip()
    if not key and current and (current["base"], current["mode"]) == (base, data["mode"]):
        key = current["key"]
    if not re.fullmatch(r"[!-~]{1,4096}", key):
        raise SettingsError("请输入 API Key。更换地址或接口类型时必须重新填写。")
    return {
        "base": base,
        "model": model,
        "mode": data["mode"],
        "key": key,
        "effort": data["effort"],
        "context": context,
    }


async def read_json(response):
    raw = bytearray()
    async for chunk in response.content.iter_chunked(65536):
        raw.extend(chunk)
        if len(raw) > 2**20:
            raise ValueError("响应超限")
    return json.loads(raw)


async def models(config):
    """Read model identifiers from the configured service."""
    try:
        async with ClientSession(timeout=ClientTimeout(total=15)) as client:
            async with client.get(
                config["base"] + "/models",
                allow_redirects=False,
                headers={"Authorization": "Bearer " + config["key"]},
            ) as response:
                if response.status != 200:
                    raise SettingsError(f"模型目录返回 HTTP {response.status}，可核对权限或手填模型。")
                result = await read_json(response)
        entries = result.get("data", result.get("models")) if isinstance(result, dict) else result
        if not isinstance(entries, list):
            raise ValueError()
        names = [item.get("id") if isinstance(item, dict) else item for item in entries]
        available = sorted(
            {
                name
                for name in names
                if isinstance(name, str) and MODEL_ID.fullmatch(name) and config["key"] not in name
            },
            key=str.casefold,
        )
        if not available:
            raise ValueError()
        return {"models": available}
    except SettingsError:
        raise
    except (ValueError, OSError, ClientError, asyncio.TimeoutError):
        raise SettingsError("未获取到可用模型，请核对网关、证书或手填模型。") from None


def cipher(create):
    """Load the service account cipher for encrypted settings."""
    directory = Path.home() / ".hyperinsight"
    private_directory(directory)
    path = directory / "model.key"
    if create:
        with contextlib.suppress(FileExistsError):
            with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
                stream.write(Fernet.generate_key())
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
        raise PermissionError()
    return Fernet(path.read_bytes())


class GatewayCodex(AgentCLI):
    """Bind the restricted client to a configured gateway."""

    def __init__(self, config, folder):
        super().__init__()
        self.codex = True
        try:
            self.prepare("codex")
        except ValueError:
            raise SettingsError("未找到 Codex CLI，请在保存 Profiling 的机器上安装后重试。") from None
        private_directory(folder)
        self.env.update(HOME=str(folder), CODEX_HOME=str(folder), HYPERINSIGHT_GATEWAY_KEY=config["key"])
        self.model = config["model"]
        self.options = []
        if config.get("effort"):
            self.options.extend(["-c", "model_reasoning_effort=" + json.dumps(config["effort"])])
        if config.get("context"):
            self.options.extend(["-c", "model_context_window=" + config["context"]])
        self.provider = (
            'model_providers.hyperinsight={name="HyperInsight",wire_api="responses",'
            'env_key="HYPERINSIGHT_GATEWAY_KEY",request_max_retries=0,stream_max_retries=0,'
            "base_url=" + json.dumps(config["base"]) + "}"
        )

    def command(self, session):
        args = super().command(session)
        return [
            *args[:2],
            "-c",
            'model_provider="hyperinsight"',
            "-c",
            self.provider,
            "-m",
            self.model,
            *self.options,
            *args[2:],
        ]


async def query(config, packet, session, folder, progress, evidence=None):
    """Return evidence matching the requested analysis scope."""
    try:
        if config["mode"] != "codex" or not gateway_allowed(config["base"]):
            raise CliError("模型服务未经批准。")
        agent = GatewayCodex(config, folder)
        agent.evidence = evidence or {}
        reply = await agent.ask(packet, session, folder, progress)
        if not reply["text"].strip() or config["key"] in reply["text"]:
            raise CliError("网关响应为空或含敏感数据。")
        return reply
    except SettingsError:
        raise
    except (ClientError, OSError):
        raise CliError("连接失败，请检查网络、证书和服务地址。") from None
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        raise CliError("模型响应不可用，请检查接口兼容性和返回内容。") from None


class WebGateway:
    """Manage validated model settings and isolated chat sessions."""

    codex = True

    def __init__(self, directory):
        self.evidence = {}
        private_directory(directory)
        self.directory = directory.resolve()
        self.path = self.directory / "gateway.enc"
        self.config = None
        self.version = uuid.uuid4().hex
        self.proof = secrets.token_bytes(32)
        self.testing = False
        self.warning = ""
        if self.path.exists():
            try:
                record = json.loads(cipher(False).decrypt(self.path.read_bytes()))
                self.version = uuid.UUID(record["version"]).hex
                self.config = validated(record["config"], None)
            except (OSError, InvalidToken, ValueError, TypeError, KeyError):
                self.warning = "无法读取原配置，请重新认证或清除。"

    @property
    def name(self):
        return "Codex CLI"

    @property
    def database(self):
        return self.database_for(self.config, self.version)

    @staticmethod
    def database_for(config, version):
        return "questions-web-" + version + ".sqlite" if config else "questions-unconfigured.sqlite"

    def public(self):
        """Return settings suitable for the browser without credentials."""
        gateways = approved_gateways()
        result = {
            "version": self.version,
            "configured": bool(self.config),
            "warning": self.warning,
            "customBase": gateways is None,
            "gateways": list(gateways or ()),
        }
        if self.config:
            result.update(
                {name: self.config[name] for name in ("base", "model", "mode", "effort", "context")}
            )
        return result

    def signature(self, config, expires):
        message = json.dumps([self.version, config, expires]).encode()
        return hmac.digest(self.proof, message, "sha256").hex()

    async def configure(self, body, queue):
        """Test or apply model settings for the current queue."""
        if not isinstance(body, dict) or body.get("version") != self.version:
            raise SettingsError("配置已变化，请关闭设置后重新打开。")
        action = body.get("action")
        if action == "models":
            return await models(validated(body.get("config"), self.config, catalog=True))

        async def _apply_gateway_settings():
            config = None if action == "clear" else validated(body.get("config"), self.config)
            if action == "test":
                assert config is not None
                if self.testing:
                    raise SettingsError("已有连接测试正在进行。")
                self.testing = True
                try:
                    probe = {
                        "report": "connection-test",
                        "scopes": [],
                        "messages": ["连接测试，请只回复 OK。"],
                    }
                    with tempfile.TemporaryDirectory(dir=self.directory) as work:
                        await asyncio.wait_for(
                            query(config, probe, None, Path(work), lambda text: None), 60
                        )
                except asyncio.TimeoutError:
                    raise SettingsError("测试超时，请检查网关地址和模型可用性。") from None
                except CliError:
                    raise SettingsError(
                        "Codex 连接失败，请核对地址、密钥、模型和 Responses 流式接口。"
                    ) from None
                finally:
                    self.testing = False
                deadline = int(time.time()) + 300
                return {"expires": deadline, "proof": self.signature(config, deadline)}
            if (
                self.testing
                or queue.active
                or queue.db.execute("SELECT 1 FROM turns WHERE status='queued'").fetchone()
            ):
                raise SettingsError("请等待测试和分析任务结束后再更改配置。")
            if action == "save":
                expires, proof = body.get("expires"), body.get("proof")
                if (
                    not isinstance(expires, int)
                    or expires <= time.time()
                    or not isinstance(proof, str)
                    or not proof.isascii()
                    or not hmac.compare_digest(proof, self.signature(config, expires))
                ):
                    raise SettingsError("配置未测试、已更改或测试已过期，请重新测试连接。")
                if config == self.config:
                    return self.public()
            elif action != "clear":
                raise SettingsError("无效的设置操作。")
            version = uuid.uuid4().hex
            try:
                queue.open_database(
                    self.database_for(config, version), lambda: self.persist(config, version)
                )
            except (sqlite3.Error, OSError, ValueError):
                raise SettingsError("保存失败，请检查私有目录、密钥文件权限和磁盘空间。") from None
            self.config, self.version, self.warning = config, version, ""
            return self.public()

        return await _apply_gateway_settings()

    def persist(self, config, version):
        """Store the encrypted configuration in the private state directory."""
        if config:
            encrypted = cipher(True).encrypt(json.dumps({"config": config, "version": version}).encode())
            with tempfile.TemporaryDirectory(dir=self.directory) as folder:
                temporary = Path(folder) / "config"
                with os.fdopen(
                    os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
                ) as stream:
                    stream.write(encrypted)
                os.replace(temporary, self.path)
        else:
            self.path.unlink(missing_ok=True)

    async def ask(self, packet, session, _, progress):
        if not self.config:
            raise CliError("请先设置模型。")
        return await query(
            self.config,
            packet,
            session,
            self.directory / ("codex-" + self.version),
            progress,
            self.evidence,
        )
