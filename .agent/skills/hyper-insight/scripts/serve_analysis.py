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
"""Serve trusted Skill reports to the current Linux account."""

from importlib import import_module
import argparse
import asyncio
import html as markup
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import webbrowser
from typing import Any

from analysis_report import decode_report, digest, embed, event_index, payload
from assemble_report import OFFLINE_POLICY


def local_owner(transport):
    """Check that both endpoints belong to the same local account."""
    peer = transport.get_extra_info("peername")
    local = transport.get_extra_info("sockname")
    if not peer or not local or peer[0] != "127.0.0.1" or local[0] != "127.0.0.1":
        return False
    if os.name == "nt":
        psutil = import_module("psutil")

        try:
            for conn in psutil.net_connections(kind="tcp4"):
                if conn.laddr == peer and conn.raddr == local and conn.pid and conn.status == "ESTABLISHED":
                    return psutil.Process(conn.pid).username() == psutil.Process().username()
        except (psutil.Error, OSError):
            return False
        return False
    try:
        with open("/proc/net/tcp", encoding="ascii") as sockets:
            for line in sockets:
                fields = line.split()
                if fields[1:4] == [f"0100007F:{peer[1]:04X}", f"0100007F:{local[1]:04X}", "01"]:
                    return int(fields[7]) == os.getuid()
    except (OSError, ValueError, IndexError):
        return False
    return False


def report_work_dir(path: Path) -> str:
    """Read a local workflow only when it belongs to this HTML file."""
    try:
        workflow = json.loads(path.with_name("workflow.json").read_text(encoding="utf-8"))
        if Path(workflow["html"]).resolve() != path.resolve():
            return ""
        source = workflow.get("input", {})
        for value in (workflow.get("work_dir"), source.get("requested_path"), source.get("profiling")):
            if value and Path(value).is_absolute():
                candidate = Path(value)
                if candidate.is_file() and not workflow.get("work_dir"):
                    candidate = candidate.parent
                return str(candidate.resolve()) if candidate.is_dir() else ""
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        return ""
    return ""


def application(paths, directory, port, wake=None, cli=None, source=None, skills=None, work_dir=None):
    """Application."""
    web = import_module("aiohttp").web
    questions = import_module("analysis_queue").Questions

    reports: dict[str, str] = {}
    defaults = {}
    links = []
    address = f"127.0.0.1:{port}"
    origin = f"http://{address}"
    queue = questions(directory, reports, wake, cli=cli)
    gateway = cli if hasattr(cli, "configure") else None
    if getattr(cli, "codex", False):
        cli.evidence = {}
    chat_bundle = import_module("render_parallel").chat_bundle

    chat = chat_bundle()
    settings = Path(__file__).with_name("model_settings.js").read_text(encoding="utf-8") if gateway else ""
    for path in paths:
        html = path.read_text(encoding="utf-8")
        key = digest(payload(html, "pp-schedule-data"))
        if cli:
            defaults[key] = str(work_dir) if work_dir else report_work_dir(path)
        info = json.loads(payload(html, "pp-analysis-data"))
        if (
            key in reports
            or info.get("report", key) != key
            or info.get("history")
            or 'name="pp-live"' in html
        ):
            raise ValueError("请选择不重复、版本一致、未嵌入历史的可信报告")
        if html.count("const liveReport = ") != 1 or html.count("\ninitializeChat();") != 1:
            raise ValueError("当前 HTML 不支持在线模型设置，请重新渲染时间轴报告")
        start = html.index("const liveReport = ")
        end = html.index("\ninitializeChat();", start)
        reports[key] = (html[:start] + chat + html[end:]).replace(OFFLINE_POLICY, "", 1)
        if getattr(cli, "codex", False):
            evidence = import_module("analysis_evidence").Evidence

            report = decode_report(payload(html, "pp-schedule-data"))
            queue.index[key] = event_index(html, report)
            cli.evidence[key] = evidence(html, report, queue.index[key], source, skills or {})
            del report
        else:
            queue.index[key] = event_index(html)
        links.append(f'<li><a href="/report/{key}">{markup.escape(path.name)}</a></li>')

    @web.middleware
    async def restrict(request, handler):
        if (
            request.host != address
            or request.headers.get("Origin", origin) != origin
            or not local_owner(request.transport)
        ):
            raise web.HTTPForbidden()
        site = request.headers.get("Sec-Fetch-Site", "none")
        if site not in ("none", "same-origin") or (
            request.path.startswith("/api/") and site != "same-origin"
        ):
            raise web.HTTPForbidden()
        if request.method == "POST" and (
            request.headers.get("Origin") != origin or request.content_type != "application/json"
        ):
            raise web.HTTPForbidden()
        if request.match_info.get("report") is not None and request.match_info["report"] not in reports:
            raise web.HTTPNotFound()
        try:
            response = await handler(request)
        except (ValueError, KeyError, AttributeError, TypeError, OverflowError):
            raise web.HTTPBadRequest() from None
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        )
        return response

    async def home(_):
        if len(reports) == 1:
            raise web.HTTPFound("/report/" + next(iter(reports)))
        return web.Response(
            text='<meta charset="utf-8"><title>HyperInsight</title><h2>HyperInsight</h2><ul>'
            + "".join(links)
            + "</ul>",
            content_type="text/html",
        )

    async def report_page(request):
        key = request.match_info["report"]
        html = reports[key].replace("</head>", f'<meta name="pp-live" content="{key}"></head>', 1)
        if gateway:
            html = html.replace("\ninitializeChat();", "\n" + settings + "\ninitializeChat();", 1)
        return web.Response(text=html, content_type="text/html")

    async def state(request):
        key = request.match_info["report"]
        result = {"agent": queue.state, "revision": queue.revision[key]}
        if cli:
            result["backend"] = cli.name
            if hasattr(cli, "catalog"):
                result["agents"] = cli.catalog
            result["workDir"] = defaults[key]
            result["skills"] = sorted(skills or {})
        if gateway:
            result["settings"] = gateway.public()
        if request.query.get("revision") != queue.revision[key]:
            result["turns"] = queue.history(key, include_options=hasattr(cli, "catalog"))
        return web.json_response(result)

    async def ask(request):
        body = await request.json()
        if gateway and request.headers.get("X-Model-Version") != gateway.version:
            raise web.HTTPConflict()
        key = request.match_info["report"]
        if not isinstance(body, dict):
            raise web.HTTPBadRequest()
        options = cli.validate(body.pop("options", None)) if hasattr(cli, "catalog") else None
        selected = body.pop("workDir", defaults.get(key, "")) if cli else ""
        if set(body) != {"text", "parent"} or not isinstance(selected, str):
            raise web.HTTPBadRequest()
        if selected:
            try:
                candidate = Path(selected)
                if (
                    not candidate.is_absolute()
                    or selected.startswith(("\\\\", "//"))
                    or not candidate.is_dir()
                    or not os.access(candidate, os.X_OK)
                ):
                    raise ValueError
                selected = str(candidate.resolve(strict=True))
            except (OSError, ValueError, RuntimeError):
                return web.json_response(
                    {"error": "工作目录不可用，请填写服务所在机器上已有目录的绝对路径"}, status=422
                )
        return web.json_response(
            queue.submit(key, body["text"], body["parent"], selected, options), status=202
        )

    probe_lock = asyncio.Lock()

    async def probe(request):
        cli_error = import_module("analysis_cli").CliError

        options = cli.validate(await request.json())
        if probe_lock.locked():
            return web.json_response({"error": "正在测试连接"}, status=422)
        packet = {
            "report": "probe",
            "options": options,
            "scopes": [],
            "messages": ["连接测试，请简短回答。"],
        }
        async with probe_lock:
            try:
                await asyncio.wait_for(cli.ask(packet, None, directory, lambda _: None), 60)
            except (cli_error, OSError, ValueError, KeyError, asyncio.TimeoutError):
                return web.json_response({"error": "测试失败，请检查登录、网络或模型权限"}, status=422)
        return web.json_response({"ok": True})

    async def configure(request):
        settings_error = import_module("analysis_gateway").SettingsError

        assert gateway is not None
        try:
            return web.json_response(await gateway.configure(await request.json(), queue))
        except settings_error as error:
            return web.json_response({"error": str(error)}, status=400)
        except OSError:
            return web.json_response({"error": "无法访问私有配置目录，请检查服务账号权限。"}, status=500)

    async def cancel(request):
        queue.cancel(request.match_info["report"], (await request.json())["id"])
        return web.json_response({"cancelled": True})

    async def archive(request):
        key = request.match_info["report"]
        if request.query.get("revision") != queue.revision[key]:
            raise web.HTTPConflict(text="历史已更新，请刷新后重新导出")
        info = json.loads(payload(reports[key], "pp-analysis-data"))
        info.update(report=key, history=[row for row in queue.history(key) if row["status"] == "done"])
        offline = embed(reports[key], info).replace("<head>", "<head>" + OFFLINE_POLICY, 1)
        return web.Response(
            text=offline,
            content_type="text/html",
            headers={"Content-Disposition": 'attachment; filename="analysis.html"'},
        )

    app = web.Application(middlewares=[restrict], client_max_size=131072)
    if hasattr(cli, "catalog"):
        app.router.add_post("/api/{report}/probe", probe)
    if gateway:
        app.router.add_post("/api/{report}/settings", configure)
    app.cleanup_ctx.append(queue.listen)
    app.add_routes(
        [
            web.get("/", home),
            web.get("/report/{report}", report_page),
            web.get("/api/{report}/state", state),
            web.get("/api/{report}/archive", archive),
            web.post("/api/{report}/ask", ask),
            web.post("/api/{report}/cancel", cancel),
        ]
    )
    return app


def _spawn_service(arguments):
    """Detach a long-running service whose lifetime exceeds the startup check."""
    return subprocess.Popen(
        [sys.executable, "-Bu", str(Path(__file__).resolve()), *arguments],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=os.name != "nt",
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def start_background(arguments):
    """Wait for the server readiness message before returning."""
    process = _spawn_service(arguments)
    assert process.stdout is not None
    with process.stdout as stream:
        lines = []
        reader = threading.Thread(target=lambda: lines.append(stream.readline()), daemon=True)
        reader.start()
        reader.join(180)
        if reader.is_alive():
            process.terminate()
        message = lines[0] if lines else ""
    if not message.startswith("HyperInsight "):
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise ValueError("服务未就绪，请检查报告、端口及私有目录，去掉 --background 查看详情")
    print(message.strip(), f"PID={process.pid}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="*")
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--open", action="store_true", help="就绪后打开本机浏览器")
    parser.add_argument("--work-dir", type=Path, help="覆盖报告默认的 Agent 工作目录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--agent", action="store_true")
    mode.add_argument(
        "--agent-cli", metavar="local|web|auto|codex|PATH", help="local 使用已登录的 Codex 或 Claude Code"
    )
    mode.add_argument("--wake-socket", type=Path)
    parser.add_argument("--source-root", type=Path, help="显式授权检索的训练源码目录")
    parser.add_argument("--analysis-skill", action="append", default=[], metavar="NAME=SKILL.md")
    parser.add_argument("--background", action="store_true", help="独立运行服务，就绪后输出地址与 PID")
    parser.add_argument("--port", type=int, default=8771)
    args = parser.parse_args()
    if os.name == "nt":
        if args.agent_cli == "auto":
            args.agent_cli = "local"
        if args.agent_cli not in ("local", "codex"):
            parser.error("Windows 请使用 --agent-cli local 或 codex")
        if not args.state_dir:
            args.state_dir = Path(os.environ["LOCALAPPDATA"]) / "HyperInsight" / str(args.port)
    elif not args.state_dir:
        parser.error("请指定 --state-dir")

    def _validate_options():
        if args.work_dir:
            args.work_dir = args.work_dir.expanduser().resolve()
            if not args.agent_cli or not args.work_dir.is_dir():
                parser.error("--work-dir 需要 --agent-cli 和有效目录")
        if (os.name != "nt" and not sys.platform.startswith("linux")) or not 1 <= args.port <= 65535:
            parser.error("在线服务要求 Windows 或 Linux 和有效本地端口")
        if (args.source_root or args.analysis_skill) and args.agent_cli not in ("auto", "codex", "web"):
            parser.error("源码和 Skill 授权仅适用于 Codex Agent")
        skills = {}
        for entry in args.analysis_skill:
            name, _, filename = entry.partition("=")
            path = Path(filename)
            if (
                not name.replace("-", "_").isidentifier()
                or name in skills
                or path.name != "SKILL.md"
                or not path.is_file()
                or path.is_symlink()
            ):
                parser.error("请为每个 Skill 指定唯一名称和有效的 SKILL.md")
            skills[name] = path.resolve()
        if args.source_root:
            args.source_root = args.source_root.resolve()
            if not args.source_root.is_dir() or args.source_root in (Path("/"), Path.home()):
                parser.error("请指定单独的训练源码目录")
        os.umask(0o077)
        return skills

    skills = _validate_options()
    if args.agent:
        if args.background:
            parser.error("交互接收端不能在后台运行")
        attend = import_module("analysis_queue").attend

        attend(args.state_dir)
        return
    if not args.reports:
        parser.error("请指定本技能生成的可信 HTML")
    if os.name != "nt" and args.agent_cli in ("auto", "codex", "web"):
        preflight = import_module("agent_setup").preflight

        errors = preflight(args.agent_cli == "web")
        if errors:
            parser.error("；".join(errors))
    try:
        web = import_module("aiohttp").web

        if os.name == "nt":
            import_module("psutil")
    except ImportError:
        parser.error("请安装 scripts/requirements-web.txt 中的在线依赖")
    agent_cli = import_module("analysis_cli").AgentCLI

    cli: Any

    def _create_client():
        nonlocal cli
        if args.agent_cli == "local" or (args.agent_cli == "codex" and os.name == "nt"):
            local_agents = import_module("local_agents").LocalAgents

            cli = local_agents()
            if not args.background:
                asyncio.run(cli.detect("codex" if args.agent_cli == "codex" else None))
        elif args.agent_cli == "web":
            try:
                web_gateway = import_module("analysis_gateway").WebGateway
            except ImportError:
                parser.error("网页认证需要 aiohttp 和 cryptography")
            cli = web_gateway(args.state_dir)
        else:
            cli = agent_cli(args.agent_cli) if args.agent_cli is not None else None

    try:
        _create_client()
        if args.background:
            start_background([arg for arg in sys.argv[1:] if arg != "--background"])
            return
        app = application(
            args.reports,
            args.state_dir,
            args.port,
            args.wake_socket,
            cli,
            args.source_root,
            skills,
            args.work_dir,
        )
    except ValueError as error:
        parser.error(str(error))

    def started(_):
        print(f"HyperInsight http://127.0.0.1:{args.port}/", flush=True)
        if args.open:
            webbrowser.open(f"http://127.0.0.1:{args.port}/")

    web.run_app(
        app, host="127.0.0.1", port=args.port, access_log=None, handler_cancellation=False, print=started
    )


if __name__ == "__main__":
    main()
