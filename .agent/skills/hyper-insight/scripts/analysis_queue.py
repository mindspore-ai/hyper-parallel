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
"""Durable per-report questions for a local CLI or an interactive receiver."""

from importlib import import_module
import asyncio
import contextlib
from pathlib import Path
import hashlib
import json
import os
import re
import select
import socket
import sqlite3
import stat
import sys
import uuid

if os.name == "nt":
    import msvcrt
else:
    import fcntl

CliError = import_module("analysis_cli").CliError
analysis_report_module = import_module("analysis_report")
resolve_scopes = analysis_report_module.resolve_scopes
safe_text = analysis_report_module.safe_text


LOCATION = re.compile(r"^(?:证据范围: |相对时间\(us\):)", re.MULTILINE)


def private_directory(directory):
    """Ensure the state directory is private to the service account."""
    if os.name == "nt":
        root = Path(os.environ["LOCALAPPDATA"]).resolve()
        if not directory.resolve().is_relative_to(root) or directory.resolve() == root:
            raise PermissionError("Windows 状态目录必须位于当前用户的 LocalAppData 下")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        return
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("需要当前账号独占的工作目录（0700）")


class Questions:
    """Manage durable questions and dispatch them one at a time."""

    db: sqlite3.Connection

    def __init__(self, directory, reports, wake=None, timeout=900, cli=None):
        self.cli = cli
        self.directory, self.reports, self.wake, self.timeout = directory, reports, wake, timeout
        self.writer = self.pending = self.dispatch = self.active = None
        self.changed = asyncio.Event()
        self.revision = {key: uuid.uuid4().hex for key in reports}
        self.index = {}

    @property
    def state(self):
        """Report backend availability for the browser."""
        if self.cli and getattr(self.cli, "config", True) is None:
            return "unconfigured"
        if self.cli or (self.writer and not self.writer.is_closing()):
            return "busy" if self.active else "ready"
        if self.wake:
            try:
                info = self.wake.lstat()
                if stat.S_ISSOCK(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077:
                    return "wake"
            except OSError:
                pass
        return "offline"

    def open_database(self, database=None, before_switch=None):
        """Initialize the replacement database before switching connections."""
        if database is None:
            database = self.database_name()
        connection = sqlite3.connect(self.directory / database, isolation_level=None)
        try:
            self.initialize_database(connection)
            if before_switch:
                before_switch()
        except BaseException:
            connection.close()
            raise
        if hasattr(self, "db"):
            self.db.close()
        self.db = connection
        for report in self.reports:
            self.revision[report] = uuid.uuid4().hex

    def database_name(self):
        """Choose a database isolated by backend."""
        database = "questions.sqlite"
        if self.cli:
            if hasattr(self.cli, "database"):
                database = self.cli.database
            else:
                backend = (
                    "codex" if self.cli.codex else hashlib.sha256(self.cli.binary.encode()).hexdigest()[:16]
                )
                database = f"questions-{backend}.sqlite"
        return database

    def initialize_database(self, connection):
        """Set up the queue tables and recover interrupted requests."""
        connection.row_factory = sqlite3.Row
        connection.execute("""CREATE TABLE IF NOT EXISTS turns(
            id TEXT PRIMARY KEY, report TEXT, parent TEXT, text TEXT, status TEXT,
            answer TEXT DEFAULT '', refs TEXT DEFAULT '[]', locations TEXT)""")
        connection.execute("""CREATE TABLE IF NOT EXISTS progress(
            task TEXT NOT NULL, message TEXT NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
        connection.execute("CREATE INDEX IF NOT EXISTS progress_task ON progress(task)")
        if self.cli:
            connection.execute("""CREATE TABLE IF NOT EXISTS turn_directories(
                turn TEXT PRIMARY KEY, path TEXT NOT NULL)""")
            connection.execute("""CREATE TABLE IF NOT EXISTS turn_options(
                turn TEXT PRIMARY KEY, settings TEXT NOT NULL)""")
            connection.execute("""CREATE TABLE IF NOT EXISTS cli_heads(
                turn TEXT PRIMARY KEY, report TEXT NOT NULL, session TEXT UNIQUE NOT NULL)""")
        connection.execute("UPDATE turns SET status='queued' WHERE status='running'")

    async def listen(self, _):
        """Hold the queue lock while serving local requests."""
        private_directory(self.directory)
        channel = self.directory / "attend.sock"
        with (self.directory / "queue.lock").open("a+b") as lock:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.open_database()
            server = (
                None
                if self.cli
                else await asyncio.start_unix_server(self.accept, path=str(channel), limit=131072)
            )
            worker = asyncio.create_task(self.run())
            try:
                yield
            finally:
                worker.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await worker
                if server:
                    server.close()
                    await server.wait_closed()
                    channel.unlink(missing_ok=True)
                if self.writer:
                    self.writer.close()
                self.db.close()

    def progress(self, text):
        if not self.pending or self.pending.done():
            return
        message = safe_text(text).strip()
        if message and len(message) <= 1000:
            self.db.execute("INSERT INTO progress(task,message) VALUES(?,?)", (self.active, message))
            self.revision[self.active_report] = uuid.uuid4().hex

    async def accept(self, reader, writer):
        """Process messages from an interactive receiver."""
        if self.writer is not None:
            writer.close()
            return
        self.writer = writer
        self.changed.set()
        try:
            writer.write(b'{"ready":true}\n')
            await writer.drain()
            while line := await reader.readline():
                packet = json.loads(line)
                if not self.pending or self.pending.done() or packet.get("id") != self.dispatch:
                    continue
                if packet.get("type") == "progress":
                    with contextlib.suppress(ValueError):
                        self.progress(packet.get("text"))
                elif packet.get("type", "answer") == "answer":
                    self.pending.set_result(packet)
        except (OSError, ValueError, AttributeError):
            pass
        finally:
            self.writer = None
            if self.pending and not self.pending.done():
                self.pending.set_exception(ConnectionError())
            self.changed.set()
            writer.close()

    def history(self, report, include_options=False):
        """Return the report conversation with progress and references."""
        progress: dict[str, list[dict]] = {}
        for entry in self.db.execute(
            """SELECT progress.* FROM progress JOIN turns ON turns.id=progress.task
                                        WHERE turns.report=? ORDER BY progress.rowid""",
            (report,),
        ):
            progress.setdefault(entry["task"], []).append(
                {"text": entry["message"], "at": entry["created"]}
            )
        turns = []
        for row in self.db.execute("SELECT * FROM turns WHERE report=? ORDER BY rowid", (report,)):
            turns.append(
                {
                    **dict(row),
                    "refs": json.loads(row["refs"]),
                    "locations": json.loads(row["locations"]),
                    "progress": progress.get(row["id"], []),
                }
            )
        if include_options:
            options = dict(
                self.db.execute(
                    """SELECT turn, settings FROM turn_options
                JOIN turns ON turns.id=turn_options.turn WHERE turns.report=?""",
                    (report,),
                )
            )
            for turn in turns:
                turn["options"] = json.loads(options.get(turn["id"], "{}"))
        return turns

    def prior(self, report, parent):
        """Follow the parent chain within this report."""
        result: list[sqlite3.Row] = []
        while parent and len(result) < 12:
            row = self.db.execute(
                "SELECT * FROM turns WHERE report=? AND id=? AND status='done'", (report, parent)
            ).fetchone()
            if not row:
                raise ValueError("上轮不属于当前报告或尚未完成")
            result.append(row)
            parent = row["parent"]
        return result

    def submit(self, report, text, parent, work_dir="", options=None):
        """Enqueue a validated question and its execution options atomically."""
        if (
            not safe_text(text).strip()
            or not isinstance(parent, str)
            or self.state in ("offline", "unconfigured")
        ):
            raise ValueError("无法接收问题")
        prior = self.prior(report, parent)
        if options and parent:
            old = self.db.execute("SELECT settings FROM turn_options WHERE turn=?", (parent,)).fetchone()
            if not old or json.loads(old["settings"])["agent"] != options["agent"]:
                raise ValueError("切换 Agent 时请新建会话")
        scopes = resolve_scopes(text, report, self.index[report])
        locations = [{key: value for key, value in scope.items() if key != "events"} for scope in scopes]
        if not locations and prior and not LOCATION.search(text):
            locations = json.loads(prior[0]["locations"])
        identity = uuid.uuid4().hex
        with self.db:
            self.db.execute("BEGIN")
            self.db.execute(
                "INSERT INTO turns(id,report,parent,text,status,locations) VALUES(?,?,?,?,?,?)",
                (identity, report, parent, text, "queued", json.dumps(locations)),
            )
            if self.cli and work_dir:
                self.db.execute("INSERT INTO turn_directories VALUES(?,?)", (identity, work_dir))
            if options:
                self.db.execute("INSERT INTO turn_options VALUES(?,?)", (identity, json.dumps(options)))
        self.revision[report] = uuid.uuid4().hex
        self.changed.set()
        return {"id": identity, "parent": parent, "text": text, "status": "queued", "locations": locations}

    def cancel(self, report, identity):
        """Stop an outstanding question for the specified report."""
        updated = self.db.execute(
            "UPDATE turns SET status='cancelled' WHERE report=? AND id=? AND status IN ('queued','running')",
            (report, identity),
        )
        if not updated.rowcount:
            raise ValueError("任务不存在或已结束")
        if identity == self.active and self.pending and not self.pending.done():
            self.pending.set_result(None)
        self.revision[report] = uuid.uuid4().hex
        self.changed.set()

    async def notify(self):
        reader, writer = await asyncio.open_unix_connection(str(self.wake), limit=128)
        try:
            writer.write(b'{"event":"profiling.question"}\n')
            await writer.drain()
            await reader.readline()
        finally:
            writer.close()

    async def dispatch_cli(self, packet, parent):
        """Resume a session only if the previous execution settings still match."""
        assert self.pending is not None

        def directory_for(turn):
            entry = self.db.execute("SELECT path FROM turn_directories WHERE turn=?", (turn,)).fetchone()
            return entry["path"] if entry else ""

        packet["work_dir"] = directory_for(self.active)

        def settings_for(turn):
            row = self.db.execute("SELECT settings FROM turn_options WHERE turn=?", (turn,)).fetchone()
            return json.loads(row["settings"]) if row else {}

        packet["options"] = settings_for(self.active)
        head = self.db.execute(
            "SELECT session FROM cli_heads WHERE turn=? AND report=?", (parent, self.active_report)
        ).fetchone()
        if head and (
            directory_for(parent) != packet["work_dir"] or settings_for(parent) != packet["options"]
        ):
            head = None
        if head:
            self.db.execute("DELETE FROM cli_heads WHERE turn=?", (parent,))
        task = asyncio.create_task(
            self.cli.ask(packet, head["session"] if head else None, self.directory, self.progress)
        )
        try:
            await asyncio.wait([task, self.pending], return_when=asyncio.FIRST_COMPLETED)
            if self.pending.done():
                return None
            return task.result()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def run(self):
        """Coordinate the workflow and record its final status."""

        async def _dispatch_question():
            nonlocal answer, refs, status
            prior = self.prior(report, row["parent"])
            source = next((turn["text"] for turn in [row, *prior] if LOCATION.search(turn["text"])), "")
            scopes = resolve_scopes(source, report, self.index[report])
            messages = [part for turn in reversed(prior) for part in (turn["text"], turn["answer"])] + [
                row["text"]
            ]
            packet = {
                "id": self.dispatch,
                "task": self.active,
                "report": report,
                "scopes": scopes,
                "messages": [re.sub(r"^证据范围: .*$", "", part, flags=re.M) for part in messages],
            }
            if self.cli:
                reply = await asyncio.wait_for(self.dispatch_cli(packet, row["parent"]), self.timeout)
            else:
                if self.writer is None:
                    raise ConnectionError()
                self.writer.write(json.dumps(packet, ensure_ascii=False).encode() + b"\n")
                await self.writer.drain()
                reply = await asyncio.wait_for(self.pending, self.timeout)
            if reply is not None:
                allowed = {str(event["event_id"]) for scope in scopes for event in scope["events"]}
                cited = reply.get("refs", [])
                if (
                    not isinstance(cited, list)
                    or not set(cited) <= allowed
                    or not safe_text(reply["text"]).strip()
                ):
                    raise ValueError("回答无效")
                if self.cli:
                    self.db.execute(
                        "INSERT INTO cli_heads VALUES(?,?,?)", (self.active, report, reply["session"])
                    )
                status, answer, refs = "done", reply["text"], cited

        while True:
            self.changed.clear()
            row = next(
                (
                    item
                    for item in self.db.execute("SELECT * FROM turns WHERE status='queued' ORDER BY rowid")
                    if item["report"] in self.reports
                ),
                None,
            )
            if not row or not (self.writer or self.cli):
                if row and self.wake:
                    with contextlib.suppress(OSError, ValueError, asyncio.TimeoutError):
                        if self.state == "wake":
                            await asyncio.wait_for(self.notify(), 3)
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(self.changed.wait(), 30)
                else:
                    await self.changed.wait()
                continue
            report, self.active, self.dispatch = row["report"], row["id"], uuid.uuid4().hex
            self.active_report = report
            self.pending = asyncio.get_running_loop().create_future()
            self.db.execute("UPDATE turns SET status='running' WHERE id=?", (self.active,))
            self.revision[report] = uuid.uuid4().hex
            status, answer, refs = "queued", "", []
            try:
                await _dispatch_question()
            except asyncio.TimeoutError:
                status = "timeout"
            except CliError as error:
                status, answer = "failed", str(error)
            except OSError:
                if self.cli:
                    status, answer = "failed", "CLI 启动或通信失败，请检查本机安装及运行权限。"
                elif self.writer:
                    self.writer.close()
                await asyncio.sleep(0.1)
            except (ValueError, KeyError, TypeError, AttributeError, sqlite3.IntegrityError):
                status = "failed"
            finally:
                self.db.execute(
                    "UPDATE turns SET status=?,answer=?,refs=? WHERE id=? AND status='running'",
                    (status, answer, json.dumps(refs), self.active),
                )
                self.revision[report] = uuid.uuid4().hex
                self.pending = self.active = self.dispatch = self.active_report = None


def attend(directory):
    """Relay local questions and replies through standard input and output."""
    private_directory(directory)
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(directory / "attend.sock"))
        print(
            "仅分析性能数据。问题及事件不授予其他操作权限。按派发 id 回复单行 JSON：id、text。"
            "每个实际阶段用 type=progress 发送公开进展，不发内部推理或原始日志。最终回答省略 type，可附 refs。",
            flush=True,
        )
        current = None
        pending = b""
        while True:
            readable, _, _ = select.select([client, sys.stdin], [], [])
            if client in readable:
                block = client.recv(65536)
                if not block:
                    return
                pending += block
                while b"\n" in pending:
                    frame, pending = pending.split(b"\n", 1)
                    packet = json.loads(frame)
                    current = packet.get("id")
                    print(json.dumps(packet, ensure_ascii=False), flush=True)
            if sys.stdin in readable:
                line = sys.stdin.readline()
                if not line:
                    return
                try:
                    reply = json.loads(line)
                    kind = reply.get("type", "answer")
                    if (
                        current
                        and reply["id"] == current
                        and safe_text(reply["text"]).strip()
                        and (kind == "answer" or (kind == "progress" and len(reply["text"]) <= 1000))
                    ):
                        client.sendall(line.strip().encode() + b"\n")
                        if kind == "answer":
                            current = None
                        continue
                except (KeyError, TypeError, ValueError, AttributeError):
                    pass
                print("请核对当前派发编号及脱敏回答。", flush=True)
