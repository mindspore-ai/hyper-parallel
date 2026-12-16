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
"""Local-only regression tests. No model traffic or real CLI installation."""

from types import SimpleNamespace
import hashlib
import asyncio
import json
import os
from pathlib import Path
import tempfile
import shutil
import unittest
from unittest.mock import patch

from agent_setup import install, private_bin, resolve_codex
from analysis_evidence import Evidence, source_lines
from analysis_report import digest as report_digest, selection_evidence
from serve_analysis import report_work_dir
from local_agents import LocalAgents, NativeClient


class CheckAgent(unittest.TestCase):
    """Exercise local evidence and client isolation rules."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.skill = self.root / "SKILL.md"
        self.skill.write_text("[example](references/example.md)\n" + "段落\n" * 4200, encoding="utf-8")
        linked = self.root / "references"
        linked.mkdir()
        (linked / "example.md").write_text("compare first", encoding="utf-8")
        index = {
            str(number): {
                "rank": rank,
                "step": "4",
                "event_id": str(number),
                "name": "test",
                "kind": "compute",
                "start_us": start,
                "end_us": end,
            }
            for number, (rank, start, end) in enumerate([(0, 2, 12), (0, 5, 18), (1, 5, 9)])
        }
        self.evidence = Evidence("", {"events": list(index.values())}, index, None, {"example": self.skill})

    def test_local_models(self):
        """Test local models."""
        agents = LocalAgents()
        agents.catalog = {"claude": {"small": [], "large": ["high"]}, "codex": {"other": ["low"]}}
        selected = {"agent": "claude", "model": "large", "effort": "high"}
        self.assertEqual(agents.validate(selected), selected)
        for changes in ({"agent": "codex"}, {"model": "small"}, {"effort": "fake"}, {"binary": "x"}):
            with self.assertRaises(ValueError):
                agents.validate({**selected, **changes})
        client = NativeClient("claude", selected, {})
        args = client.command(None)
        self.assertEqual(args[args.index("--effort") + 1], "high")
        self.assertEqual(args[args.index("--tools") + 1], "")
        self.assertEqual(args[args.index("--model") + 1], "large")

    def test_claude_result(self):
        """Test claude result."""
        session = "00000000-0000-4000-8000-000000000001"
        client = NativeClient("claude", {"agent": "claude", "model": "", "effort": ""}, {})

        async def exercise():
            output = asyncio.StreamReader()
            output.feed_data(json.dumps({"type": "result", "result": "ok", "session_id": session}).encode())
            output.feed_eof()

            proc = SimpleNamespace(stdout=output, wait=lambda: asyncio.sleep(0, result=0))
            return await client.read_reply(proc, session, lambda _: None)

        self.assertEqual(asyncio.run(exercise()), {"session": session, "text": "ok"})

    def test_report_work_dir(self):
        """Test report work dir."""
        html = self.root / "report.html"
        workflow = self.root / "workflow.json"
        outer = self.root / "多卡 采集"
        single = outer / "rank0"
        single.mkdir(parents=True)
        metadata = {"html": str(html), "input": {"requested_path": str(outer), "profiling": str(single)}}
        workflow.write_text(json.dumps(metadata), encoding="utf-8")
        self.assertEqual(report_work_dir(html), str(outer.resolve()))
        self.assertEqual(report_work_dir(self.root / "other.html"), "")
        metadata["work_dir"] = str(single)
        workflow.write_text(json.dumps(metadata), encoding="utf-8")
        self.assertEqual(report_work_dir(html), str(single.resolve()))
        metadata["work_dir"] = str(self.root / "missing")
        workflow.write_text(json.dumps(metadata), encoding="utf-8")
        self.assertEqual(report_work_dir(html), "")

    def test_local_selection(self):
        """Test local selection."""
        html = '<script type="application/json" id="pp-schedule-data">fixture</script>'
        scope = {
            "report": report_digest("fixture"),
            "step": "4",
            "lanes": [[0, "compute"]],
            "start": 4,
            "end": 8,
            "count": 2,
            "refs": ["0"],
        }
        event = {"event_id": "0", "rank": 0, "step": 4, "kind": "compute", "start_us": 2, "end_us": 12}
        with patch("analysis_report.decode_report", return_value={"events": [event]}):
            result = selection_evidence(html, "证据范围: " + json.dumps(scope))
            self.assertEqual(result[0]["events"], [event])
            self.assertTrue(result[0]["truncated"])
            for change in ({"report": "other"}, {"lanes": [[1, "compute"]]}, {"start": 12, "end": 16}):
                with self.assertRaises(ValueError):
                    selection_evidence(html, "证据范围: " + json.dumps({**scope, **change}))
            with self.assertRaises(ValueError):
                selection_evidence(html, "没有选区")

    def test_compare(self):
        """Test compare."""
        query = {"query": "compare", "step": 4, "start": 4, "end": 14, "ranks": [0, 1, 2]}
        result = self.evidence.lookup(query)
        self.assertEqual([row["busy_us"] for row in result["rows"]], [10, 4, None])
        self.assertFalse(result["complete"])
        for invalid in ([], [0, 0], [-1], [True], list(range(33))):
            with self.assertRaises(ValueError):
                self.evidence.lookup(dict(query, ranks=invalid))
        scope = {"step": "4", "start": 4, "end": 14, "lanes": [[0, "compute"], [1, "compute"]]}
        packet = self.evidence.initial({"messages": ["why"], "scopes": [scope]})
        self.assertTrue(packet["comparison"]["complete"])

    def test_explicit_skill(self):
        """Test explicit skill."""
        result = self.evidence.initial({"messages": ["/skill example check"], "scopes": []})
        self.assertEqual(result["next_offset"], 12000)
        self.assertNotIn(
            "skill_name", self.evidence.initial({"messages": ["/skill example", "next"], "scopes": []})
        )
        self.assertTrue(
            self.evidence.lookup({"query": "skill", "offset": 12000}, "example")["requested_skill"]
        )
        query = {"query": "skill", "file": "references/example.md"}
        self.assertEqual(self.evidence.lookup(query, "example")["requested_skill"], "compare first")
        with self.assertRaises(ValueError):
            self.evidence.lookup(query)
        with self.assertRaises(ValueError):
            self.evidence.lookup(dict(query, file="../example.md"), "example")
        self.skill.write_text("[other](references/other.md)", encoding="utf-8")
        (self.root / "references/other.md").symlink_to(self.skill)
        with self.assertRaises(ValueError):
            self.evidence.lookup(dict(query, file="references/other.md"), "example")

    def test_source(self):
        (self.root / "test.py").write_text(
            "def forward():\n    pass\n" + "forward()\n" * 7, encoding="utf-8"
        )
        self.assertIn("unavailable", source_lines(None, "forward"))
        self.assertEqual(len(source_lines(self.root, "forward", "definition")["matches"]), 1)
        page = source_lines(self.root, "forward", "call")
        self.assertEqual(len(page["matches"]), 5)
        self.assertEqual(len(source_lines(self.root, "forward", "call", page["next_offset"])["matches"]), 2)

    def test_install(self):
        """Test install."""
        source = self.root / "fixture"
        source.write_bytes(b"not executable test data")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        with (
            patch.dict(os.environ, {"HOME": str(self.root), "PATH": ""}),
            patch("agent_setup.compatible") as check,
        ):
            for consent, expected in [(False, digest), (True, "0" * 64)]:
                with self.assertRaises(ValueError):
                    install(source, expected, consent)
            check.assert_not_called()
            check.return_value = False
            with self.assertRaises(ValueError):
                install(source, digest, True)
            self.assertFalse(private_bin().exists())
            check.return_value = True
            install(source, digest, True)
            self.assertEqual(resolve_codex(), str(private_bin()))
            self.assertEqual(private_bin().stat().st_mode & 0o777, 0o700)
            with self.assertRaises(ValueError):
                install(source, digest, True)


if __name__ == "__main__":
    unittest.main()
