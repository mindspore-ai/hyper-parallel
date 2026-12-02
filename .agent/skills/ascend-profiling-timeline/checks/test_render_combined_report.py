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
"""Regression tests for shared task evidence and explicit window scope."""
import base64
from contextlib import closing
import csv
import gzip
import importlib.util
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


class TestProfilingEvidence(unittest.TestCase):
    """Validate real CSV/SQLite inputs through parsers and generated HTML."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load sibling scripts in their normal dependency order."""
        cls.scripts = Path(__file__).resolve().parents[1] / "scripts"
        restore = patch.dict(sys.modules)
        restore.start()
        cls.addClassCleanup(restore.stop)
        modules = []
        for name in ("render_interactive_timeline", "render_layer_svg", "render_combined_report"):
            spec = importlib.util.spec_from_file_location(name, cls.scripts / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            modules.append(module)
        cls.rit = modules[0]
        cls.rls = modules[1]
        cls.combined = modules[2]

    def setUp(self) -> None:
        """Keep synthetic profiler evidence separate from repository files."""
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)

    def _db(self, task_comm=True, dedicated=False) -> Path:
        path = self.root / "profile.db"
        with closing(sqlite3.connect(path)) as con:
            with con:
                con.executescript("""
                    CREATE TABLE STRING_IDS(id INTEGER, value TEXT);
                    INSERT INTO STRING_IDS VALUES (1,'MatMul'),(2,'gemm'),(3,'AI_CORE'),
                      (4,'hcom_allReduce'),(5,'reduce'),(6,'COMMUNICATION');
                    CREATE TABLE COMPUTE_TASK_INFO(globalTaskId, opType, name, taskType, blockNum);
                    INSERT INTO COMPUTE_TASK_INFO VALUES (1,1,2,3,16);
                    CREATE TABLE TASK(startNs, endNs, globalTaskId, streamId);
                    INSERT INTO TASK VALUES (0,200000,1,1);
                """)
                if task_comm:
                    con.executescript("""
                        INSERT INTO COMPUTE_TASK_INFO VALUES (2,4,5,6,1);
                        INSERT INTO TASK VALUES (100000,300000,2,2);
                    """)
                if dedicated:
                    con.executescript("""
                        CREATE TABLE COMMUNICATION_OP(opType, opName, startNs, endNs);
                        INSERT INTO COMMUNICATION_OP VALUES (4,5,150000,400000);
                    """)
        return path

    def _report(self, source: Path) -> str:
        output = self.root / "report.html"
        proc = subprocess.run([sys.executable, str(self.scripts / "render_combined_report.py"),
                               str(source), str(output), "--scope", "synthetic fixture"],
                              text=True, capture_output=True, check=False, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return output.read_text()

    def test_task_communication_survives_missing_optional_table(self) -> None:
        """Fallback retains observed communication and its overlap with compute."""
        path = self.combined.export_sqlite_db(self._db(), self.root / "csv") / "kernel_details.csv"
        ops = self.rls.load_ops(path)
        stats = self.rls.window_breakdown(ops)
        data, (coverage, _, _) = self.rit.read_timeline(path, ops)
        self.assertEqual(stats["comm_count"], 1)
        self.assertEqual(stats["ov_us"], 100)
        self.assertEqual(coverage, [100, 100, 100, 0])
        self.assertTrue(data["comm_available"])

    def test_dedicated_table_takes_precedence_without_double_counting(self) -> None:
        """Dedicated operation intervals replace underlying communication tasks."""
        path = self.combined.export_sqlite_db(self._db(dedicated=True), self.root / "csv") / "kernel_details.csv"
        ops = self.rls.load_ops(path)
        comm = [op for op in ops if op["cat"] == "comm"]
        self.assertEqual(len(comm), 1)
        self.assertEqual((comm[0]["start"], comm[0]["dur"]), (150, 250))

    def test_no_communication_evidence_is_unavailable(self) -> None:
        """Neither output format can turn missing communication evidence into zero."""
        db = self._db(task_comm=False)
        path = self.combined.export_sqlite_db(db, self.root / "csv") / "kernel_details.csv"
        data, (coverage, _, _) = self.rit.read_timeline(path)
        stats = self.rls.window_breakdown(self.rls.load_ops(path))
        self.assertFalse(data["comm_available"])
        self.assertEqual(coverage, [None] * 4)
        self.assertIsNone(stats["pure_comm_pct"])
        self.assertIsNone(stats["overlap_pct"])
        html = self._report(db)
        self.assertIn("通信证据不可用", html)
        self.assertNotIn("通信掩盖率 <b>0.0%", html)
        output = self.root / "svg.html"
        proc = subprocess.run([sys.executable, str(self.scripts / "render_layer_svg.py"),
                               "--input", str(path), "--output", str(output)],
                              text=True, capture_output=True, check=False, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        standalone = output.read_text()
        self.assertIn("全采样窗口（前向层定位失败）", standalone)
        self.assertIn("通信证据不可用", standalone)

    def test_renamed_op_summary_feeds_all_views_once(self) -> None:
        """Filename and invalid durations cannot cause different task populations."""
        path = self.root / "renamed.csv"
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Task Start Time(us)", "Task Duration(us)", "OP Type", "Op Name", "Task Type"])
            writer.writerows([[0, 200, "MatMul", "a", "AI_CORE"],
                              [100, 200, "HCCL", "b", "COMMUNICATION"],
                              [300, 0, "Zero", "c", "AI_CORE"],
                              [400, -1, "Negative", "d", "AI_CORE"],
                              ["nan", 3, "NaN", "e", "AI_CORE"]])
        ops = self.rls.load_ops(path, False)
        with patch.object(self.rit, "load_ops", side_effect=AssertionError("CSV must not be read twice")):
            data, _ = self.rit.read_timeline(path, ops)
        self.assertEqual(len(ops), 2)
        self.assertEqual(len(data["tasks"]), 2)
        html = self._report(path)
        payload = re.search(r'<script id="payload"[^>]*>(.*?)</script>', html, re.S).group(1)
        rendered = json.loads(gzip.decompress(base64.b64decode(payload)))
        self.assertEqual(len(rendered["tasks"]), 2)
        self.assertIn("全采样窗口（前向层定位失败）", html)
        self.assertIn("全采样窗口（反向层定位失败）", html)
        self.assertNotIn("典型前向层", html)
        self.assertNotIn("典型反向层", html)

    def test_anchor_selection_reports_scope(self) -> None:
        """Missing or insufficient anchors are distinct from inferred layer windows."""
        ops = [{"start": i * 50000, "end": i * 50000 + 100, "type": "Anchor"} for i in range(5)]
        for selected, expected in ((ops[:1], "full_sample"), (ops, "anchor_window")):
            with self.subTest(expected=expected):
                start, end, window, status = self.rls.pick_layer_window(selected, "Anchor", False, 1)
                self.assertEqual(status["status"], expected)
                self.assertGreater(end, start)
                self.assertTrue(window)
