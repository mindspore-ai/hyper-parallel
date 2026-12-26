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
"""Synthetic regressions for offline publication and review routing."""

from decimal import Decimal
import hashlib
import os
import sys
from importlib import import_module
import base64
from contextlib import redirect_stdout
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from assemble_report import assemble, SECTIONS, unpack_checked
from launch_offline import main as launch
from offline_checks import micro_checks, verify_existing


class OfflineTests(unittest.TestCase):
    """Exercise offline report generation and integrity checks."""

    def test_resource_limits(self):
        """Verify resource limits."""
        budget = import_module("worker_budget")

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "trace.json"
            source.write_text("[]")
            probe = {"ranks": [{"trace": str(source)}] * 12}
            with (
                patch.object(budget, "resources", return_value=(24, 80 * budget.GIB)),
                patch.object(budget, "capacity", return_value={"idle": 18, "io": 16}),
                patch.dict(os.environ, {"OFFICE_FEATURE_09_ADAPTIVE": "1"}),
            ):
                self.assertEqual(budget.choose(probe)["workers"], 12)
                self.assertEqual(budget.choose(probe, 2)["workers"], 2)
                with patch.object(budget, "resources", return_value=(24, budget.GIB)):
                    self.assertEqual(budget.choose(probe)["limits"]["memory"], 0)
                os.environ["OFFICE_FEATURE_09_ADAPTIVE"] = "0"
                self.assertEqual(budget.choose(probe)["workers"], 8)

    def test_index_and_shard(self):
        """Verify shard and index integrity."""

        with patch.object(
            sys, "path", [str(Path(__file__).parent / "features/parallel/script"), *sys.path]
        ):
            node = import_module("timeline_streams").Node
            trackindex = import_module("timeline_streams").TrackIndex
            evidence_part = import_module("timeline_streams").evidence_part
            iter_json_bytes = import_module("fast_json").iter_json_bytes

            nodes = [node(0, "1", "2", 0, 100, "outer", "cpu_op")]
            nodes.extend(
                node(index, "1", "2", Decimal("1.0001"), 3, "inner", "cpu_op", {"connection_id": index})
                for index in (1, 2)
            )
            tree = trackindex(nodes)
            self.assertEqual([node.ordinal for node in tree.contains(2, 3)], [0, 1, 2])
            self.assertIsNone(tree.point(2)[0])
            self.assertEqual(tree.point(2, 2)[0].ordinal, 2)
            self.assertEqual(tree.point(Decimal("1.00001"))[0].ordinal, 0)
            values = {str(index): [{"name": "a", "points": [index]}] for index in range(5000)}
            self.assertEqual(json.loads(b"".join(iter_json_bytes(values))), values)
            with tempfile.TemporaryDirectory() as folder:
                target = Path(folder) / "evidence_5.gz"
                packed = gzip.compress(b"{}")
                target.write_bytes(packed)
                data = {"evidence_sha256": hashlib.sha256(packed).hexdigest()}
                self.assertEqual(evidence_part(target, 5, data), packed)
                target.write_bytes(packed[:10])
                with self.assertRaises(ValueError):
                    evidence_part(target, 5, data)

    def test_first_run_and_render(self):
        """Exercise first analysis and cached rendering."""
        analyze = import_module("run_analysis").main

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input" / "kernel_details.csv"
            source.parent.mkdir()
            source.write_text(
                "Name,Type,Accelerator Core,Start Time(us),Duration(us),Device_id\n"
                "add,Add,AI_CORE,100,1.2,0\n",
                encoding="utf-8",
            )
            out = root / "output"
            args = ["--features", "operator", "--output-dir", str(out)]
            for mode, expected in [(["--profiling", str(source)], 1), (["--render-only"], 0)]:
                with redirect_stdout(io.StringIO()) as capture:
                    self.assertEqual(analyze(args + mode), 0)
                self.assertEqual(capture.getvalue().count("ai_choice_reminder"), expected)
                checked = verify_existing(out)
                self.assertNotIn("communication", checked)
                self.assertEqual(
                    checked, json.loads((out / "offline_checks.json").read_text(encoding="utf-8"))
                )

    def test_operator_only(self):
        """Verify an operator-only report."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, html = root / "section.html", root / "report.html"
            start, end = SECTIONS["operator"]

            def build(raw):
                data = base64.b64encode(gzip.compress(raw)).decode("ascii")
                source.write_text(
                    f'{start}<script type="application/octet-stream" class="op-payload">{data}</script>{end}'
                )
                return assemble({"operator": source}, html)

            assembly = build(b"[]")
            workflow = {
                "assembly": assembly,
                "features": [{"key": "operator", "returncode": 0, "status": "complete"}],
            }
            (root / "workflow.json").write_text(json.dumps(workflow))
            result = verify_existing(root)
            self.assertEqual(result["status"], "complete")
            self.assertNotIn("communication", result)
            self.assertEqual(result["integrity"]["operator_gzip_blocks"], 1)
            with self.assertRaisesRegex(ValueError, "网口"):
                build(b'[{"source":"node_123_20260101230000_ascend_pt"}]')
            self.assertEqual(verify_existing(root), result)
            html.write_bytes(html.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "整页"):
                verify_existing(root)

    def test_digest(self):
        part = {"data": base64.b64encode(gzip.compress(b"{}")), "sha256": "0" * 64, "uncompressed_bytes": 2}
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            unpack_checked(part)

    def test_boundaries(self):
        """Verify microbatch boundaries against transfer evidence."""
        region = {
            "rank": 3,
            "step": "1",
            "display_start_us": "2.01",
            "display_end_us": "4",
            "receive_event_ids": ["recv"],
            "display_event_ids": ["first", "last"],
            "display_evidence": "bounded_compute",
        }
        timeline = {"compute_regions": [region, {"displayable": False}]}
        event = {"event_id": "recv", "rank": 3, "step": "1", "end_us": "2.01"}
        pipeline = {"events": [event]}
        self.assertEqual(micro_checks(timeline, pipeline)["hidden"], 1)
        event["end_us"] = "2.011"
        with self.assertRaisesRegex(ValueError, "收发边界"):
            micro_checks(timeline, pipeline)
        event["rank"] = 4
        with self.assertRaisesRegex(ValueError, "同卡"):
            micro_checks(timeline, pipeline)

    def test_launcher(self):
        """Check the offline launcher contract."""
        with tempfile.TemporaryDirectory() as folder, patch("run_analysis.main", return_value=0) as analyze:
            args = [
                "--framework",
                "xy-train",
                "--launch-script",
                "run.sh",
                "--training-source",
                "model.py",
                "--training-source",
                "train.py",
            ]
            self.assertEqual(launch([folder, "--output-dir", folder, *args]), 0)
            self.assertEqual(analyze.call_args.args[0][6:], args)


if __name__ == "__main__":
    unittest.main()
