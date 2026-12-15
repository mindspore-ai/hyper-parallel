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
