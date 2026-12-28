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
"""Exercise actual controller subprocesses with temporary CPU-only contract fixtures."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / ".agent/skills/mfu-riser/scripts"
with mock.patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import evolution
    import mfu_riser as riser
    import rsi_replay
    from riser_contract import series_transition


ADAPTER = """
import hashlib
import json
import os
from pathlib import Path
import sys

stage = sys.argv[1]
ctx = json.loads(Path(os.environ["RISER_CONTEXT"]).read_text())
root = Path(os.environ["RISER_TRIAL_DIR"])
opts = json.loads(Path("fixture.json").read_text())
work = ctx["config"]["workload"]
token = {"trial_token": ctx["trial_token"], "source_digest": ctx["source_digest"]}


def receipt(name, content):
    data = json.dumps(content).encode()
    (root / name).write_bytes(data)
    return {"evidence": name, "sha256": hashlib.sha256(data).hexdigest()}


if stage == opts.get("fail"):
    sys.exit(3)
if stage == "benchmark" and "screen" in opts:
    receipt("screen.json", {**token, **opts["screen"]})
if stage != "validate":
    sys.exit(0)
profile = {"trace": {"steps": 2, "context": {"Stage": 1}}, "checks": [{"passed": True}],
           "provenance": {"schedule": {"warmup": 1}}}
receipt("profile.json", {"schema": "mfu-riser-state/v1", "valid": True, "measurement_binding": token,
                         "profiling": [profile], "operators": [{"status": "PASS", "hotspots": ["op"]}]})
level = ctx["config"].get("performance_policy", {}).get("validation_level", "acceptance")
keys = ["real_weights", "all_ranks_complete", "finite_loss_grad", "input_equivalence", "timing_boundary",
        "model_semantics", "implementation_correctness", "numerical_equivalence", "candidate_active",
        "fusion_active", "fallback_correct"]
checks = {key: dict(passed=key != opts.get("reject"), **receipt(key, key)) for key in keys}
start, end = work["window"]
samples = [{"step": i, "time_s": 100 / opts["mfu"], "model_tokens": 1, "model_flops": 1e12,
            "mfu_percent": opts["mfu"]} for i in range(start, end + 1)]
audit = [dict(step=row["step"], model_tokens=1, components={"compute": 1e12}) for row in samples]
checks["independent_flops"] = dict(passed=True, **receipt("audit", dict(token, steps=audit,
    model_config_sha256=work.get("model_config_sha256"), convention=work["flops_convention"])))
receipt("measurement.json", dict(token, schema="mfu-riser-measurement/v1", workload=work, validation_level=level,
        runtime=[dict(rank=0, source_digest=ctx["source_digest"], steps_completed=work["train_steps"])],
        profiler_during_benchmark=False, checks=checks, samples=samples, profile_state="profile.json",
        memory_peak=dict(scope="max_over_all_ranks", bytes=opts["peak"], **receipt("memory", opts["peak"]))))
"""


class TestMfuRiser(unittest.TestCase):
    """Use real adapter launches and receipts, not simulated device performance claims."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name).resolve()
        self.root = self.base / "run"
        self.workspace = self.base / "workspace"
        self.workspace.mkdir()
        self.adapter = self.workspace / "adapter.py"
        self.adapter.write_text(ADAPTER)
        self.registry = self.workspace / riser.LEARNING.REGISTRY
        self.registry.parent.mkdir(parents=True)
        self.registry.write_text(json.dumps({"lessons": {"prefetch": {"revision": 3}}}))
        self.config = {
            "schema": "mfu-riser/v1", "max_trials": 10, "max_seconds": 300, "command_timeout_seconds": 10,
            "performance_policy": {"validation_level": "acceptance", "flops_accounting": {"method": "architecture_aware"}},
            "workload": {"model": "fixture", "model_config_sha256": "a" * 64, "weights_id": "fixed",
                         "dataset_id": "fixed", "optimizer": "sgd", "precision": "fp32", "routing": "native",
                         "world_size": 1, "nodes": ["local"], "global_batch_size": 1, "peak_tflops_per_device": 1,
                         "train_steps": 22, "window": [3, 22], "flops_convention": "fixed", "timing_scope": "step"},
            "target_mfu_percent": 25, "noise_fraction": 0.02, "validator_files": [str(self.adapter)],
            "commands": {step: [sys.executable, "-S", str(self.adapter), step]
                         for step in ("precheck", "benchmark", "profile", "validate", "cleanup")},
            "evolution": {"max_device_seconds": 300, "trial_device_seconds": 20, "archive_size": 3, "confirmations": 2}
        }

    def trial(self, name, mfu, peak=100, kind="candidate", extras=None, **opts):
        """Launch one synthetic adapter, keeping validation inputs distinct from source."""
        if not self.root.exists():
            riser.initialize(self.root, self.config)
        (self.workspace / "model.py").write_text(name)
        (self.workspace / "fixture.json").write_text(json.dumps(dict(mfu=mfu, peak=peak, **opts)))
        plan = {"kind": kind, "parent": riser.status(self.root)["best"], "source_paths": ["model.py"],
                "workspace": str(self.workspace), "actions": [] if name == "initial" else [name],
                "operator_scope": "communication", "observation": "stall", "mechanism": "prefetch",
                "expected_effect": "less waiting", "falsifier": "same wait", "compatibility": "fixed",
                "evidence": [str(self.adapter)], "knowledge": [str(self.registry)], **(extras or {})}
        return riser.run_trial(self.root, plan)

    def test_explore_then_confirm(self):
        """A slower low-memory trial can seed a winner but never moves the reference."""
        baseline = self.trial("initial", 20, kind="baseline")
        branch = self.trial("memory", 19, 50, extras={"lesson_ids": ["prefetch"]})
        state = riser.status(self.root)
        self.assertEqual(state["best"], baseline["id"])
        self.assertEqual(state["archive"][0]["id"], branch["id"])
        self.assertEqual(state["lesson_usage"]["prefetch@3"]["kept"], 0)
        staged = self.base / "snapshot"
        restored = rsi_replay.restore_branch(self.root, branch["id"], staged)
        self.assertEqual((staged / "model.py").read_text(), "memory")
        with self.assertRaisesRegex(ValueError, "already exists"):
            rsi_replay.restore_branch(self.root, branch["id"], staged)
        link = {k: restored[k] for k in ("explore_from", "explore_digest")}
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            self.trial("wrong", 26, extras={**link, "explore_digest": "wrong"})
        bad = self.trial("incorrect", 40, extras=link, reject="numerical_equivalence")
        self.assertEqual(bad["decision"], "crash")
        self.assertGreater(bad["charged_device_seconds"], 0)
        self.assertNotIn(bad["id"], [r["id"] for r in riser.status(self.root)["archive"]])
        winner = self.trial("memory+overlap", 26, 80, extras=link)
        self.assertEqual(winner["decision"], "keep")
        self.assertFalse(self.trial("memory+overlap", 26.1, kind="confirm")["target_met"])
        self.assertTrue(self.trial("memory+overlap", 25.9, kind="confirm")["target_met"])
        self.assertEqual(riser.status(self.root)["stop_reason"], "target_confirmed")
        self.assertIn("prefetch@3", riser.report(self.root).read_text())

    def test_unstable_confirmation_stops_retries(self):
        self.trial("initial", 25.1, kind="baseline")
        trial = self.trial("initial", 24.9, kind="confirm")
        self.assertFalse(trial["target_met"])
        self.assertEqual(riser.status(self.root)["next_action"], "replan_after_failed_confirmation")
        with self.assertRaisesRegex(ValueError, "already failed"):
            self.trial("initial", 25.1, kind="confirm")

    def test_outlier_is_quarantined(self):
        original = self.trial("initial", 20, kind="baseline")
        self.trial("lucky", 32)
        check = self.trial("lucky", 23, kind="confirm")
        self.assertEqual(check["restored_reference"], original["id"])
        self.assertEqual(riser.status(self.root)["best"], original["id"])
        with self.assertRaisesRegex(ValueError, "changed source"):
            self.trial("lucky", 32)
        self.assertEqual(self.trial("steady", 26)["decision"], "keep")

    def test_concurrent_reservations(self):
        self.config["evolution"]["max_device_seconds"] = 35
        state = riser.initialize(self.root, self.config)

        def attempt(index):
            try:
                evolution.reserve(state, {"config": self.config, "trial_token": str(index)})
                return True
            except ValueError as error:
                self.assertIn("Insufficient", str(error))
                return False

        with ThreadPoolExecutor(max_workers=4) as executor:
            self.assertEqual(sum(executor.map(attempt, range(4))), 1)
        self.assertEqual(riser.status(self.root)["device_seconds"]["reserved"], 20)

    def test_screen_only_exit(self):
        self.config["performance_policy"]["validation_level"] = "screening"
        baseline = self.trial("initial", 20, kind="baseline")
        trial = self.trial("slow", 19, screen={"upper_mfu_percent": 20.1}, extras={"allow_early_stop": True})
        self.assertEqual(trial["decision"], "defer")
        self.assertNotIn("profile", trial["stage_seconds"])
        self.assertIn("cleanup", trial["stage_seconds"])
        self.assertFalse(riser.status(self.root)["archive"])
        self.assertEqual(riser.status(self.root)["best"], baseline["id"])
        stale = self.trial("stale", 31, screen={"trial_token": "other", "engaged": False})
        self.assertEqual(stale["decision"], "crash")
        self.assertEqual(self.trial("normal", 21, screen={"upper_mfu_percent": 19})["decision"], "keep")

    def test_cleanup_recovery_charges_once(self):
        failed = self.trial("initial", 22, kind="baseline", fail="cleanup")
        self.assertEqual(failed["cleanup"], "FAIL")
        self.assertEqual(riser.status(self.root)["device_seconds"]["reserved"], 20)
        (self.workspace / "fixture.json").write_text("{}")
        result = riser.recover(self.root)
        budget = riser.status(self.root)["device_seconds"]
        self.assertEqual(budget["reserved"], 0)
        self.assertGreaterEqual(budget["spent"], 20)
        self.assertEqual(result["charged_device_seconds"], budget["spent"])
        with self.assertRaises(ValueError):
            riser.recover(self.root)

    def test_budget_and_linked_series(self):
        self.config["performance_policy"]["validation_level"] = "screening"
        self.config["evolution"]["max_device_seconds"] = 35
        self.trial("initial", 22, kind="baseline")
        child = copy.deepcopy(self.config)
        child["performance_policy"]["validation_level"] = "acceptance"
        for field, value in (("noise_fraction", 0.05), ("target_mfu_percent", 18), ("min_measurement_steps", 1)):
            with self.assertRaisesRegex(ValueError, field):
                series_transition(self.config, {**child, field: value})
        linked = self.base / "linked"
        state = riser.initialize(linked, child, self.root)
        context = {"config": child, "trial_token": "sibling"}
        evolution.reserve(state, context)
        self.assertEqual(riser.status(self.root)["next_action"], "wait_for_budget")
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            evolution.reserve(state, {**context, "trial_token": "sibling-2"})
        evolution.settle(state, context, {"stage_seconds": {"run": 18}})
        self.assertEqual(riser.status(self.root)["stop_reason"], "device_budget_exhausted")

    def test_matched_benchmark(self):
        paths = [self.root, self.base / "other"]
        for path in paths:
            self.root = path
            self.trial("initial", 20, kind="baseline")
        self.trial("new", 26)
        for _ in range(2):
            self.trial("new", 26, kind="confirm")
        rows = rsi_replay.compare(paths)
        self.assertIsNone(rows[0]["device_seconds_to_target"])
        with self.assertRaisesRegex(ValueError, "Finish both"):
            rsi_replay.review_methods([{"task": "one", "reference": str(paths[0]), "challenger": str(paths[1])}])
        self.assertGreater(rows[1]["device_seconds_to_target"], 0)
        self.assertEqual(rows[1]["attempts"], 4)
        trial = self.root / "trials" / riser.status(self.root)["best"] / "result.json"
        trial.write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            rsi_replay.compare(paths)

    def test_legacy_compatibility(self):
        del self.config["evolution"]
        del self.config["performance_policy"]
        self.assertEqual(self.trial("initial", 25, kind="baseline")["decision"], "baseline")
        self.assertNotIn("archive", riser.status(self.root))
        self.assertTrue(self.trial("initial", 25, kind="confirm")["target_met"])

    def test_method_review_preserves_failure_and_cost(self):
        pairs = [{"task": str(i), "reference": str(self.base / f"reference-{i}"),
                  "challenger": str(self.base / f"challenger-{i}")} for i in range(4)]
        reference = {"status": "target_confirmed", "target_confirmed": True, "device_seconds": 20}
        faster = dict(reference, device_seconds=16)
        failed = dict(reference, status="trial_budget_exhausted", target_confirmed=False)
        with mock.patch.object(rsi_replay, "compare", return_value=[reference, faster]):
            review = rsi_replay.review_methods(pairs)
            self.assertAlmostEqual(review["median_paired_cost_ratio"], 0.8)
            self.assertEqual(review["recommendation"], "test_on_holdout")
        with mock.patch.object(rsi_replay, "compare",
                               side_effect=[[reference, faster]] * 3 + [[reference, failed]]):
            review = rsi_replay.review_methods(pairs)
            self.assertEqual(review["both_pass"], 3)
            self.assertEqual(review["reference_only_pass"], 1)
            self.assertEqual(review["recommendation"], "investigate_regressions")

    def test_replay_hidden_work(self):
        events = [{"id": "compute", "seconds": 4, "after": []},
                  {"id": "comm", "seconds": 6, "after": []},
                  {"id": "join", "seconds": 1, "after": ["compute", "comm"]}]
        reference = {"id": "test", "source_digest": "source", "metrics": {"mean_step_seconds": 7, "mfu_percent": 20}}
        batch = {"events": events, "parent": "test", "source_digest": "source", "proposals": [
            {"name": "hidden", "speedups": {"compute": 2}, "device_seconds": 1},
            {"name": "costly", "speedups": {"comm": 3}, "device_seconds": 200},
            {"name": "cheap", "speedups": {"comm": 2}, "device_seconds": 100}]}
        ranking = rsi_replay.rank_proposals(batch, reference, self.config)
        self.assertEqual([x["name"] for x in ranking], ["cheap", "costly", "hidden"])
        self.assertAlmostEqual(ranking[0]["projected_seconds_saved"], 2)
        self.assertEqual(ranking[2]["projected_seconds_saved"], 0)
        with self.assertRaisesRegex(ValueError, "Stale"):
            rsi_replay.rank_proposals(dict(batch, parent="old"), reference, self.config)
        with self.assertRaisesRegex(ValueError, "predecessor"):
            rsi_replay.makespan(events[::-1], {})

    def test_registry_paths(self):
        lessons = json.loads((ROOT / riser.LEARNING.REGISTRY).read_text())["lessons"]
        for key, lesson in lessons.items():
            for name in lesson["files"]:
                self.assertTrue((ROOT / name).is_file(), f"Missing reference: {key} -> {name}")

    def test_english_and_chinese_retrieval(self):
        folder = self.workspace / ".agent/skills"
        folder.mkdir()
        (folder / "case.md").write_text("通信等待 超节点 AllReduce")
        hits = riser.LEARNING.related(self.workspace, riser.LEARNING.inventory(self.workspace),
                                      {"keywords": ["通信等待", "超节点"]})
        self.assertEqual(hits[0]["score"], 1)
        self.assertEqual(hits[0]["path"], ".agent/skills/case.md")


if __name__ == "__main__":
    unittest.main()
