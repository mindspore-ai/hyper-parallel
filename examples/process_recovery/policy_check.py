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
"""CPU checks for B77 fault decisions and the collective optimizer guard."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import fault_fixture
from fault_policy import classify, Policy, report, victims
import training_guard


class PolicyTest(unittest.TestCase):
    """Exercise original evidence, no retries on deterministic errors and one otherwise."""

    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        env = patch.dict(os.environ, RUN=str(self.root), WORLD_SIZE="2", HP_FAULT_RANK="0", HP_FAULT_STEP="2")
        env.start()
        self.addCleanup(env.stop)
        self.base = SimpleNamespace(device="cpu", global_rank=0, state=SimpleNamespace(global_step=1),
                                    recovery=SimpleNamespace(), prepare_optimizer_step=lambda: (3.0, 1.0))
        trainer = SimpleNamespace(base=self.base, on_step_begin=lambda: None)
        training_guard.install(trainer, fault_fixture.inject)

    def test_classify(self):
        self.assertEqual(classify(RuntimeError("NPU out of memory. Tried to allocate")), "npu_oom")
        self.assertEqual(classify(RuntimeError("HCCL timeout")), "unknown")
        self.assertEqual(classify(FloatingPointError()), "nonfinite")
        self.assertEqual(classify(MemoryError()), "host_oom")

    def test_pin_failure_requires_host_context(self):
        self.assertEqual(classify(RuntimeError("207001")), "unknown")
        error = RuntimeError("Activation host allocation failed: bytes=40, pinned=True, 207001")
        self.base.recovery.failure_observer(error)
        self.assertFalse(Policy(self.root).decide(True))
        self.assertEqual(json.loads((self.root / "decision.json").read_text())["reason"], "host_pin_failure")

    @patch.dict(os.environ, HP_FAULT_RANK="1", HP_FAULT_STEP="5")
    def test_custom_target(self):
        (self.root / "scenario").write_text("nan\n")
        self.assertEqual(fault_fixture.inject(0, 5, 3.0), 3.0)
        self.assertEqual(fault_fixture.inject(1, 2, 3.0), 3.0)
        self.assertNotEqual(fault_fixture.inject(1, 5, 3.0), 3.0)
        self.assertEqual(json.loads((self.root / "injection.json").read_text())["rank"], 1)

    def test_host(self):
        (self.root / "scenario").write_text("host_oom")
        with self.assertRaises(MemoryError) as caught:
            self.base.prepare_optimizer_step()
        self.base.recovery.failure_observer(caught.exception)
        self.assertFalse(Policy(self.root).decide(True))
        self.assertEqual(json.loads((self.root / "decision.json").read_text())["reason"], "host_oom")

    @patch("training_guard.dist.all_reduce")
    def test_nan(self, reduce):
        (self.root / "scenario").write_text("nan")
        with self.assertRaises(FloatingPointError):
            self.base.prepare_optimizer_step()
        reduce.assert_called_once()
        self.assertFalse(Policy(self.root).decide())
        self.assertFalse((self.root / "retry.json").exists())

    @patch("training_guard.dist.all_reduce")
    def test_peer(self, reduce):
        (self.root / "scenario").write_text("process")
        self.assertEqual(self.base.prepare_optimizer_step(), (3.0, 1.0))
        reduce.side_effect = lambda flag, op: flag.fill_(1)
        with self.assertRaises(FloatingPointError):
            self.base.prepare_optimizer_step()

    def test_once(self):
        self.assertTrue(Policy(self.root).decide(True))
        self.assertFalse(Policy(self.root).decide(True))

    def test_late_oom(self):
        report(self.root, 8, 4, "forward", "unknown", "HCCL")
        self.assertTrue(Policy(self.root).decide(True))
        report(self.root, 2, 4, "forward", "npu_oom", "device")
        self.assertFalse(Policy(self.root).decide())

    def test_kernel(self):
        line = "Memory cgroup out of memory: Killed process 34 (python)"
        self.assertEqual(victims(line, {34: 5}), [(5, line)])
        self.assertFalse(victims(line, {43: 5}))


if __name__ == "__main__":
    unittest.main()
