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
"""Worker startup, rank plan handoff and pinned pool growth."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from hyper_parallel.core.activation_memory.pinned_memory_pool import PinnedMemoryPool
from hyper_parallel.core.host_affinity import cpu_affinity_initialization as initialization
from hyper_parallel.core.host_affinity import host_memory_affinity as memory
from hyper_parallel.core.host_affinity import torchrun_affinity_worker as worker
from hyper_parallel.core.host_affinity.rank_cpu_affinity_planner import AffinityPlan


@unittest.skipUnless(hasattr(os, "sched_getaffinity"), "Linux CPU affinity required")
class TestTorchrunAffinityWorker(unittest.TestCase):
    """Exercise the same exec boundary used by torchrun without importing it."""

    def setUp(self):
        """Isolate worker configuration from the test runner."""
        env = {"LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "1", "HP_AFFINITY_CONF": "cpu"}
        context = patch.dict(os.environ, env, clear=True)
        context.start()
        self.addCleanup(context.stop)

    @unittest.skipUnless(shutil.which("taskset"), "taskset required")
    def test_module_startup(self):
        """Feature: Early CPU affinity.
        Description: Execute the wrapper with torchrun module arguments.
        Expectation: The training module sees the taskset mask and original arguments.
        """
        cpu = min(os.sched_getaffinity(0))
        wrapper = Path(worker.__file__).resolve()
        env = dict(os.environ, HP_CPU_AFFINITY_MAP=json.dumps({"0": str(cpu)}),
                   PYTHON_EXEC=str(wrapper), HP_WORKER_PYTHON=sys.executable,
                   PATH=os.pathsep.join([str(Path(sys.executable).parent), os.defpath]))
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "probe.py").write_text(
                'import os, sys, json\n'
                'assert "PYTHON_EXEC" not in os.environ and "torch" not in sys.modules\n'
                'assert json.loads(os.environ["_HP_LAUNCH_AFFINITY"])["pid"] == os.getpid()\n'
                'print(json.dumps([sorted(os.sched_getaffinity(0)), sys.argv[1:]]))\n', encoding="utf-8")
            output = subprocess.check_output([str(wrapper), "-u", "-m", "probe", "a b", "--flag"],
                                             cwd=directory, env=env, text=True, timeout=30)
        self.assertEqual(json.loads(output), [[cpu], ["a b", "--flag"]])

    def test_defer_native_and_memory_only(self):
        """Feature: Worker startup.
        Description: Configure memory only or a native CPU policy.
        Expectation: Neither changes the process CPU mask.
        """
        with patch.object(worker.subprocess, "run") as run:
            for conf, native in (("memory", "0"), ("cpu", "1,npu_affine:1"), ("", "0")):
                os.environ.update(HP_AFFINITY_CONF=conf, CPU_AFFINITY_CONF=native)
                worker.bind_before_exec()
            run.assert_not_called()

    def test_trainer_reuses_plan(self):
        """Feature: Rank budget handoff.
        Description: Simulate successful taskset and a host missing the executable.
        Expectation: Both workers initialize from the original plan without another peer exchange.
        """
        cpus = frozenset({1, 2})
        plan = AffinityPlan(0, 0, 0, cpus, (cpus,), frozenset(range(8)))
        for failure in (None, FileNotFoundError()):
            with patch.object(worker, "plan_worker", return_value=plan), patch.object(
                worker.subprocess, "run", side_effect=failure
            ), patch.object(os, "sched_getaffinity", return_value=cpus), patch.object(
                initialization, "plan_worker"
            ) as replan, patch.object(initialization, "NativeCpuAffinityRepair") as controller:
                worker.bind_before_exec()
                initialization.initialize_affinity("exclusive")
                replan.assert_not_called()
                applied = controller.return_value.apply_plan.call_args.args[0]
                self.assertEqual(applied.cpus, cpus)
                self.assertEqual(applied.device_domain, plan.device_domain)

    def test_ignore_inherited_plan(self):
        """Feature: Rank budget handoff.
        Description: Simulate a child PID inheriting the worker environment.
        Expectation: Only the original PID can reuse the launch plan.
        """
        cpus = frozenset({1})
        initialization.record_launch_plan("exclusive", AffinityPlan(0, 0, 0, cpus, (cpus,), cpus))
        with patch.object(os, "getpid", return_value=-1):
            self.assertIsNone(initialization._launch_plan("exclusive"))

    def test_pool_only_binds_on_growth(self):
        """Feature: Pinned pool locality.
        Description: Acquire a fresh block and then recycle it under a cross-node mask.
        Expectation: Only the initial allocation narrows and restores affinity.
        """
        os.environ["HP_AFFINITY_CONF"] = "memory"
        pool = PinnedMemoryPool(max_host_bytes=4096)
        original = {0, 1, 2, 3}
        current = original.copy()
        empty = torch.empty

        def allocate(size, **kwargs):
            self.assertEqual(current, {2, 3})
            self.assertTrue(kwargs.pop("pin_memory"))
            return empty(size, **kwargs)

        def bind(tid, cpus):
            self.assertEqual(tid, 0)
            current.clear()
            current.update(cpus)

        with patch.object(memory, "_allocation_cpus", return_value={2, 3}) as target, patch.object(
            os, "sched_getaffinity", side_effect=lambda _tid: current.copy()
        ), patch.object(os, "sched_setaffinity", side_effect=bind) as change, patch.object(
            torch, "empty", side_effect=allocate
        ):
            block = pool.acquire(1024)
            pool.release(block)
            pool.release(pool.acquire(512))
            self.assertEqual(current, original)
            self.assertEqual(change.call_count, 2)
            target.assert_called_once()
