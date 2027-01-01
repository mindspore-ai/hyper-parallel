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
"""Coarse TorchNPU affinity repair without accelerator dependencies."""

import os
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from hyper_parallel.core.host_affinity import NativeCpuAffinityRepair
from hyper_parallel.core.host_affinity import thread_affinity_repair as repair
from hyper_parallel.core.host_affinity.rank_cpu_affinity_planner import AffinityPlan
from hyper_parallel.core.host_affinity.linux_worker_threads import Task
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.callbacks.cpu_affinity_callback import CpuAffinityCallback


class RepairTest(unittest.TestCase):
    """Model a native domain with intentional bindings and escaped threads."""

    def setUp(self) -> None:
        """Prepare isolated CPU affinity fixtures for each test."""
        self.pid = os.getpid()
        self.tasks = {tid: Task(self.pid, tid, 1, name) for tid, name in (
            (self.pid, "python"), (21, "acl_thread"), (22, "RT_RECYCLE_0"), (23, "swap"),
            (24, "python"), (25, "MSVP_sample"), (26, "custom"))}
        self.masks = {self.pid: {4, 5, 6}, 21: {4, 5, 6}, 22: set(range(12)), 23: {5, 7},
                      24: {6}, 25: set(range(12)), 26: {10, 11}}
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(repair, "_POOL_MASKS", {}))
        stack.enter_context(patch.object(Task, "read", side_effect=lambda pid, tid: self.tasks[tid]))
        stack.enter_context(patch.object(os, "cpu_count", return_value=12))
        stack.enter_context(patch.object(os, "listdir", side_effect=lambda path: list(self.tasks)))
        stack.enter_context(patch.object(repair, "worker_tasks", side_effect=lambda pid: set(self.tasks.values())))
        stack.enter_context(patch.object(os, "sched_getaffinity", side_effect=self.masks.__getitem__))
        self.bind = stack.enter_context(patch.object(os, "sched_setaffinity", side_effect=self.masks.__setitem__))
        self.controller = NativeCpuAffinityRepair(self.pid)

    @patch.dict(os.environ, {"HP_AFFINITY_CONF": "cpu"}, clear=True)
    def test_initial_assignment_repair_and_restore(self):
        """Feature: Host affinity.
        Description: Create a wide worker after placement.
        Expectation: Repair without sampling and restore on exit.
        """
        self.masks[self.pid] = set(range(12))
        self.masks[21] = set(range(12))
        original = self.masks.copy()
        groups = (frozenset({4, 5}), frozenset({6}))
        plan = AffinityPlan(0, 0, 0, frozenset({4, 5, 6}), groups, frozenset(range(8)))
        controller = NativeCpuAffinityRepair(self.pid, numa=True)
        self.addCleanup(controller.close)
        controller.apply_plan(plan)
        self.assertEqual(repair.local_plan(), plan)
        self.assertEqual(self.masks[self.pid], plan.cpus)
        self.assertEqual(self.masks[25], original[25])
        self.assertEqual(self.masks[26], original[26])
        self.assertEqual(self.masks[23], {5})
        self.tasks[27] = Task(self.pid, 27, 1, "late_swap")
        self.masks[27] = set(range(12))
        callback = CpuAffinityCallback(SimpleNamespace(mesh=None, _cpu_session=controller), mode="exclusive")
        callback.on_train_begin(None)
        with patch.object(Task, "sample", side_effect=AssertionError("No activity sampling")):
            callback.on_step_end(None)
            for tid in (self.pid, 21, 27):
                self.assertEqual(self.masks[tid], plan.cpus)
            self.assertEqual(self.masks[23], {5})
            self.assertEqual(self.masks[26], {10, 11})
        callback.close()
        self.assertIsNone(repair.local_plan())
        self.assertEqual(self.masks, {**original, 27: set(range(12))})

    def test_optimizer_keeps_rank_mask(self):
        """Feature: Host affinity.
        Description: Run optimizer updates with and without CPU offload.
        Expectation: Keep the same rank mask through all updates.
        """
        session = self.controller
        cpus = frozenset({4, 5})
        session.apply_plan(AffinityPlan(0, 0, 0, cpus, (cpus,), None, frozenset(range(12))))
        self.addCleanup(session.close)
        self.bind.reset_mock()
        seen = []

        def _observe():
            seen.append(self.masks[self.pid])

        config = SimpleNamespace(fsdp_config=SimpleNamespace(enable_offload=False),
                                 optimizer=SimpleNamespace(swap=SimpleNamespace(enabled=True)))
        trainer = SimpleNamespace(mesh=None, config=config, _cpu_session=session,
                                  optimizer=SimpleNamespace(step=_observe, zero_grad=_observe),
                                  model_integration=SimpleNamespace(after_optimizer=_observe),
                                  lr_scheduler=SimpleNamespace(step=_observe))
        trainer.cpu_affinity_callback = CpuAffinityCallback(trainer, mode="repair_l3")
        BaseTrainer.step_optimizers_and_schedulers(trainer)
        self.assertEqual(seen, [{4, 5}] * 4)
        self.bind.assert_not_called()
        for swap in (True, False):
            seen.clear()
            config.optimizer.swap.enabled = swap
            config.fsdp_config.enable_offload = True
            BaseTrainer.step_optimizers_and_schedulers(trainer)
            self.assertEqual(seen, [cpus] * 4)
            self.bind.assert_not_called()

    def test_partial_initial_assignment_rolls_back(self):
        """Feature: Host affinity.
        Description: Fail a write during initialization.
        Expectation: Restore earlier assignments.
        """
        self.masks[self.pid] = set(range(12))
        original = self.masks.copy()
        plan = AffinityPlan(0, 0, 0, frozenset({4, 5}), (frozenset({4, 5}),), None)

        def _apply(tid, cpus):
            if tid == 22:
                raise PermissionError()
            self.masks[tid] = cpus

        self.bind.side_effect = _apply
        with self.assertRaises(PermissionError):
            self.controller.apply_plan(plan)
        self.assertEqual(self.masks, original)
        self.assertIsNone(repair.local_plan())

    @patch.dict(os.environ, CPU_AFFINITY_CONF="1", HP_CPU_AFFINITY="repair_numa")
    @patch.object(repair, "discover_nodes", return_value={
        2: frozenset({0, 4, 5, 6, 7}), 8: frozenset({1, 2, 3, 8, 9, 10, 11})
    })
    def test_numa_callback_and_initializer(self, nodes):
        trainer = SimpleNamespace(mesh=None, profiler_callback=SimpleNamespace(profiler=None))
        callback = CpuAffinityCallback(trainer, mode="repair_numa")
        self.masks[26] = {0, 7, 10}
        original = self.masks.copy()
        now = 0
        run = {22: 0, 23: 0, 26: 0}
        with patch.object(Task, "sample", lambda task: (run[task.tid], 0)), patch.object(
            repair.time, "monotonic_ns", side_effect=lambda: now
        ):
            callback.on_train_begin(None)
            callback.on_step_end(None)
            self.bind.assert_not_called()
            now += 1_000_000_000
            run[22] += 10_000_000
            callback.on_step_end(None)
            self.assertEqual(self.masks, {**original, 22: {4, 5, 6}})
            now += 1_000_000_000
            run[26] += 20_000_000
            callback.on_step_end(None)
            self.assertEqual(self.masks, {**original, 22: {4, 5, 6}})
        nodes.assert_called_once()
        callback.on_train_end(None)
        self.assertEqual(self.masks, original)
        self.masks[0] = set(range(12))
        with patch("threading.get_native_id", return_value=42):
            self.assertTrue(repair.bind_worker_thread())
            self.assertEqual(self.masks[0], {4, 5, 6})

    @patch.object(repair, "discover_nodes")
    def test_numa_requires_topology_single_node_and_cpu_time(self, nodes):
        controller = NativeCpuAffinityRepair(self.pid, numa=True)
        self.addCleanup(controller.close)
        nodes.side_effect = [FileNotFoundError(), ValueError(), {0: frozenset(range(6)), 1: frozenset(range(6, 12))}]
        for _ in range(3):
            controller.step()
            self.assertFalse(controller.domain)
        nodes.side_effect = None
        nodes.return_value = {0: frozenset(range(8)), 1: frozenset(range(8, 12))}
        with patch.object(Task, "sample", side_effect=PermissionError()):
            controller.step()
            controller.step()
        self.assertEqual(controller.domain, {4, 5, 6})
        self.bind.assert_not_called()

    @patch.dict(os.environ, CPU_AFFINITY_CONF="1", HP_CPU_AFFINITY="repair_l3")
    @patch.object(repair, "discover_nodes", return_value={0: frozenset(range(10)), 1: frozenset({10, 11})})
    @patch.object(repair, "ranked_l3_domains", return_value=(
        frozenset({4, 5, 8, 9}), frozenset({0, 1, 6, 7}), frozenset({2, 3})
    ))
    def test_l3_distributes_active_threads_and_caches_rank(self, select, nodes):
        controller = NativeCpuAffinityRepair(self.pid, l3=True)
        self.addCleanup(controller.close)
        self.masks[26] = {4, 6, 7}
        self.masks[27] = {6, 7}
        self.tasks[27] = Task(self.pid, 27, 1, "other")
        original = self.masks.copy()
        now = 0
        run = {self.pid: 0, 21: 0, 22: 0, 23: 0, 26: 0, 27: 0}
        with patch.object(Task, "sample", lambda task: (run[task.tid], 0)), patch.object(
            repair.time, "monotonic_ns", side_effect=lambda: now
        ):
            controller.step()
            self.bind.assert_not_called()
            now += 1_000_000_000
            for tid in (self.pid, 22, 26):
                run[tid] += 20_000_000
            controller.step()
            expected = {**original, self.pid: {4, 5}, 22: {6}, 26: {4}}
            self.assertEqual(self.masks, expected)
            # Main and ACL no longer agree. A new worker still uses the cached topology.
            with patch("threading.get_native_id", return_value=42):
                self.masks[0] = {4, 5, 6}
                self.assertTrue(repair.bind_worker_thread())
                self.assertEqual(self.masks.pop(0), {4, 5})
                self.masks[42] = {4, 5}
            now += 1_000_000_000
            run[21] += 20_000_000
            run[23] += 20_000_000
            controller.step()
            self.masks.pop(42)
            self.assertEqual(self.masks, {**expected, 21: {6}, 23: {5}})
            repair._POOL_MASKS.clear()
        select.assert_called_once_with(nodes.return_value[0], frozenset({4, 5, 6}))
        controller.close()
        self.assertEqual(self.masks, original)
        with patch("threading.get_native_id", return_value=42):
            self.masks[0] = {5, 6}
            self.assertTrue(repair.bind_worker_thread())
            self.assertEqual(self.masks[0], {5})
            self.assertEqual(select.call_count, 2)

    @patch.object(repair, "discover_nodes", return_value={0: frozenset(range(144, 192))})
    @patch.object(repair, "ranked_l3_domains", return_value=(
        frozenset(range(160, 168)), frozenset(range(152, 160)), frozenset(range(144, 152))
    ))
    @patch.object(NativeCpuAffinityRepair, "_active", return_value=True)
    def test_l3_weighted_split_and_replacement(self, _active, _groups, _nodes):
        rank = set(range(156, 168))
        small, large = set(range(156, 160)), set(range(160, 168))
        self.masks = {tid: rank.copy() for tid in self.tasks}
        self.masks[22] = set(range(192))
        with patch.object(os, "cpu_count", return_value=192), patch.object(
            os, "sched_getaffinity", side_effect=self.masks.__getitem__
        ), patch.object(os, "sched_setaffinity", side_effect=self.masks.__setitem__) as bind:
            controller = NativeCpuAffinityRepair(self.pid, l3=True)
            controller.step()
            self.assertEqual(self.masks[self.pid], large)
            self.assertEqual(self.masks[21], small)
            self.assertEqual(list(self.masks.values()).count(large), 4)
            self.assertEqual(list(self.masks.values()).count(small), 2)
            self.assertEqual(self.masks[25], rank)
            controller.step()
            self.assertEqual(bind.call_count, 6)
            del self.tasks[21], self.masks[21]
            self.tasks[27] = Task(self.pid, 27, 1, "late_swap")
            self.masks[27] = rank.copy()
            controller.step()
            self.assertEqual(self.masks[27], small)
            controller.close()
            self.assertEqual(self.masks[22], set(range(192)))
            self.assertEqual(self.masks[27], rank)

    @patch.dict(os.environ, CPU_AFFINITY_CONF="1", HP_CPU_AFFINITY="repair_l3")
    @patch.object(repair, "discover_nodes", return_value={0: frozenset(range(10))})
    @patch.object(repair, "ranked_l3_domains", return_value=(frozenset(range(6)), frozenset(range(6, 10))))
    def test_l3_pool_initializers_share_capacity_without_trainer(self, _groups, _nodes):
        rank = {4, 5, 6, 7}
        self.masks[self.pid] = self.masks[21] = rank
        for tid in range(30, 34):
            self.masks[0] = rank.copy()
            with patch("threading.get_native_id", return_value=tid):
                self.assertTrue(repair.bind_worker_thread())
            self.masks[tid] = self.masks.pop(0)
        self.assertEqual([self.masks[tid] for tid in range(30, 34)], [{4, 5}, {6, 7}] * 2)

    @patch.object(repair, "discover_nodes", return_value={0: frozenset(range(8)), 1: frozenset(range(8, 12))})
    def test_l3_fallback_and_ambiguous_rank(self, nodes):
        with self.assertRaises(ValueError):
            NativeCpuAffinityRepair(self.pid, l3=True, numa=True)
        controller = NativeCpuAffinityRepair(self.pid, l3=True)
        for error in (FileNotFoundError(), ValueError()):
            with patch.object(repair, "ranked_l3_domains", side_effect=error), self.assertLogs(repair.__name__):
                self.assertEqual(controller.inspect_domain(), {4, 5, 6})
        nodes.return_value = {0: frozenset(range(6)), 1: frozenset(range(6, 12))}
        with patch.object(repair, "ranked_l3_domains") as select:
            controller.step()
            select.assert_not_called()
        self.assertFalse(controller.domain)
        self.bind.assert_not_called()

    def test_active_repair_matches_arbitrary_names_and_checks_tid_reuse(self):
        controller = NativeCpuAffinityRepair(self.pid, active_only=True)
        now = 0
        run = {22: 0, 23: 0}
        with patch.object(Task, "sample", lambda task: (run[task.tid], 0)), patch.object(
            repair.time, "monotonic_ns", side_effect=lambda: now
        ):
            controller.step()
            self.bind.assert_not_called()
            now += 1_000_000_000
            run.update({22: 500_000, 23: 10_000_000})
            controller.step()
            self.assertEqual(self.masks[22], set(range(12)))
            self.assertEqual(self.masks[23], {5})
            self.tasks[22] = Task(self.pid, 22, 99, "custom")
            run[22] += 50_000_000
            now += 1_000_000_000
            controller.step()
            self.assertEqual(self.masks[22], set(range(12)))
            run[22] += 50_000_000
            now += 1_000_000_000
            controller.step()
            self.assertEqual(self.masks[22], {4, 5, 6})
        controller.close()
        self.assertEqual(self.masks[23], {5, 7})

    @patch.object(Task, "sample", side_effect=PermissionError())
    @patch("pathlib.Path.exists", return_value=True)
    def test_no_schedstat(self, _exists, _sample):
        controller = NativeCpuAffinityRepair(self.pid, active_only=True)
        controller.step()
        self.assertEqual(self.masks[22], {4, 5, 6})
        self.assertEqual(self.masks[23], {5})
        controller.close()

    @patch.dict(os.environ, CPU_AFFINITY_CONF="1")
    @patch("threading.get_native_id", return_value=42)
    def test_thread_initializer(self, native_id):
        self.masks[0] = set(range(12))
        self.assertTrue(repair.bind_worker_thread())
        self.assertEqual(self.masks[0], {4, 5, 6})
        self.masks[0] = {4}
        self.assertTrue(repair.bind_worker_thread())
        self.masks[0] = {9}
        self.assertFalse(repair.bind_worker_thread())
        self.masks[0] = set(range(12))
        native_id.return_value = self.pid
        self.assertFalse(repair.bind_worker_thread())
        self.bind.assert_called_once_with(0, {4, 5, 6})

    def test_wait_for_runtime_to_narrow_worker(self):
        for tid in (self.pid, 21):
            self.masks[tid] = set(range(12))
        self.controller.step()
        self.assertFalse(self.controller.domain)
        for tid in (self.pid, 21):
            self.masks[tid] = {4, 5, 6}
        self.assertEqual(self.controller.inspect_domain(), {4, 5, 6})
        self.bind.assert_not_called()
        self.controller.step()
        self.assertEqual(self.masks[22], {4, 5, 6})

    def test_only_narrow_escaped_threads(self):
        original = self.masks.copy()
        self.controller.step()
        self.assertEqual(self.masks, {**original, 22: {4, 5, 6}, 23: {5}})
        self.controller.step()
        self.assertEqual(self.bind.call_count, 2)
        self.controller.close()
        self.controller.close()
        self.assertEqual(self.masks, original)

    def test_late_binding_new_thread_and_drift(self):
        self.masks[21] = {4}
        self.controller.step()
        self.bind.assert_not_called()
        self.masks[21] = {4, 5, 6}
        self.controller.step()
        self.masks[22] = {4, 5, 7}
        self.tasks[27] = Task(self.pid, 27, 2, "late_swap")
        self.masks[27] = {5, 6, 7}
        self.controller.step()
        self.assertEqual(self.masks[22], {4, 5})
        self.assertEqual(self.masks[27], {5, 6})
        self.controller.close()
        self.assertEqual(self.masks[22], {4, 5, 7})
        self.assertEqual(self.masks[27], {5, 6, 7})

    def test_preserve_new_owner_and_reused_tid(self):
        self.controller.step()
        self.masks[22] = {6}
        self.tasks[23] = Task(self.pid, 23, 99, "swap")
        self.controller.close()
        self.assertEqual(self.masks[22], {6})
        self.assertEqual(self.masks[23], {5})

    def test_permission_failure_rolls_back(self):
        """Feature: Host affinity.
        Description: Deny a runtime affinity write.
        Expectation: Roll back the controlled masks.
        """
        def _apply(tid, mask):
            if self.bind.call_count == 2:
                raise PermissionError()
            self.masks[tid] = mask

        original = self.masks.copy()
        self.bind.side_effect = _apply
        self.controller.step()
        self.controller.step()
        self.assertEqual(self.masks, original)
        self.assertEqual(self.bind.call_count, 3)

    @patch.dict(os.environ, {"CPU_AFFINITY_CONF": "1", "HP_AFFINITY_CONF": "cpu"}, clear=True)
    def test_lazy_acl_thread_snapshot(self):
        """Feature: Host affinity.
        Description: Create the ACL worker after Trainer startup.
        Expectation: Verify the budget once at the first step.
        """
        callback = CpuAffinityCallback(SimpleNamespace(mesh=None))
        self.addCleanup(callback.close)
        acl = self.tasks.pop(21)
        with patch.object(repair, "peer_masks", return_value=None) as exchange, patch.object(
            repair, "discover_nodes", return_value={0: frozenset(range(12))}
        ):
            callback.on_train_begin(None)
            exchange.assert_not_called()
            self.tasks[21] = acl
            callback.on_step_end(None)
            callback.on_step_end(None)
            exchange.assert_called_once_with(os.environ, frozenset({4, 5, 6}), "native")
            self.assertEqual(self.masks[22], {4, 5, 6})

    @patch.dict(os.environ, {"CPU_AFFINITY_CONF": "1", "HP_AFFINITY_CONF": "cpu:exclusive"}, clear=True)
    def test_native_repairs_after_one_time_verification(self):
        """Feature: Host affinity.
        Description: Widen a thread mask after the first native step.
        Expectation: Verify the rank once and repair subsequent drift.
        """
        callback = CpuAffinityCallback(SimpleNamespace(mesh=None), mode="exclusive")
        self.addCleanup(callback.close)
        with patch.object(repair, "peer_masks", return_value=None) as exchange, patch.object(
            repair, "discover_nodes", return_value={0: frozenset(range(12))}
        ):
            callback.on_train_begin(None)
            callback.on_step_end(None)
            self.assertEqual(self.masks[22], {4, 5, 6})
            self.masks[22] = set(range(12))
            callback.on_step_end(None)
            exchange.assert_called_once()
            self.assertEqual(self.masks[22], {4, 5, 6})
            self.assertEqual(callback._placement.domain, {4, 5, 6})

    def test_callback_requires_coarse_binding(self):
        trainer = SimpleNamespace(mesh=None, profiler_callback=SimpleNamespace(profiler=None))
        callback = CpuAffinityCallback(trainer, mode="repair")
        for value in ("", "0", "2", "2,force:1", "10"):
            with patch.dict(os.environ, CPU_AFFINITY_CONF=value):
                callback.on_train_begin(None)
                callback.on_step_end(None)
                self.bind.assert_not_called()
        with patch.dict(os.environ, CPU_AFFINITY_CONF="1,npu_affine:1"):
            callback.on_train_begin(None)
            callback.on_step_end(None)
            self.assertEqual(self.masks[22], {4, 5, 6})
            callback.on_train_end(None)
            self.assertEqual(self.masks[22], set(range(12)))
