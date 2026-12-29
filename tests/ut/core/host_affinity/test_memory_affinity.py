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
"""Host allocation affinity tests with synthetic NUMA domains."""

import os
import unittest
from contextlib import ExitStack
from unittest.mock import call, patch

from hyper_parallel.core.host_affinity import host_memory_affinity as memory
from hyper_parallel.core.host_affinity.rank_cpu_affinity_planner import AffinityPlan


class MemoryAffinityTest(unittest.TestCase):
    """Verify the policy is scoped to the allocation thread."""

    def setUp(self) -> None:
        """Prepare isolated CPU affinity fixtures for each test."""
        memory._allocation_cpus.cache_clear()
        self.addCleanup(memory._allocation_cpus.cache_clear)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ, {
            "HP_MEMORY_AFFINITY": "local", "LOCAL_RANK": "1", "LOCAL_WORLD_SIZE": "2",
            "ASCEND_RT_VISIBLE_DEVICES": "1,0", "HP_CPU_AFFINITY_MAP": '{"0":"4-7","1":"0-3"}',
            "CPU_AFFINITY_CONF": "1", "HP_CPU_AFFINITY_RESERVED": "7",
        }, clear=True))
        stack.enter_context(patch.object(memory, "discover_nodes")).return_value = {
            0: frozenset(range(4)), 1: frozenset(range(4, 8)),
        }
        self.status = stack.enter_context(patch.object(memory.Path, "read_text", return_value="Mems_allowed_list: 0-1"))
        self.current = stack.enter_context(patch.object(os, "sched_getaffinity", return_value={0, 4, 6, 7}))
        self.change = stack.enter_context(patch.object(os, "sched_setaffinity"))

    @patch.dict(os.environ, HP_AFFINITY_CONF="cpu:manual,memory", CPU_AFFINITY_CONF="0")
    @patch.object(memory, "local_plan")
    def test_manual_uses_device_target_without_escaping_budget(self, plan):
        """Feature: Host affinity.
        Description: Choose an allocation target disjoint from a manual pool.
        Expectation: Keep the caller mask and warn once.
        """
        cpus = frozenset({0, 1})
        plan.return_value = AffinityPlan(1, -1, 0, cpus, (cpus,), None)
        self.current.return_value = set(cpus)
        memory._warn_disjoint.cache_clear()
        self.addCleanup(memory._warn_disjoint.cache_clear)
        self.assertEqual(memory._allocation_cpus(os.getpid()), {4, 5, 6})
        with self.assertLogs(memory.__name__, "WARNING") as logs:
            for _ in range(2):
                with memory.host_memory_affinity_scope():
                    self.change.assert_not_called()
        self.assertEqual(len(logs.output), 1)
        self.assertIn("does not intersect", logs.output[0])

    @patch.object(memory, "resolve_domains")
    @patch.object(memory, "local_plan")
    def test_share_only_verified_domains(self, plan, resolve):
        cpus = frozenset({4, 5})
        plan.return_value = AffinityPlan(1, 0, 1, cpus, (cpus,), frozenset(range(4, 8)))
        self.assertEqual(memory._allocation_cpus(os.getpid()), {4, 5, 6})
        memory._allocation_cpus.cache_clear()
        plan.return_value = AffinityPlan(1, 0, 1, cpus, (cpus,), None)
        with self.assertLogs(memory.__name__, "WARNING"):
            self.assertFalse(memory._allocation_cpus(os.getpid()))
        resolve.assert_not_called()

    @patch.dict(os.environ, HP_AFFINITY_CONF="cpu,memory", CPU_AFFINITY_CONF="2")
    def test_allocation_before_trainer_with_incompatible_cpu_mode(self):
        del os.environ["HP_MEMORY_AFFINITY"]
        self.current.side_effect = [{0, 4, 6, 7}, {4, 6}]
        with memory.host_memory_affinity_scope():
            self.change.assert_called_once_with(0, {4, 6})
        self.assertEqual(self.change.call_args_list, [call(0, {4, 6}), call(0, {0, 4, 6, 7})])

    @patch.dict(os.environ, HP_AFFINITY_CONF="cpu")
    def test_cpu_only_overrides_legacy_memory(self):
        with memory.host_memory_affinity_scope():
            self.current.assert_not_called()
            self.status.assert_not_called()

    @patch.dict(os.environ, HP_AFFINITY_CONF="memory,typo")
    def test_malformed_configuration_before_allocation(self):
        with self.assertRaisesRegex(ValueError, "typo"):
            memory.host_memory_affinity_scope()
        self.current.assert_not_called()

    def test_preserve_new_binding(self):
        self.current.side_effect = [{0, 4, 6, 7}, {4}]
        with self.assertLogs(memory.__name__, level="WARNING"), memory.host_memory_affinity_scope():
            self.change.assert_called_once_with(0, {4, 6})
        self.change.assert_called_once_with(0, {4, 6})

    def test_restore_after_failure(self):
        self.current.side_effect = [{0, 4, 6, 7}, {4, 6}]
        with self.assertRaisesRegex(RuntimeError, "allocation failed"):
            with memory.host_memory_affinity_scope():
                self.change.assert_called_once_with(0, {4, 6})
                raise RuntimeError("allocation failed")
        self.assertEqual(self.change.call_args_list, [call(0, {4, 6}), call(0, {0, 4, 6, 7})])

    def test_already_local_or_disjoint(self):
        for allowed in ({4}, {0, 2}):
            self.current.return_value = allowed
            with memory.host_memory_affinity_scope():
                self.change.assert_not_called()
        self.status.assert_called_once()

    def test_forbidden_memory(self):
        self.status.return_value = "Mems_allowed_list: 0"
        with memory.host_memory_affinity_scope():
            self.change.assert_not_called()

    def test_ambiguous_domain(self):
        os.environ["HP_CPU_AFFINITY_MAP"] = '{"0":"0-7","1":"0-3"}'
        with memory.host_memory_affinity_scope():
            self.change.assert_not_called()

    def test_disabled(self):
        del os.environ["HP_MEMORY_AFFINITY"]
        with memory.host_memory_affinity_scope():
            self.current.assert_not_called()
            self.status.assert_not_called()

    def test_denied(self):
        self.change.side_effect = PermissionError()
        with memory.host_memory_affinity_scope():
            self.change.assert_called_once_with(0, {4, 6})
