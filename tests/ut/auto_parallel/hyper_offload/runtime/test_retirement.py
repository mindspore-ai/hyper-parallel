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
"""Validate pressure-driven source retirement without accelerator execution."""

import gc
import unittest
import weakref
from unittest.mock import Mock, patch

import torch

from hyper_parallel.auto_parallel.hyper_offload.runtime.retirement import PendingDeviceCopies


class TestPendingDeviceCopies(unittest.TestCase):
    """In-flight sources use modeled headroom instead of unconditional fences."""

    def setUp(self):
        self.pool = PendingDeviceCopies()
        self.device = torch.device("cpu")
        self.stream = Mock()
        stream_patch = patch.object(torch.accelerator, "current_stream", return_value=self.stream)
        stream_patch.start()
        self.addCleanup(stream_patch.stop)

    @staticmethod
    def source(size):
        value = torch.empty(size, dtype=torch.uint8)
        event = Mock()
        event.query.return_value = False
        return value, event

    def test_source_lifetime_until_completion_without_wait_in_headroom(self):
        """Retain an unfinished copy source and release it after completion without fencing."""
        value, event = self.source(40)
        reference = weakref.ref(value)
        self.pool.reserve(self.device, 50, 100, value, event)
        del value
        gc.collect()
        self.assertIsNotNone(reference())
        event.wait.assert_not_called()
        self.assertEqual(self.pool.pending_bytes(self.device), 40)

        event.query.return_value = True
        self.pool.reserve(self.device, 90, 100)
        gc.collect()
        self.assertIsNone(reference())
        event.wait.assert_not_called()
        self.assertEqual(self.pool.pending_bytes(self.device), 0)

    def test_pressure_waits_only_for_bytes_needed(self):
        """Fence only the oldest copies required to satisfy the modeled memory ceiling."""
        first, first_event = self.source(30)
        second, second_event = self.source(40)
        self.pool.reserve(self.device, 20, 100, first, first_event)
        self.pool.reserve(self.device, 20, 100, second, second_event)
        first_event.wait.assert_not_called()
        second_event.wait.assert_not_called()

        self.pool.reserve(self.device, 50, 100)

        first_event.wait.assert_called_once_with(self.stream)
        second_event.wait.assert_not_called()
        self.assertEqual(self.pool.pending_bytes(self.device), 40)
        first_event.synchronize.assert_not_called()

    def test_next_graph_pressure_accounts_for_existing_pending_bytes(self):
        value, event = self.source(40)
        self.pool.reserve(self.device, 20, 100, value, event)

        self.pool.reserve(self.device, 70, 80)

        event.wait.assert_called_once_with(self.stream)
        self.assertEqual(self.pool.pending_bytes(self.device), 0)

    def test_pending_cohort_ceiling_resets_after_completion(self):
        """Reset the pending-copy ceiling when the preceding cohort has completed."""
        value, event = self.source(40)
        self.pool.reserve(self.device, 20, 100, value, event)
        self.pool.reserve(self.device, 30, 40)
        event.wait.assert_not_called()

        event.query.return_value = True
        other, other_event = self.source(30)
        self.pool.reserve(self.device, 20, 40, other, other_event)

        other_event.wait.assert_called_once_with(self.stream)
        self.assertEqual(self.pool.pending_bytes(self.device), 0)

    def test_completed_source_finalizers_run_outside_queue_lock(self):
        """Release completed sources outside the queue lock so finalizers can acquire it."""
        value, event = self.source(40)
        lock_available = []

        def finalize():
            with self.pool._lock:
                lock_available.append(True)

        weakref.finalize(value, finalize)
        self.pool.reserve(self.device, 10, 100, value, event)
        del value
        event.query.return_value = True

        self.pool.reserve(self.device, 10, 100)
        gc.collect()

        self.assertEqual(lock_available, [True])

    def test_no_headroom_preserves_required_fence(self):
        value, event = self.source(40)

        self.pool.reserve(self.device, 100, 100, value, event)

        event.wait.assert_called_once_with(self.stream)
        self.assertEqual(self.pool.pending_bytes(self.device), 0)

    def test_increasing_memory_pressure_moves_fence_without_node_counts(self):
        """Trigger fences from byte pressure independently of intervening node counts."""
        for pressure in (61, 80, 100):
            with self.subTest(pressure=pressure):
                pool = PendingDeviceCopies()
                value, event = self.source(40)
                pool.reserve(self.device, 0, 100, value, event)
                for resident in range(0, 61, 10):
                    pool.reserve(self.device, resident, 100)
                event.wait.assert_not_called()
                pool.reserve(self.device, pressure, 100)
                event.wait.assert_called_once_with(self.stream)

    def test_invalid_working_set_and_unpaired_source_are_rejected(self):
        for resident, budget in ((-1, 100), (101, 100)):
            with self.subTest(resident=resident, budget=budget):
                with self.assertRaisesRegex(ValueError, "modeled ceiling"):
                    self.pool.reserve(self.device, resident, budget)
        value, event = self.source(40)
        with self.assertRaisesRegex(ValueError, "provided together"):
            self.pool.reserve(self.device, 0, 100, value)
        with self.assertRaisesRegex(ValueError, "provided together"):
            self.pool.reserve(self.device, 0, 100, event=event)
