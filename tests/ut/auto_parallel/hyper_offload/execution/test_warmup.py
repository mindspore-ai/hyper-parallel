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
"""Unit tests for WarmupExecutor."""

from __future__ import annotations

import unittest
import gc
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from hyper_parallel.auto_parallel.hyper_offload.execution.warmup import WarmupExecutor
from hyper_parallel.auto_parallel.hyper_offload.execution.warmup.tracker import ActivationTracker
from hyper_parallel.auto_parallel.hyper_offload.ir.trace import ActivationTrace
from hyper_parallel.auto_parallel.hyper_offload.runtime.residency import PhysicalBuffer


class _FakeResidencyManager:
    """Recording fake for WarmupExecutor tests.

    Tracks device-resident sizes in a dict and records ``copy_d2h`` /
    ``release_device`` calls so that tests can verify eviction behaviour
    without needing accelerator hardware.
    """

    def __init__(self) -> None:
        self._resident: dict[int, int] = {}
        self.calls: list[str] = []

    @property
    def resident_bytes(self) -> int:
        return sum(self._resident.values())

    def device_resident_size(self, sid: int) -> int | None:
        return self._resident.get(sid)

    def copy_d2h(self, sid: int) -> None:
        self.calls.append(f"copy_d2h({sid})")

    def release_device(self, sid: int) -> None:
        self.calls.append(f"release_device({sid})")
        self._resident.pop(sid, None)

    def release_host(self, sid: int) -> None:
        """Record host-buffer retirement without allocating pinned memory."""
        self.calls.append(f"release_host({sid})")

    def bind(self, sid: int, tensor: torch.Tensor) -> PhysicalBuffer:
        buf = PhysicalBuffer(device=tensor.device)
        self._resident[sid] = tensor.untyped_storage().size()
        return buf

    def record_access(self, storage_ids: set[int]) -> None:
        """CPU fake has no asynchronous device kernels."""

    def clear_runtime(self) -> None:
        self._resident.clear()
        self.calls.clear()


class TestWarmupExecutor(unittest.TestCase):
    """WarmupExecutor lifecycle and trace recording."""

    def setUp(self) -> None:
        # Patch DeviceTimer so that start/stop are no-ops returning 0.0 ms.
        self._timer_patch = patch(
            "hyper_parallel.auto_parallel.hyper_offload.execution.warmup.executor.DeviceTimer"
        )
        self._mock_timer_cls = self._timer_patch.start()
        self._mock_timer_cls.return_value.start.return_value = None
        self._mock_timer_cls.return_value.stop.return_value = 0.0

        self.manager = _FakeResidencyManager()
        self.executor = WarmupExecutor(
            residency_manager=self.manager,
            memory_limit_bytes=1024 * 1024,  # large enough to avoid eviction
        )

    def tearDown(self) -> None:
        self._timer_patch.stop()

    def test_framework_allocations_evict_managed_storage(self) -> None:
        """Coexisting framework bytes reduce the managed activation budget."""
        self.executor._memory_limit_bytes = 1024  # pylint: disable=protected-access
        self.manager._resident.update({1: 512, 2: 512})  # pylint: disable=protected-access
        self.executor._sid_produced_at_op.update({1: 0, 2: 1})  # pylint: disable=protected-access
        self.executor.record_framework_allocation(100)
        self.executor.record_framework_allocation(60)
        self.assertEqual(self.executor._framework_allocation_bytes, 160)  # pylint: disable=protected-access
        self.assertLessEqual(self.manager.resident_bytes + 160, 1024)
        self.assertEqual(self.manager.calls, ["copy_d2h(1)", "release_device(1)"])

    def test_framework_storage_lifetime_and_alias_accounting(self) -> None:
        """Aliases count once and the last surviving view keeps its storage live."""
        value = torch.zeros(100, dtype=torch.uint8)
        alias = value.view(10, 10)
        other = torch.zeros(60, dtype=torch.uint8)
        for tensor in (value, alias, other):
            self.executor.record_framework_allocation(
                tensor.untyped_storage().nbytes(), storages=(tensor.untyped_storage(),),
            )
        del tensor
        self.assertEqual(self.executor._live_framework_bytes(), 160)  # pylint: disable=protected-access
        del value
        gc.collect()
        self.assertEqual(self.executor._live_framework_bytes(), 160)  # pylint: disable=protected-access
        del alias
        gc.collect()
        self.assertEqual(self.executor._live_framework_bytes(), 60)  # pylint: disable=protected-access

    def test_framework_budget_warns_and_continues_for_protected_overflow(self) -> None:
        """Framework allocations warn but do not abort when live inputs exceed the target."""
        self.executor._memory_limit_bytes = 1024  # pylint: disable=protected-access
        self.manager._resident[1] = 1024  # pylint: disable=protected-access
        self.executor._sid_produced_at_op[1] = 0  # pylint: disable=protected-access
        self.executor._input_leases[1] = 1  # pylint: disable=protected-access
        with self.assertLogs(
            "hyper_parallel.auto_parallel.hyper_offload.execution.warmup.executor", level="WARNING",
        ) as logs:
            self.executor.record_framework_allocation(100)
        self.assertIn("framework_bytes=100", logs.output[0])
        self.assertEqual(self.manager.resident_bytes, 1024)

    def test_initial_state(self) -> None:
        self.assertEqual(self.executor.op_idx, -1)
        self.assertEqual(len(self.executor._ops), 0)  # pylint: disable=protected-access
        self.assertEqual(len(self.executor._guide), 0)  # pylint: disable=protected-access

    def test_dead_temporaries_are_reclaimed_before_eviction(self) -> None:
        """Warmup must not consume host capacity for tensors that no longer exist."""
        live = self.executor.make_shadow(1, torch.ones(4))
        dead = self.executor.make_shadow(2, torch.ones(1024))
        del dead
        self.executor._memory_limit_bytes = 16  # pylint: disable=protected-access
        self.executor._enforce_budget({1})  # pylint: disable=protected-access
        self.assertEqual(self.manager.resident_bytes, 16)
        self.assertEqual(self.manager.calls, ["release_device(2)", "release_host(2)"])
        self.assertEqual(live.storage_id, 1)

    def test_dead_retirement_is_claimed_before_reentrant_release(self) -> None:
        """A backend callback must not retire the same dead SID twice."""
        shadow = self.executor.make_shadow(9, torch.ones(4))
        del shadow
        original_release = self.manager.release_device
        reentered = False

        def release_with_reentry(sid):
            nonlocal reentered
            if not reentered:
                reentered = True
                self.executor._enforce_budget(set())  # pylint: disable=protected-access
            original_release(sid)

        with patch.object(self.manager, "release_device", side_effect=release_with_reentry):
            self.executor._enforce_budget(set())  # pylint: disable=protected-access
        self.assertTrue(reentered)
        self.assertEqual(self.manager.calls, ["release_device(9)", "release_host(9)"])
        self.assertNotIn(9, self.executor._alive_shadows)  # pylint: disable=protected-access

    def test_lifecycle_bookkeeping_does_not_dispatch_internal_ops(self) -> None:
        """Internal timing operations must not become nested training trace ops."""
        seen = []

        class ObserveMode(TorchDispatchMode):
            """Observe any operation escaping the lifecycle guard."""

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                seen.append(func)
                return func(*args, **(kwargs or {}))

        def timer_start():
            torch.ones(1)

        def timer_stop():
            torch.zeros(1)
            return 0.0

        self.executor._timer.start.side_effect = timer_start  # pylint: disable=protected-access
        self.executor._timer.stop.side_effect = timer_stop  # pylint: disable=protected-access
        value = torch.ones(2)
        with ObserveMode():
            self.executor.on_op_begin(torch.neg, (value,), {})
            self.executor.on_op_end(value)
        self.assertEqual(seen, [])
        self.assertEqual(len(self.executor._ops), 1)  # pylint: disable=protected-access
        self.assertEqual(self.executor.op_idx, 0)

    def test_raw_input_protects_a_dead_shadow_storage(self) -> None:
        """A raw view in the current operator still protects its tracked storage."""
        shadow = self.executor.make_shadow(3, torch.ones(4))
        del shadow
        self.executor._enforce_budget({3})  # pylint: disable=protected-access
        self.assertEqual(self.manager.calls, [])
        self.assertEqual(self.manager.resident_bytes, 16)

    def test_dispatch_records_trace_op(self) -> None:
        """dispatch should record a TraceOp after execution."""
        def my_func(x):
            return x + 1

        result = self.executor.dispatch(my_func, (torch.tensor(1.0),), {})
        self.assertEqual(result, torch.tensor(2.0))
        self.assertEqual(len(self.executor._ops), 1)  # pylint: disable=protected-access
        self.assertEqual(self.executor._ops[0].name, "my_func")  # pylint: disable=protected-access

    def test_dispatch_records_guide(self) -> None:
        """Each dispatch should create an OpGuide entry."""
        self.executor.dispatch(lambda x: x + 1, (torch.tensor(1.0),), {})
        self.assertEqual(len(self.executor._guide), 1)  # pylint: disable=protected-access

    def test_dispatch_output_leaf_count(self) -> None:
        """Output leaf count should match the number of tensor leaves in the result."""
        def my_func(x):
            return (x + 1, x + 2)

        result = self.executor.dispatch(my_func, (torch.tensor(1.0),), {})
        self.assertIsInstance(result, tuple)
        guide = self.executor._guide[0]  # pylint: disable=protected-access
        # The result tuple has 2 tensors
        self.assertEqual(guide.output_leaf_count, 2)

    def test_dispatch_records_guide_leaf_count(self) -> None:
        """Dispatch should record the correct output_leaf_count in the guide."""
        self.executor.dispatch(lambda x: x.sin(), (torch.tensor(0.5),), {})
        guide = self.executor._guide[0]  # pylint: disable=protected-access
        # Output leaf count should be 1 (single tensor output)
        self.assertEqual(guide.output_leaf_count, 1)
        # Output bindings may be empty for CPU tensors (not activations)
        self.assertIsInstance(guide.output_bindings, dict)

    @patch(
        "hyper_parallel.auto_parallel.hyper_offload.execution.warmup.executor.profile_transfer_bandwidth",
        return_value=(16.0, 16.0),
    )
    def test_finish_returns_trace_and_guide(self, mock_bandwidth: object) -> None:  # pylint: disable=unused-argument
        """finish() should return an ActivationTrace and the guide list."""
        self.executor.dispatch(lambda x: x + 1, (torch.tensor(1.0),), {})
        trace, guide = self.executor.finish()
        self.assertIsInstance(trace, ActivationTrace)
        self.assertEqual(len(trace.ops), 1)
        self.assertEqual(len(guide), 1)
        # finish should reset the executor
        self.assertEqual(self.executor.op_idx, -1)
        self.assertEqual(len(self.executor._ops), 0)  # pylint: disable=protected-access

    def test_multiple_dispatches_create_multiple_ops(self) -> None:
        """Multiple dispatch calls should create multiple trace ops."""
        for i in range(3):
            self.executor.dispatch(lambda x, val=i: x + val, (torch.tensor(0.0),), {})
        self.assertEqual(len(self.executor._ops), 3)  # pylint: disable=protected-access

    def test_reset_clears_all_state(self) -> None:
        """reset() should clear ops, guide, tracker, and call super().reset()."""
        self.executor.dispatch(lambda x: x + 1, (torch.tensor(1.0),), {})
        self.executor.reset()
        self.assertEqual(len(self.executor._ops), 0)  # pylint: disable=protected-access
        self.assertEqual(len(self.executor._guide), 0)  # pylint: disable=protected-access
        self.assertEqual(self.executor.op_idx, -1)
        self.assertEqual(len(self.executor._sid_produced_at_op), 0)  # pylint: disable=protected-access

    def test_enforce_budget_noop_when_under_budget(self) -> None:
        """When resident_bytes <= memory_limit, _enforce_budget should do nothing."""
        old_calls = list(self.manager.calls)
        self.executor._enforce_budget(protected_sids=set())  # pylint: disable=protected-access
        self.assertEqual(self.manager.calls, old_calls)

    def test_enforce_budget_evicts_when_over_budget(self) -> None:
        """With a tight budget, _enforce_budget should evict storage."""
        manager = _FakeResidencyManager()
        executor = WarmupExecutor(
            residency_manager=manager,
            memory_limit_bytes=16,  # very small
        )

        # Register two storages via make_shadow
        t1 = torch.randn(100)  # 400 bytes
        t2 = torch.randn(100)  # 400 bytes
        live_shadows = (executor.make_shadow(1, t1), executor.make_shadow(2, t2))

        # Manually set _sid_produced_at_op so _enforce_budget can find them
        executor._sid_produced_at_op[1] = 0  # pylint: disable=protected-access
        executor._sid_produced_at_op[2] = 1  # pylint: disable=protected-access

        self.assertGreater(manager.resident_bytes, 16)
        executor._enforce_budget(protected_sids=set())  # pylint: disable=protected-access

        # After eviction, resident_bytes should be at or under budget
        self.assertLessEqual(manager.resident_bytes, 16)
        self.assertEqual([shadow.storage_id for shadow in live_shadows], [1, 2])

    def test_enforce_budget_warns_when_all_sids_are_protected(self) -> None:
        """When all SIDs are protected and over target, warmup should continue."""
        manager = _FakeResidencyManager()
        executor = WarmupExecutor(
            residency_manager=manager,
            memory_limit_bytes=16,
        )

        t = torch.randn(200)  # 800 bytes
        executor.make_shadow(1, t)
        executor._sid_produced_at_op[1] = 0  # pylint: disable=protected-access

        self.assertGreater(manager.resident_bytes, 16)
        with self.assertLogs(
            "hyper_parallel.auto_parallel.hyper_offload.execution.warmup.executor", level="WARNING",
        ):
            executor._enforce_budget(protected_sids={1})  # pylint: disable=protected-access

        self.assertIsNotNone(manager.device_resident_size(1))

    def test_enforce_budget_prefers_oldest_first(self) -> None:
        """Eviction should pick the oldest (smallest produced_at_op) sid first."""
        manager = _FakeResidencyManager()
        executor = WarmupExecutor(
            residency_manager=manager,
            memory_limit_bytes=900,
        )

        t1 = torch.randn(200)  # 800 bytes
        t2 = torch.randn(200)  # 800 bytes
        live_shadows = (executor.make_shadow(1, t1), executor.make_shadow(2, t2))

        # sid 1 produced at op 5 (newer), sid 2 at op 0 (older)
        executor._sid_produced_at_op[1] = 5  # pylint: disable=protected-access
        executor._sid_produced_at_op[2] = 0  # pylint: disable=protected-access

        executor._enforce_budget(protected_sids=set())  # pylint: disable=protected-access

        # sid 2 (produced at op 0, older) should be evicted.
        self.assertIsNone(manager.device_resident_size(2),
                          msg="sid 2 (oldest, produced_at_op=0) should have been evicted")
        # sid 1 (newer) should remain resident — evicting only sid 2
        # frees 800 bytes, bringing resident_bytes to 800 which is <= 900.
        self.assertIsNotNone(manager.device_resident_size(1),
                             msg="sid 1 (newer, produced_at_op=5) should NOT have been evicted")
        self.assertEqual([shadow.storage_id for shadow in live_shadows], [1, 2])

    def test_dispatch_inside_opaque_region_skips_recording(self) -> None:
        """When in opaque region, dispatch should not record trace ops."""
        self.executor.enter_opaque_region()
        self.executor.dispatch(lambda x: x + 1, (torch.tensor(1.0),), {})
        self.assertEqual(len(self.executor._ops), 0)  # pylint: disable=protected-access
        self.assertEqual(self.executor.op_idx, -1)

    def test_trace_op_has_duration_ms(self) -> None:
        """Each recorded trace op should have a positive (or zero) duration_ms."""
        self.executor.dispatch(lambda x: x + 1, (torch.tensor(1.0),), {})
        op = self.executor._ops[0]  # pylint: disable=protected-access
        self.assertGreaterEqual(op.duration_ms, 0.0)

    def test_enforce_budget_warns_when_all_protected(self) -> None:
        """_enforce_budget should warn and continue when all sids are protected."""
        manager = _FakeResidencyManager()
        executor = WarmupExecutor(
            residency_manager=manager,
            memory_limit_bytes=16,
        )
        t = torch.randn(200)
        executor.make_shadow(1, t)
        executor._sid_produced_at_op[1] = 0  # pylint: disable=protected-access

        self.assertGreater(manager.resident_bytes, 16)
        with self.assertLogs(
            "hyper_parallel.auto_parallel.hyper_offload.execution.warmup.executor", level="WARNING",
        ):
            executor._enforce_budget(protected_sids={1})  # pylint: disable=protected-access
        self.assertIsNotNone(manager.device_resident_size(1))

    def test_mutated_input_detected_as_write(self) -> None:
        """An in-place op (add_) should mark its mutated input as WRITE access."""

        op = torch.ops.aten.add_.Tensor

        # Mock get_activation_sid to return non-None so the WRITE access is recorded.
        # Without this, CPU tensors always return None and no access entries are created.
        with patch.object(ActivationTracker, "get_activation_sid", return_value=1):
            ex = WarmupExecutor(
                residency_manager=_FakeResidencyManager(),
                memory_limit_bytes=1024 * 1024,
            )
            ex.dispatch(op, (torch.randn(4), torch.randn(4)), {})
            recorded_op = ex._ops[0]  # pylint: disable=protected-access
            writes = [a for a in recorded_op.accesses if a.kind.name == "WRITE"]
            self.assertGreater(len(writes), 0,
                              msg="add_ should produce at least one WRITE access for the mutated input")

    def test_output_binding_tracks_activation_sid(self) -> None:
        """When output is a tracked activation, output_bindings should be populated."""
        t = torch.randn(4)
        # Manually track the output sid so get_activation_sid returns non-None
        sid = self.executor._tracker._ensure_id(t)  # pylint: disable=protected-access
        self.executor._tracker._activation_sids.add(sid)  # pylint: disable=protected-access

        self.executor.dispatch(lambda x: x + 1, (t,), {})
        # The output tensor (x+1) is a new tensor with a different storage,
        # so even though t was tracked, the output won't match._
        # To verify the binding logic, use a mock on get_activation_sid.
        with patch.object(ActivationTracker, "get_activation_sid", return_value=99):
            self.executor2 = WarmupExecutor(
                residency_manager=_FakeResidencyManager(),
                memory_limit_bytes=1024 * 1024,
            )
            self.executor2.dispatch(lambda x: x + 1, (torch.tensor(1.0),), {})
            guide2 = self.executor2._guide[0]  # pylint: disable=protected-access
            self.assertIn(0, guide2.output_bindings,
                          msg="leaf_index=0 should be in output_bindings when sid is tracked")
            self.assertEqual(guide2.output_bindings[0], 99)

    def test_output_binding_with_non_tensor_leaf_skipped(self) -> None:
        """Non-tensor leaves in the output should be skipped in output_bindings."""

        def mixed_output(x):
            return (x + 1, "string_leaf", 42)

        with patch.object(ActivationTracker, "get_activation_sid", return_value=42):
            ex = WarmupExecutor(
                residency_manager=_FakeResidencyManager(),
                memory_limit_bytes=1024 * 1024,
            )
            ex.dispatch(mixed_output, (torch.tensor(1.0),), {})
            guide = ex._guide[0]  # pylint: disable=protected-access
            self.assertEqual(guide.output_leaf_count, 3)
            # Leaf 0 is a tensor -> should be bound
            self.assertIn(0, guide.output_bindings,
                          msg="tensor leaf should be in output_bindings")
            # Leaves 1 (str) and 2 (int) -> should NOT be bound
            self.assertNotIn(1, guide.output_bindings)
            self.assertNotIn(2, guide.output_bindings)
