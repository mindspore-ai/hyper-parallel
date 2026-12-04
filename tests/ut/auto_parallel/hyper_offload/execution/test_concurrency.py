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
"""Concurrent warmup and replay preserve real bytes and exact gradients."""

import gc

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Barrier, Event, local
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import torch
from torch.utils.checkpoint import checkpoint

from hyper_parallel.auto_parallel.hyper_offload import OffloadConfig, OffloadSession, skip_offload
from hyper_parallel.auto_parallel.hyper_offload.api.session import ActivationDispatchMode
from hyper_parallel.auto_parallel.hyper_offload.execution.replay.graph import GraphReplayExecutor
from hyper_parallel.auto_parallel.hyper_offload.execution.tensor import ShadowTensor
from hyper_parallel.auto_parallel.hyper_offload.execution.saved_tensors import SavedTensorRecorder
from hyper_parallel.auto_parallel.hyper_offload.ir.replay import OpGuide
from hyper_parallel.auto_parallel.hyper_offload.ir.schedule import ResidencyActionType as Action, ResidencySchedule
from hyper_parallel.auto_parallel.hyper_offload.runtime.residency import PhysicalBuffer
from hyper_parallel.auto_parallel.hyper_offload.planning._peak_model import build_profile
from tests.ut.auto_parallel.hyper_offload.execution.test_saved_tensors import _CopySavedActivation
from tests.ut.auto_parallel.hyper_offload.execution.test_selective_replay import BytePool, CPUActivationTracker


class TestConcurrentReplay(TestCase):
    """Exercise the default trace/planner path with caller multithreading enabled."""

    def setUp(self) -> None:
        """Use CPU byte copies while replacing only device queues and timers."""
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(torch.autograd.set_multithreading_enabled(True))
        self.stack.enter_context(patch(
            "hyper_parallel.auto_parallel.hyper_offload.api.session.SavedTensorReplay.from_trace",
            return_value=None,
        ))
        self.stack.enter_context(patch("torch.utils.checkpoint.DefaultDeviceType.get_device_type", return_value="cpu"))
        for name in ("torch.accelerator.current_stream", "torch.Event", "torch.Tensor.record_stream"):
            self.stack.enter_context(patch(name))
        self.stack.enter_context(patch(
            "hyper_parallel.auto_parallel.hyper_offload.execution.warmup.executor.profile_transfer_bandwidth",
            return_value=(10., 10.),
        ))

    @staticmethod
    def session() -> OffloadSession:
        """Create a production session whose warmup trace is planner-validated."""
        class CheckedPlanner(_CopySavedActivation):
            def build(self, trace):
                build_profile(trace)
                return super().build(trace)

        session = OffloadSession(OffloadConfig(planner=CheckedPlanner()))
        manager = session.residency_manager
        manager._host_pool = BytePool()
        manager._copy_stream = MagicMock()
        manager._copy_stream.device = torch.device("cpu")
        manager.wait_for_transfers = lambda: None
        session.executor._timer = Mock()
        session.executor._timer.stop.return_value = 0.
        session.executor._tracker = CPUActivationTracker()
        return session

    def test_saved_hooks_use_global_trace_position_on_a_fresh_worker(self) -> None:
        """The first backward unpack must not inherit a worker's unset op cursor."""
        session = self.session()
        executor = session.executor
        executor.op_idx = 13
        executor.sequence_counter = 13
        recorder = SavedTensorRecorder(executor)
        value = torch.arange(4, dtype=torch.float32)
        packed = recorder.pack(value)
        executor.sequence_counter = 27
        with ThreadPoolExecutor(max_workers=1) as pool:
            unpacked = pool.submit(recorder.unpack, packed).result(timeout=10)
        self.assertEqual(recorder.slots[0].op_id, 13)
        self.assertEqual(recorder.unpacks[0][1], 27)
        torch.testing.assert_close(unpacked, value)

    def test_saved_alias_survives_wrapper_retirement_until_last_graph_access(self) -> None:
        """Autograd aliases can outlive the Python wrapper registered at creation."""
        session = self.session()
        manager = session.residency_manager
        guide = [OpGuide("mul.Tensor", 1, {0: 2}, {0: 1}, ("forward",))]
        executor = GraphReplayExecutor(manager, ResidencySchedule(), guide, 1024)
        executor.execution_lane = lambda: ("forward",)
        data = torch.linspace(-1, 1, 32)
        original = executor.make_shadow(1, data)
        # Reproduce a saved wrapper sharing a PhysicalBuffer without retaining
        # the output wrapper whose weakref callback controls retirement.
        saved = ShadowTensor(data, original._buffer, 1)
        manager.copy_d2h(1)
        manager.release_device(1)
        del original
        gc.collect()
        self.assertFalse(executor._alive_shadows[1])
        executor.after_dispatch()
        result = executor.dispatch(torch.ops.aten.mul.Tensor, (saved, 3), {})
        torch.testing.assert_close(result.resolve(), data * 3, rtol=0, atol=0)
        self.assertEqual(executor._remaining[1], 0)
        self.assertNotIn(1, manager._residency)

    def test_host_release_cancels_pending_source_before_later_prefetch(self) -> None:
        """A completed gap must not retire the only device copy in a later gap."""
        session = self.session()
        manager = session.residency_manager
        guide = [OpGuide("mul.Tensor", 1, {0: 2}, {0: 1}, ("forward",)),
                 OpGuide("neg.default", 1, {0: 3}, {0: 2}, ("forward",)),
                 OpGuide("mul.Tensor", 1, {0: 4}, {0: 1}, ("forward",))]
        schedule = ResidencySchedule()
        schedule.add_pre(0, Action.RELEASE_HOST, 1)
        schedule.add_pre(1, Action.COPY_H2D, 1)
        executor = GraphReplayExecutor(manager, schedule, guide, 1024)
        executor.execution_lane = lambda: ("forward",)
        data = torch.linspace(-1, 1, 32)
        original = executor.make_shadow(1, data)
        manager.copy_d2h(1)
        executor._pending_sources.add(1)
        result = executor.dispatch(torch.ops.aten.mul.Tensor, (original, 3), {})
        executor.dispatch(torch.ops.aten.neg.default, (result,), {})
        restored = executor.dispatch(torch.ops.aten.mul.Tensor, (original, 5), {})
        torch.testing.assert_close(restored.resolve(), data * 5, rtol=0, atol=0)
        self.assertNotIn(1, executor._pending_sources)
        executor.finish()

    def test_replay_warns_and_continues_when_protected_working_set_exceeds_budget(self) -> None:
        """Preserve live inputs and continue when only the concurrent working set exceeds the cap."""
        session = self.session()
        manager = session.residency_manager
        executor = GraphReplayExecutor(manager, ResidencySchedule(), [], 1024)
        value = executor.make_shadow(7, torch.zeros(2048, dtype=torch.uint8))
        executor._input_leases[7] = 1

        with self.assertLogs(
            "hyper_parallel.auto_parallel.hyper_offload.execution.replay.graph", level="WARNING",
        ) as logs:
            executor._enforce_budget()

        self.assertIn("resident_bytes=2048 limit=1024", logs.output[0])
        self.assertEqual(manager.device_resident_size(7), 2048)
        self.assertEqual(executor._input_leases[7], 1)
        self.assertEqual(value.storage_id, 7)

    def test_planned_prefetch_precedes_current_operand_restore(self) -> None:
        """Submit an independent planned restore before waiting on the current operand."""
        session = self.session()
        manager = session.residency_manager
        guide = [OpGuide("neg.default", 1, {0: 3}, {0: 1}, ("forward",))]
        schedule = ResidencySchedule()
        schedule.add_pre(0, Action.COPY_H2D, 2)
        executor = GraphReplayExecutor(manager, schedule, guide, 1024)
        executor.execution_lane = lambda: ("forward",)
        data = torch.arange(16, dtype=torch.float32)
        value = executor.make_shadow(1, data)
        manager.bind(2, data.clone())
        for sid in (1, 2):
            manager.copy_d2h(sid)
            manager.release_device(sid)
        with patch.object(manager, "copy_h2d", wraps=manager.copy_h2d) as copies:
            result = executor.dispatch(torch.ops.aten.neg.default, (value,), {})
        self.assertEqual([call.args[0] for call in copies.call_args_list[:2]], [2, 1])
        self.assertTrue(torch.equal(result.resolve().view(torch.uint8), (-data).view(torch.uint8)))
        executor.finish()

    def test_parallel_graphs_reverse_completion_without_serializing_operators(self) -> None:
        """Two native backward bodies must overlap and reverse their trace order."""
        control = {"barrier": None, "first": 0, "event": None, "finished": []}

        class Branch(torch.autograd.Function):
            """Autograd branch whose backward completion order is controlled by the test."""

            @staticmethod
            def forward(ctx, value, branch):
                """Save this branch input for the synchronized backward pass."""
                ctx.save_for_backward(value)
                ctx.branch = branch
                return value.square()

            @staticmethod
            def backward(ctx, grad):
                """Overlap both branches and release them in the requested order."""
                value, = ctx.saved_tensors
                partial = grad * 2
                if control["barrier"] is not None:
                    control["barrier"].wait(timeout=10)
                    if ctx.branch != control["first"]:
                        if not control["event"].wait(timeout=10):
                            raise RuntimeError("other backward body was serialized")
                result = (partial * value).neg().neg()
                if control["barrier"] is not None:
                    control["finished"].append(ctx.branch)
                    if ctx.branch == control["first"]:
                        control["event"].set()
                return result, None

        data = torch.linspace(-1, 1, 32)
        reference = data.clone().requires_grad_()
        Branch.apply(reference.sin(), 0).sum().backward()
        expected = reference.grad
        session = self.session()

        def backward(graph, loss):
            # Python-created threads explicitly enter the caller's modes;
            # actual autograd workers inherit the native dispatch mode.
            with graph, ActivationDispatchMode(session, record_framework_ops=True):
                loss.backward()

        for first in (0, 1, 0, 1):
            values = [data.clone().requires_grad_() for _ in range(2)]
            control.update(barrier=Barrier(2), first=first, event=Event(), finished=[])
            with session:
                losses = [Branch.apply(value.sin(), index).sum() for index, value in enumerate(values)]
                graph = session._graph_context

                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(backward, graph, loss) for loss in losses]
                    for future in futures:
                        future.result(timeout=20)
            self.assertEqual(control["finished"], [first, 1 - first])
            self.assertIsInstance(session.executor, GraphReplayExecutor)
            self.assertTrue(torch.autograd.is_multithreading_enabled())
            for value in values:
                torch.testing.assert_close(value.grad, expected, rtol=0, atol=0)

    def test_shared_branches_checkpoint_and_accumulation_across_steps(self) -> None:
        """Checkpointed and ordinary branches may share the same saved storage."""
        def compute(value, reentrant):
            saved = value.sin()
            left = checkpoint(lambda x: x.square().cos(), saved, use_reentrant=reentrant)
            loss = (left + saved.square()).sum()
            loss.backward()
            return loss

        for reentrant in (False, True):
            session = self.session()

            reference = torch.linspace(-1, 1, 32).requires_grad_()
            expected = compute(reference, reentrant)
            for _ in range(3):
                value = reference.detach().clone().requires_grad_()
                with session:
                    actual = compute(value, reentrant)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(value.grad, reference.grad, rtol=0, atol=0)

    def test_every_consumer_stream_waits_for_same_restore_event(self) -> None:
        """One worker waiting must not clear another worker's transfer fence."""
        data = torch.arange(8.)
        event = Mock()
        buffer = PhysicalBuffer(device=torch.device("cpu"), device_buffer=data.view(torch.uint8), device_event=event)
        barrier = Barrier(2)
        streams = local()

        def consume(index):
            streams.value = index
            barrier.wait(timeout=5)
            return buffer.device_storage()

        with patch("torch.accelerator.current_stream", side_effect=lambda: streams.value):
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(consume, index) for index in (0, 1)]
                for future in futures:
                    restored = torch.empty(0).set_(future.result(timeout=10), 0, (8,), (1,))
                    torch.testing.assert_close(restored, data, rtol=0, atol=0)
        self.assertEqual({call.args[0] for call in event.wait.call_args_list}, {0, 1})
        self.assertIs(buffer.device_event, event)

    def test_parameter_gradient_accumulation_is_engine_owned(self) -> None:
        """Warmup initialization and later accumulation must not alter model lanes."""
        session = self.session()
        parameter = torch.linspace(-1, 1, 32).requires_grad_()
        reference = parameter.detach().clone().requires_grad_()
        reference.sin().square().sum().backward()
        expected = reference.grad.clone()
        for step in range(3):
            with session:
                parameter.sin().square().sum().backward()
            self.assertIs(type(parameter.grad), torch.Tensor)
            torch.testing.assert_close(parameter.grad, expected * (step + 1), rtol=1e-6, atol=1e-7)

    def test_opaque_checkpoint_branch_isolated_from_other_nodes(self) -> None:
        """Opaque backward state belongs to its graph region, not a worker."""
        @skip_offload
        def region(value):
            return value.square().cos()

        def compute(value):
            saved = value.sin()
            loss = (checkpoint(region, saved, use_reentrant=False) + saved.square()).sum()
            loss.backward()
            return loss

        reference = torch.linspace(-1, 1, 32).requires_grad_()
        expected = compute(reference)
        session = self.session()
        for _ in range(3):
            value = reference.detach().clone().requires_grad_()
            with session:
                actual = compute(value)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(value.grad, reference.grad, rtol=0, atol=0)

    def test_failed_replay_releases_worker_state_and_can_retry(self) -> None:
        """A genuine model mismatch fails explicitly and leaves no active modes."""
        session = self.session()
        data = torch.linspace(-1, 1, 32)
        for step in range(3):
            value = data.clone().requires_grad_()
            with session:
                value.sin().square().sum().backward()
            if step == 0:
                with self.assertRaisesRegex(RuntimeError, "graph operator or metadata differs"):
                    with session:
                        data.clone().requires_grad_().cos().square().sum().backward()
                self.assertIsNone(OffloadSession.get_active())
                self.assertFalse(session.executor._input_leases)
                self.assertFalse(session.residency_manager._residency)
            torch.testing.assert_close(value.grad, 2 * data.sin() * data.cos(), rtol=0, atol=0)
