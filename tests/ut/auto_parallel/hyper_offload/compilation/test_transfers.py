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
"""Validate saved transfer event lifetime without accelerator hardware."""

import gc
import unittest
import weakref
from unittest.mock import MagicMock, Mock, patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyper_parallel.auto_parallel.hyper_offload.compilation import transfers as transfer_module
from hyper_parallel.auto_parallel.hyper_offload.runtime.retirement import PendingDeviceCopies
from hyper_parallel.auto_parallel.hyper_offload.compilation.transfers import (
    _TransferState, graph_offload, graph_reload, graph_prefetch, graph_wait, graph_retire, graph_release_host,
    graph_memory_guard,
)


class TestGraphTransfers(unittest.TestCase):
    """Completion events belong to storage rather than one tensor wrapper."""

    def test_event_survives_detach_and_is_reclaimed(self):
        """Keep completion events across detach and reclaim them with the shared storage."""
        state = _TransferState()
        host = torch.empty(16)
        event = Mock()
        state.remember(host, event)
        alias = host.detach()
        del host
        gc.collect()
        self.assertIs(state.completion(alias), event)
        del alias
        gc.collect()
        self.assertEqual(state.events, {})

    def test_missing_event_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "completion event"):
            _TransferState().completion(torch.empty(1))

    def test_cpu_transfers_do_not_alias(self):
        value = torch.randn(16)
        host = graph_offload(value)
        restored = graph_reload(host, torch.device("cpu"))
        torch.testing.assert_close(restored, value)
        self.assertNotEqual(host.data_ptr(), value.data_ptr())
        self.assertNotEqual(restored.data_ptr(), host.data_ptr())

    def test_fake_transfers_need_no_accelerator_execution(self):
        with FakeTensorMode():
            value = torch.empty(16, device="cuda:0")
            host = graph_offload(value)
            restored = graph_reload(host, torch.device("cuda:0"))
        self.assertEqual(host.device, torch.device("cpu"))
        self.assertEqual(restored.device, value.device)
        self.assertEqual(restored.shape, value.shape)

    def test_fake_prefetch_and_wait_need_no_accelerator(self):
        with FakeTensorMode():
            host = torch.empty(16)
            restored = graph_prefetch(host, torch.device("cuda:0"))
            graph_wait(restored)
        self.assertEqual(restored.device, torch.device("cuda:0"))
        self.assertEqual(restored.shape, host.shape)

    def test_prefetch_uses_copy_stream_allocation_and_snapshot_dependency(self):
        """Allocate restored tensors on the copy stream after the snapshot producer completes."""
        host = torch.empty(16)
        device = torch.device("cuda:0")
        stream = MagicMock()
        destination = Mock()
        producer_event = Mock()
        completion_event = Mock()
        active = []
        stream.__enter__.side_effect = lambda: active.append(True)
        stream.__exit__.side_effect = lambda *args: active.pop()

        def allocate(*args, **kwargs):
            self.assertEqual(active, [True])
            self.assertIs(args[0], host)
            self.assertEqual(kwargs["device"], device)
            return destination

        with patch.object(transfer_module._STATE, "stream", return_value=stream), \
                patch.object(transfer_module._STATE, "completion", return_value=producer_event), \
                patch.object(transfer_module._STATE, "remember") as remember, \
                patch.object(torch, "empty_like", side_effect=allocate), \
                patch.object(torch, "Event", return_value=completion_event), \
                patch.object(torch.accelerator, "current_stream") as current_stream:
            # Exercise the registered implementation without a CUDA dispatcher.
            result = graph_prefetch._init_fn(host, device)

        self.assertIs(result, destination)
        current_stream.assert_not_called()
        stream.wait_stream.assert_not_called()
        stream.wait_event.assert_called_once_with(producer_event)
        destination.copy_.assert_called_once_with(host, non_blocking=True)
        completion_event.record.assert_called_once_with(stream)
        destination.record_stream.assert_called_once_with(stream)
        remember.assert_called_once_with(destination, completion_event)

    def test_release_checkpoint_and_hard_deadline(self):
        """Defer unfinished optional releases and enqueue a stream wait at the hard deadline."""
        state = _TransferState()
        host = torch.empty(16)
        source = torch.ones(16)
        source_ref = weakref.ref(source)
        event = Mock()
        event.query.return_value = False
        state.remember(host, event)
        key = host.untyped_storage()._cdata
        state.sources[key] = source
        del source
        stream = Mock()
        with patch.object(transfer_module, "_STATE", state), \
                patch.object(torch.accelerator, "current_stream", return_value=stream):
            graph_retire(host, False)
            self.assertIsNotNone(source_ref())
            event.synchronize.assert_not_called()
            graph_retire(host, True)
            event.wait.assert_called_once_with(stream)
            event.synchronize.assert_not_called()
            self.assertIsNone(source_ref())
            self.assertNotIn(key, state.sources)
        self.assertIs(state.completion(host), event)

    def test_pressure_retirement_retains_source_without_unconditional_fence(self):
        """Retain pending sources within available headroom and fence only under pressure."""
        state = _TransferState()
        pending = PendingDeviceCopies()
        host = torch.empty(16)
        source = torch.ones(16)
        source_ref = weakref.ref(source)
        event = Mock()
        event.query.return_value = False
        state.remember(host, event)
        key = host.untyped_storage()._cdata
        state.sources[key] = source
        del source
        stream = Mock()
        with patch.object(transfer_module, "_STATE", state), \
                patch.object(transfer_module, "_PENDING", pending), \
                patch.object(torch.accelerator, "current_stream", return_value=stream):
            graph_retire(host, True, resident_bytes=20, budget_bytes=100)
            self.assertIsNotNone(source_ref())
            self.assertNotIn(key, state.sources)
            event.wait.assert_not_called()
            self.assertEqual(pending.pending_bytes(torch.device("cpu")), 64)
            pending.reserve(torch.device("cpu"), 100, 100)
            self.assertIsNone(source_ref())
            event.wait.assert_called_once_with(stream)
        self.assertIs(state.completion(host), event)

    def test_fake_memory_guard_needs_no_accelerator(self):
        with FakeTensorMode():
            token = torch.empty(0, device="cuda:0", dtype=torch.uint8)
            graph_memory_guard(token, 64, 128)
        self.assertEqual(token.numel(), 0)

    def test_completed_checkpoint_releases_without_host_wait(self):
        """Release completed copy sources without synchronizing the host."""
        state = _TransferState()
        host = torch.empty(16)
        event = Mock()
        event.query.return_value = True
        state.remember(host, event)
        key = host.untyped_storage()._cdata
        state.sources[key] = torch.ones(16)
        with patch.object(transfer_module, "_STATE", state):
            graph_retire(host, False)
        self.assertNotIn(key, state.sources)
        event.synchronize.assert_not_called()

    def test_discarding_host_snapshot_retires_held_source(self):
        """Reclaim registered events and held sources when the host snapshot is discarded."""
        state = _TransferState()
        host = torch.empty(16)
        source = torch.ones(16)
        source_ref = weakref.ref(source)
        state.remember(host, Mock())
        state.sources[host.untyped_storage()._cdata] = source
        del source, host
        gc.collect()
        self.assertIsNone(source_ref())
        self.assertEqual(state.events, {})
        self.assertEqual(state.sources, {})

    def test_source_finalizer_runs_outside_registry_lock(self):
        """Run source finalizers after releasing the transfer registry lock."""
        state = _TransferState()
        host = torch.empty(16)
        source = torch.ones(16)
        lock_states = []
        weakref.finalize(source, lambda: lock_states.append(state.lock.locked()))
        state.remember(host, Mock())
        state.sources[host.untyped_storage()._cdata] = source
        del source, host
        gc.collect()
        self.assertEqual(lock_states, [False])

    def test_host_release_drops_snapshot_state_after_prefetch(self):
        """Clear host snapshot state while retaining the restored tensor completion event."""
        state = _TransferState()
        host = torch.empty(16)
        state.remember(host, Mock())
        state.sources[host.untyped_storage()._cdata] = torch.ones(16)
        restored = torch.empty(16)
        event = Mock()
        state.remember(restored, event)
        with patch.object(transfer_module, "_STATE", state):
            graph_release_host(host, restored)
        self.assertNotIn(host.untyped_storage()._cdata, state.events)
        self.assertEqual(state.sources, {})
        self.assertIs(state.completion(restored), event)
