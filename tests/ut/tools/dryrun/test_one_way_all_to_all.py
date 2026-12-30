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
"""One-way variable-split all-to-all regressions for level-1 dry run."""

# pylint: disable=protected-access

import unittest
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist

from hyper_parallel.core.utils import communication
from hyper_parallel.distributed.context_parallel import sequence_dispatch
from hyper_parallel.tools.dryrun import runtime_patches


class TestOneWayAllToAll(unittest.TestCase):
    """Check fake peer placeholders, reverse gradients and real-path delegation."""

    @staticmethod
    def _native(output, inputs, output_split_sizes, input_split_sizes, group, async_op):
        """Model the fake backend's empty-input restriction without a process group."""
        del output_split_sizes, input_split_sizes, group
        if inputs.shape[0] == 0 and output.shape[0] > 0:
            raise RuntimeError("alltoall_base: inputBuffer is empty")
        return Mock(wait=Mock(return_value=True)) if async_op else None

    def test_sequence_dispatch_forward_and_backward_at_both_endpoints(self):
        """CP2 rank 0 fails in backward and rank 1 fails in forward before patching."""
        group = object()
        intervals = ((0, 2), (1, 4))
        original = dist.all_to_all_single
        for rank in (0, 1):
            with self.subTest(rank=rank), \
                    patch.object(communication.dist, "get_rank", return_value=rank), \
                    patch.object(communication.dist, "get_world_size", return_value=2), \
                    patch.object(communication.dist, "get_backend", return_value="fake"), \
                    patch.object(communication.dist, "all_to_all_single", side_effect=self._native) as native:
                route = sequence_dispatch.interval_route(2, rank, intervals, owner_offsets=(0, 2, 4))
                local = torch.ones(2, 3, dtype=torch.bfloat16, requires_grad=True)
                with self.assertRaisesRegex(RuntimeError, "inputBuffer is empty"):
                    sequence_dispatch.async_sequence_dispatch(local, 0, route, group).wait().sum().backward()
                local.grad = None
                native.reset_mock()
                with runtime_patches.dry_run_patches():
                    bank = sequence_dispatch.async_sequence_dispatch(local, 0, route, group).wait()
                    expected = local.detach() if rank == 0 else torch.cat((local[:1] * 0, local), dim=0)
                    torch.testing.assert_close(bank, expected)
                    bank.sum().backward()
                    torch.testing.assert_close(local.grad, torch.ones_like(local))
                    # The original backend only sees send-only or zero-row traffic.
                    self.assertEqual(native.call_count, 2)
                    for call in native.call_args_list:
                        self.assertTrue(call.args[1].shape[0] or not call.args[0].shape[0])
                self.assertIs(dist.all_to_all_single, native)
        self.assertIs(dist.all_to_all_single, original)

    def test_differentiable_wrappers_preserve_forward_and_inverse_shapes(self):
        """The send-only forward must not leave a recv-only native autograd inverse."""
        group = object()
        for name in ("differentiable_all_to_all_single", "differentiable_all_to_all_single_async"):
            original = getattr(communication, name)
            with self.subTest(wrapper=name), \
                    patch.object(communication.dist, "get_rank", return_value=0), \
                    patch.object(communication.dist, "get_world_size", return_value=2), \
                    patch.object(communication.dist, "get_backend", return_value="fake"), \
                    patch.object(dist, "all_to_all_single", side_effect=self._native), \
                    runtime_patches.dry_run_patches():
                exchange = getattr(communication, name)
                for send, recv in ((0, 3), (3, 0)):
                    inputs = torch.ones(send, 4, dtype=torch.bfloat16, requires_grad=True)
                    result = exchange(inputs, (0, send), (0, recv), group)
                    self.assertEqual(result.shape, (recv, 4))
                    self.assertEqual(result.dtype, inputs.dtype)
                    torch.testing.assert_close(result, torch.zeros_like(result))
                    result.sum().backward()
                    torch.testing.assert_close(inputs.grad, torch.zeros_like(inputs))
            self.assertIs(getattr(communication, name), original)

    def test_public_interface_patch_scope(self):
        """The real Torch entry works by keyword, accepts native defaults, and restores."""
        original = dist.all_to_all_single
        work = Mock()
        with patch.object(dist, "get_rank", return_value=0), \
                patch.object(dist, "get_world_size", return_value=2), \
                patch.object(dist, "get_backend", return_value="fake"), \
                patch.object(dist, "all_to_all_single", return_value=work) as native:
            with runtime_patches.dry_run_patches():
                self.assertIsNot(dist.all_to_all_single, native)
                saved_alias = dist.all_to_all_single
                inputs = torch.empty(0, 2)
                output = torch.ones(3, 2)
                handle = dist.all_to_all_single(output=output, input=inputs,
                                                output_split_sizes=[0, 3], async_op=True)
                self.assertIs(handle, work)
                torch.testing.assert_close(output, torch.zeros_like(output))
                self.assertEqual(native.call_args.args[0].shape, (0, 2))
                self.assertEqual(native.call_args.kwargs["input_split_sizes"], [0, 0])
            self.assertIs(dist.all_to_all_single, native)
            output.fill_(1)
            saved_alias(output, inputs, [0, 3], [0, 0], async_op=True)
            self.assertIs(native.call_args.args[0], output)
            torch.testing.assert_close(output, torch.ones_like(output))
        self.assertIs(dist.all_to_all_single, original)

    def test_imperative_delegation_and_malformed_splits(self):
        """Recv-only fake calls reuse the output allocation and preserve the native work."""
        work = Mock()
        native = Mock(return_value=work)
        backend = Mock()
        backend.get_backend.return_value = "fake"
        backend.get_world_size.return_value = 2
        backend.get_rank.return_value = 0
        tracing = Mock(return_value=False)
        exchange = runtime_patches._make_dry_run_eager_all_to_all(native, backend, tracing)
        backend.all_to_all_single = exchange
        inputs = torch.empty(0, 2)
        output = torch.ones(3, 2)
        pointer = output.data_ptr()
        handle = exchange(output, inputs, [0, 3], [0, 0], async_op=True)
        self.assertIs(handle, work)
        self.assertEqual(output.data_ptr(), pointer)
        torch.testing.assert_close(output, torch.zeros_like(output))
        # The real native work is issued with zero-length views, not padded tensors.
        self.assertEqual(native.call_args.args[0].shape, (0, 2))
        self.assertIs(native.call_args.args[1], inputs)
        self.assertEqual(native.call_args.kwargs["output_split_sizes"], [0, 0])
        native.return_value = None
        self.assertIsNone(exchange(output, inputs, [0, 3], []))
        native.reset_mock()
        with self.assertRaises(ValueError):
            exchange(output, inputs, [3, 0], [0, 0])
        with self.assertRaises(ValueError):
            exchange(output, inputs, [0, 2], [0, 0])
        with self.assertRaises(ValueError):
            exchange(output, inputs, [3], [0])
        with self.assertRaises(ValueError):
            exchange(output, inputs)
        native.assert_not_called()
        native.return_value = work
        self.assertIs(exchange(inputs, inputs, [0, 0], [0, 0]), work)
        self.assertIs(exchange(output, output, [0, 3], [0, 3]), work)
        self.assertIs(exchange(inputs, output, [0, 0], [0, 3]), work)
        self.assertIs(exchange(output, output), work)
        tracing.return_value = True
        self.assertIs(exchange(output, inputs, [0, 3], [0, 0], async_op=True), work)
        tracing.return_value = False
        backend.get_backend.return_value = "gloo"
        self.assertIs(exchange(output, inputs, [0, 3], [0, 0], async_op=True), work)
        self.assertIs(native.call_args.args[0], output)
        self.assertEqual(native.call_count, 6)

    def test_differentiable_delegation(self):
        """Balanced traffic and non-fake backends use the original autograd collective."""
        native = Mock(return_value="native")
        backend = Mock()
        backend.get_backend.return_value = "fake"
        exchange = runtime_patches._make_dry_run_differentiable_all_to_all(native, backend, lambda: False)
        empty, rows = torch.empty(0, 2), torch.ones(3, 2)
        self.assertEqual(exchange(empty, (0, 0), (0, 0), None), "native")
        self.assertEqual(exchange(rows, (0, 3), (0, 3), None), "native")
        backend.get_backend.return_value = "gloo"
        self.assertEqual(exchange(rows, (0, 3), (0, 0), None), "native")
        self.assertEqual(exchange(empty, (0, 0), (0, 3), None), "native")
        self.assertEqual(native.call_count, 4)
