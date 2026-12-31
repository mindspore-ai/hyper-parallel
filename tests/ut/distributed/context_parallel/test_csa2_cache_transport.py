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


"""Packed CP transport preserves wait ordering and gradients."""
from functools import partial
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import Mock, patch

import torch

from hyper_parallel.distributed.context_parallel import csa2_cache_transport as transport
from hyper_parallel.distributed.context_parallel import sequence_dispatch


class TestPackedCacheTransportForward(unittest.TestCase):
    """A consumer must wait for the exchange before assembling received rows."""

    def test_sequence_wait_reads_completed_rows(self) -> None:
        """Remote rows are populated at wait, then surround the local rows in order."""
        local = torch.full((1, 2, 9), 7, dtype=torch.uint8)
        received = torch.full((2, 2, 9), 255, dtype=torch.uint8)
        contents = torch.stack((torch.full((2, 9), 3, dtype=torch.uint8),
                                torch.full((2, 9), 11, dtype=torch.uint8)))
        cache = transport.CSA2CacheTensor(local.movedim(0, 1), (2, 1, 16), torch.float32,
                                          "main_kv", "e4m3")
        handle = Mock()
        handle.wait.side_effect = lambda: received.copy_(contents)
        result = transport._PackedSequenceDispatch.forward(
            SimpleNamespace(), cache, local, received, handle,
            SimpleNamespace(local_output_start=1), object(), 1,
        )
        expected = torch.tensor([3, 7, 11], dtype=torch.uint8).view(1, 3, 1).expand(2, 3, 9)
        torch.testing.assert_close(result.packed, expected, rtol=0, atol=0)
        self.assertEqual(result.shape, (2, 3, 16))
        handle.wait.assert_called_once()

    def test_gather_wait_precedes_optional_compaction(self) -> None:
        """Both padded and unpadded gathers read only bytes written by the wait."""
        contents = torch.arange(4 * 2 * 9, dtype=torch.uint8).reshape(4, 2, 9)
        cache = transport.CSA2CacheTensor(contents[:2].movedim(0, 1), (2, 2, 16), torch.float32,
                                          "main_kv", "e4m3")
        for slots in (None, torch.tensor([0, 2, 3])):
            with self.subTest(compact=slots is not None):
                output = torch.full_like(contents, 255)
                work = Mock()
                work.wait.side_effect = partial(output.copy_, contents)
                result = transport._PackedBankGather.forward(
                    SimpleNamespace(), cache, work, output, slots, object(), 2, 1, 2,
                )
                expected = contents.movedim(0, 1)
                if slots is not None:
                    expected = expected[:, [0, 2, 3]]
                torch.testing.assert_close(result.packed, expected, rtol=0, atol=0)
                self.assertEqual(result.shape, (2, expected.shape[1], 16))
                work.wait.assert_called_once()

    def test_dispatch_materializes_only_sent_rows_and_preserves_empty_receive(self) -> None:
        """Noncontiguous sequence views send correct bytes without copying the owner's bank."""
        for sequence_dim in (1, 2):
            for receive_rows in (0, 1):
                with self.subTest(sequence_dim=sequence_dim, receive_rows=receive_rows):
                    shape = (2, 3, 9) if sequence_dim == 1 else (2, 1, 3, 34)
                    width, cache_format, scale = ((16, "main_kv", "e4m3") if sequence_dim == 1
                                                  else (32, "swa_kv", "e8m0"))
                    packed = torch.arange(6 * shape[-1], dtype=torch.uint8).reshape(shape)
                    cache = transport.CSA2CacheTensor(packed, (*shape[:-1], width), torch.bfloat16, cache_format, scale)
                    route = SimpleNamespace(accumulate_fp32=False, needs_exchange=True, local_length=3,
                                            local_output_start=receive_rows,
                                            input_splits=(0, 1), output_splits=(0, receive_rows),
                                            owner_ranges=lambda: ((0, 0), (2, 1)))
                    work = Mock()

                    def exchange(received, sent, *, expected=packed.movedim(sequence_dim, 0)[2:3],
                                 handle=work, **_kwargs):
                        self.assertTrue(sent.is_contiguous())
                        torch.testing.assert_close(sent, expected, rtol=0, atol=0)
                        handle.wait.side_effect = partial(received.fill_, 99)
                        return handle

                    with patch.object(transport.dist, "all_to_all_single", side_effect=exchange):
                        pending = transport.launch_packed_sequence_dispatch(cache, sequence_dim, route, object())
                        self.assertEqual(pending.local.untyped_storage().data_ptr(),
                                         packed.untyped_storage().data_ptr())
                        work.wait.assert_not_called()
                        result = pending.wait()
                    work.wait.assert_called_once()
                    expected = packed
                    if receive_rows:
                        remote_shape = list(shape)
                        remote_shape[sequence_dim] = 1
                        expected = torch.cat((torch.full(remote_shape, 99, dtype=torch.uint8), packed),
                                             dim=sequence_dim)
                    else:
                        self.assertEqual(result.packed.data_ptr(), packed.data_ptr())
                    torch.testing.assert_close(result.packed, expected, rtol=0, atol=0)
                    self.assertIsNone(pending.send)
                    self.assertIsNone(pending.received)

    def test_send_only_rank_still_receives_remote_gradients(self) -> None:
        """Skipping the forward concatenation retains reverse collective participation."""
        packed = torch.ones(2, 3, 9, dtype=torch.uint8)
        cache = transport.CSA2CacheTensor(packed, (2, 3, 16), torch.float32, "main_kv", "e4m3")
        route = SimpleNamespace(accumulate_fp32=False, needs_exchange=True, local_output_start=0, local_length=3,
                                input_splits=(0, 1), output_splits=(0, 0),
                                owner_ranges=lambda: ((0, 0), (2, 1)))
        context = SimpleNamespace()
        forward_work, backward_work = Mock(), Mock()
        result = transport._PackedSequenceDispatch.forward(
            context, cache, packed.movedim(1, 0), torch.empty(0, 2, 9, dtype=torch.uint8),
            forward_work, route, object(), 1,
        )
        self.assertEqual(result.packed.data_ptr(), packed.data_ptr())
        forward_work.wait.assert_called_once()

        def exchange(received, sent, **_kwargs):
            self.assertEqual(sent.shape[0], 0)
            backward_work.wait.side_effect = lambda: received.fill_(3)
            return backward_work

        with patch.object(transport.dist, "all_to_all_single", side_effect=exchange) as collective:
            grad = transport._PackedSequenceDispatch.backward(context, torch.ones(2, 3, 16))[0]
        expected = torch.ones(2, 3, 16)
        expected[:, 2].add_(3)
        torch.testing.assert_close(grad, expected, rtol=0, atol=0)
        collective.assert_called_once()
        backward_work.wait.assert_called_once()


class TestGraphPackedCacheTransport(unittest.TestCase):
    """Graph capture must see both the collective and its matching wait."""

    def test_gather_wait_and_gradient(self) -> None:
        """The forward gathers bytes and the reverse sums logical floating gradients."""
        packed = torch.ones(1, 2, 9, dtype=torch.uint8)
        cache = transport.CSA2CacheTensor(packed, (1, 2, 16), torch.float32, "main_kv", "e4m3", True)
        group = SimpleNamespace(group_name="cp")
        ops = Mock()
        ops.all_gather_into_tensor.return_value = torch.zeros(4, 1, 9, dtype=torch.uint8)
        ops.reduce_scatter_tensor.return_value = torch.zeros(2, 1, 16)
        ops.wait_tensor.side_effect = [torch.full((4, 1, 9), 7, dtype=torch.uint8), torch.full((2, 1, 16), 2.)]
        with patch.object(transport, "_is_tracing_or_compiling", return_value=True), \
                patch.object(torch.ops, "_c10d_functional", ops):
            pending = transport.launch_packed_bank_gather(cache, None, group, 2)
            ops.wait_tensor.assert_not_called()
            result = pending.wait()
            grad = torch.autograd.grad(result, cache, torch.ones(result.shape))[0]
        self.assertEqual(ops.all_gather_into_tensor.call_args.args[1:], (2, "cp"))
        self.assertEqual(ops.all_gather_into_tensor.call_args.args[0].dtype, torch.uint8)
        self.assertEqual(ops.reduce_scatter_tensor.call_args.args[1:], ("sum", 2, "cp"))
        self.assertEqual(ops.reduce_scatter_tensor.call_args.args[0].dtype, torch.float32)
        self.assertEqual(ops.wait_tensor.call_count, 2)
        torch.testing.assert_close(result.packed, torch.full((1, 4, 9), 7, dtype=torch.uint8))
        torch.testing.assert_close(grad, torch.full((1, 2, 16), 2.))

    def test_send_only_dispatch_reverses_splits(self) -> None:
        """An empty forward receive still needs its wait and a reverse exchange."""
        packed = torch.ones(1, 2, 9, dtype=torch.uint8)
        cache = transport.CSA2CacheTensor(packed, (1, 2, 16), torch.float32, "main_kv", "e4m3", True)
        route = SimpleNamespace(accumulate_fp32=False, needs_exchange=True, local_output_start=0, local_length=2,
                                input_splits=(0, 1), output_splits=(0, 0), owner_ranges=lambda: ((0, 0), (1, 1)))
        group = SimpleNamespace(group_name="cp")
        ops = Mock()
        ops.wait_tensor.side_effect = [torch.empty(0, 1, 9, dtype=torch.uint8), torch.full((1, 1, 16), 3.)]
        with patch.object(transport, "_is_tracing_or_compiling", return_value=True), \
                patch.object(sequence_dispatch, "_is_tracing_or_compiling", return_value=True), \
                patch.object(torch.ops, "_c10d_functional", ops):
            pending = transport.launch_packed_sequence_dispatch(cache, 1, route, group)
            ops.wait_tensor.assert_not_called()
            result = pending.wait()
            grad = torch.autograd.grad(result, cache, torch.ones(result.shape))[0]
        forward, backward = ops.all_to_all_single.call_args_list
        self.assertEqual(forward.args[1:], ([0, 0], [0, 1], "cp"))
        self.assertEqual(backward.args[1:], ([0, 1], [0, 0], "cp"))
        self.assertEqual(ops.wait_tensor.call_count, 2)
        torch.testing.assert_close(result.packed, packed)
        expected = torch.ones(1, 2, 16)
        expected[:, 1].add_(3)
        torch.testing.assert_close(grad, expected)


class TestPackedSequenceDispatchBackward(unittest.TestCase):
    """Exercise real reverse dispatch without creating a distributed process group."""

    def test_exchange_waits_sums_remote_rows_and_restores_batch_sequence_axes(self) -> None:
        """Reuse the existing float reverse collective and return its first gradient."""
        gradient = torch.arange(96, dtype=torch.float32).reshape(8, 1, 3, 4)
        route = SimpleNamespace(accumulate_fp32=False, needs_exchange=True,
            local_output_start=1, local_length=2, input_splits=(1, 0), output_splits=(1, 0),
            owner_ranges=lambda: ((0, 1), (0, 0)),
        )
        context = SimpleNamespace(route=route, group=object(), sequence_dim=2, exchanged=True)
        handle = Mock()

        def exchange(received: torch.Tensor, sent: torch.Tensor, **kwargs: Any) -> Any:
            """Materialize remote gradients only after the work handle is waited."""
            self.assertIs(kwargs["group"], context.group)
            self.assertTrue(kwargs["async_op"])
            self.assertEqual(kwargs["output_split_sizes"], [1, 0])
            self.assertEqual(kwargs["input_split_sizes"], [1, 0])
            torch.testing.assert_close(sent, gradient.movedim(2, 0)[:1], rtol=0, atol=0)
            handle.wait.side_effect = lambda: received.fill_(10)
            return handle

        with patch.object(transport.dist, "all_to_all_single", side_effect=exchange) as collective:
            result = transport._PackedSequenceDispatch.backward(context, gradient)

        expected = gradient[:, :, 1:3].clone()
        expected[:, :, 0].add_(10)
        self.assertEqual(len(result), 7)
        torch.testing.assert_close(result[0], expected, rtol=0, atol=0)
        self.assertEqual(result[1:], (None,) * 6)
        collective.assert_called_once()
        handle.wait.assert_called_once()

    def test_no_exchange_keeps_the_complete_logical_gradient(self) -> None:
        """An identity route must preserve values without calling a collective."""
        gradient = torch.arange(64, dtype=torch.float32).reshape(8, 2, 4)
        context = SimpleNamespace(route=None, group=None, sequence_dim=1, exchanged=False)
        with patch.object(transport.dist, "all_to_all_single", side_effect=AssertionError("unexpected exchange")):
            result = transport._PackedSequenceDispatch.backward(context, gradient)
        torch.testing.assert_close(result[0], gradient, rtol=0, atol=0)
        self.assertEqual(result[1:], (None,) * 6)

    def test_empty_owner_still_waits_and_returns_zero_rows(self) -> None:
        """Ranks without owned rows retain collective ordering during reverse dispatch."""
        gradient = torch.ones(8, 1, 1, 4)
        route = SimpleNamespace(accumulate_fp32=False, needs_exchange=True,
            local_output_start=1, local_length=0, input_splits=(0, 0), output_splits=(1, 0),
            owner_ranges=lambda: ((0, 0), (0, 0)),
        )
        context = SimpleNamespace(route=route, group=object(), sequence_dim=2, exchanged=True)
        handle = Mock()
        with patch.object(transport.dist, "all_to_all_single", return_value=handle) as collective:
            result = transport._PackedSequenceDispatch.backward(context, gradient)
        self.assertEqual(result[0].shape, torch.Size((8, 1, 0, 4)))
        self.assertEqual(result[1:], (None,) * 6)
        collective.assert_called_once()
        handle.wait.assert_called_once()
