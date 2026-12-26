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
"""Tests for the level-1 encoder_parallel dry-run patches."""

# pylint: disable=protected-access

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from hyper_parallel.tools.dryrun import runtime_patches

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestEncoderPatchHelpers(unittest.TestCase):
    """Torch-free checks of the encoder replacement helpers."""

    def test_projector_call_count_uses_largest_local_bucket(self):
        # Leader mode fills every slot up to the largest bucket in this batch
        # group; an empty batch still runs one dummy projector call.
        runtime = SimpleNamespace(config=SimpleNamespace(projector_mode="leader"))
        self.assertEqual(
            runtime_patches._dry_run_projector_call_count(
                runtime, ((), (1, 2), (3,)), None),
            2,
        )
        self.assertEqual(
            runtime_patches._dry_run_projector_call_count(
                runtime, ((), ()), None),
            1,
        )

    def test_projector_call_count_non_leader_stays_one(self):
        runtime = SimpleNamespace(config=SimpleNamespace(projector_mode="sharded"))
        self.assertEqual(
            runtime_patches._dry_run_projector_call_count(
                runtime, ((1, 2),), None),
            1,
        )

    def test_transport_patches_requires_local_batch(self):
        transport = SimpleNamespace(runtime=SimpleNamespace(bridge=MagicMock()))
        with self.assertRaisesRegex(ValueError, "requires a local batch"):
            runtime_patches._dry_run_transport_patches(
                transport, None, SimpleNamespace(local_segments=()), None,
                SimpleNamespace(device="npu:0"))


@unittest.skipUnless(HAS_TORCH, "the encoder transport patch needs torch tensors")
class TestDryRunTransport(unittest.TestCase):
    """Verify that local patch packing preserves the production staging geometry."""

    def test_transport_preserves_bounded_staging(self):
        """Allocate the local payload and the capped TP staging buffer without broadcasting."""
        import torch

        bridge = MagicMock()
        bridge.empty_payload_shape = (3,)
        packed = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        bridge.pack_payload.return_value = packed
        config = SimpleNamespace(encoder_cp_size=1, packed_attention=False)
        transport = SimpleNamespace(runtime=SimpleNamespace(bridge=bridge, config=config), chunk_bytes=16)
        local_segments = (SimpleNamespace(local_padded_length=2),)
        plan = SimpleNamespace(local_segments=local_segments, buckets=((), ("remote",)))
        context = SimpleNamespace(tp_world_size=2, cp_rank=0)
        broadcaster = SimpleNamespace(device="cpu", parallel_context=context)
        batch = {"input_ids": 1}
        remote_segments = (SimpleNamespace(local_padded_length=5),)
        with (
            patch("hyper_parallel.distributed.encoder_parallel.planning.build_segments",
                  return_value=remote_segments) as build,
            patch("torch.empty", wraps=torch.empty) as allocate,
            patch("torch.distributed.broadcast") as broadcast,
        ):
            result = runtime_patches._dry_run_transport_patches(
                transport, batch, plan, torch.float32, broadcaster)

        self.assertTrue(torch.equal(result, packed))
        self.assertNotEqual(result.data_ptr(), packed.data_ptr())
        bridge.pack_payload.assert_called_once_with(batch, local_segments)
        build.assert_called_once_with(("remote",), 0, 1, packed=False)
        self.assertEqual([call.args[0] for call in allocate.call_args_list], [(2, 3), 4])
        broadcast.assert_not_called()

    def test_transport_tp_one_has_empty_staging(self):
        """TP=1 has no remote target and therefore no nonempty staging allocation."""
        import torch

        bridge = MagicMock()
        bridge.empty_payload_shape = (3,)
        bridge.pack_payload.return_value = torch.ones(2, 3)
        config = SimpleNamespace(encoder_cp_size=1, packed_attention=False)
        transport = SimpleNamespace(runtime=SimpleNamespace(bridge=bridge, config=config), chunk_bytes=16)
        plan = SimpleNamespace(local_segments=(SimpleNamespace(local_padded_length=2),), buckets=((),))
        broadcaster = SimpleNamespace(device="cpu", parallel_context=SimpleNamespace(tp_world_size=1, cp_rank=0))
        with patch("torch.empty", wraps=torch.empty) as allocate:
            result = runtime_patches._dry_run_transport_patches(
                transport, {}, plan, torch.float32, broadcaster)
        self.assertTrue(torch.equal(result, bridge.pack_payload.return_value))
        self.assertEqual([call.args[0] for call in allocate.call_args_list], [(2, 3), 0])


@unittest.skipUnless(HAS_TORCH, "the variable all-gather patch needs torch tensors")
class TestDryRunVariableAllGather(unittest.TestCase):
    """The local variable all-gather keeps shapes and local gradients."""

    def test_fills_own_slot_and_zeroes_peer_slots(self):
        """The local rank slot keeps the input while the peer slots stay zero."""
        import torch

        tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        with patch("torch.distributed.get_rank", return_value=1):
            out = runtime_patches._dry_run_variable_all_gather(
                tensor, [1, 2, 3], object())
        self.assertEqual(tuple(out.shape), (6, 3))
        self.assertTrue(torch.equal(out[1:3], tensor))
        self.assertTrue(torch.equal(out[:1], torch.zeros(1, 3)))
        self.assertTrue(torch.equal(out[3:], torch.zeros(3, 3)))

    def test_receive_slots_do_not_alias_local_input(self):
        """The local shard occupies a receive buffer rather than reusing input storage."""
        import torch

        tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        with (
            patch("torch.distributed.get_rank", return_value=1),
            patch("torch.cat", wraps=torch.cat) as concatenate,
        ):
            runtime_patches._dry_run_variable_all_gather(tensor, [1, 2, 3], object())
        slots = concatenate.call_args.args[0]
        self.assertEqual(tuple(slot.shape[0] for slot in slots), (1, 2, 3))
        self.assertNotEqual(slots[1].data_ptr(), tensor.data_ptr())

    def test_noncontiguous_input_has_local_shard_gradient(self):
        """Backward returns the local slice for an uneven gather with noncontiguous input."""
        import torch

        tensor = torch.arange(6, dtype=torch.float32).reshape(3, 2).T.detach().requires_grad_()
        grad = torch.arange(18, dtype=torch.float32).reshape(6, 3)
        with patch("torch.distributed.get_rank", return_value=1):
            out = runtime_patches._dry_run_variable_all_gather(tensor, [1, 2, 3], object())
        local_grad, = torch.autograd.grad(out, tensor, grad)
        self.assertTrue(torch.equal(out[1:3], tensor))
        self.assertTrue(torch.equal(local_grad, grad[1:3]))
        self.assertNotEqual(local_grad.untyped_storage().data_ptr(), grad.untyped_storage().data_ptr())

    def test_empty_local_shard_and_all_empty(self):
        """Zero-row local or all-empty gathers still retain the local gradient edge."""
        import torch

        for splits in ([1, 0, 2], [0, 0, 0]):
            with self.subTest(splits=splits):
                tensor = torch.empty(0, 3, requires_grad=True)
                with patch("torch.distributed.get_rank", return_value=1):
                    out = runtime_patches._dry_run_variable_all_gather(tensor, splits, object())
                out.sum().backward()
                self.assertEqual(tuple(out.shape), (sum(splits), 3))
                self.assertEqual(tuple(tensor.grad.shape), (0, 3))
                self.assertEqual(int(torch.count_nonzero(out)), 0)

    def test_rejects_local_rows_that_disagree_with_split(self):
        import torch

        tensor = torch.zeros(2, 3)
        with patch("torch.distributed.get_rank", return_value=0):
            with self.assertRaisesRegex(ValueError, "local rows"):
                runtime_patches._dry_run_variable_all_gather(
                    tensor, [3, 1], object())

    def test_keeps_autograd_edge_to_local_rows(self):
        import torch

        tensor = torch.ones(2, 3, requires_grad=True)
        with patch("torch.distributed.get_rank", return_value=0):
            out = runtime_patches._dry_run_variable_all_gather(
                tensor, [2, 1], object())
        out.sum().backward()
        self.assertTrue(torch.equal(tensor.grad, torch.ones_like(tensor)))


@unittest.skipUnless(HAS_TORCH, "the encoder patches need torch")
class TestEncoderPatchesInstallation(unittest.TestCase):
    """dry_run_patches installs and restores the encoder replacements."""

    def test_install_replaces_and_restores_encoder_hooks(self):
        """The context manager installs the dry-run hooks and restores the originals."""
        from hyper_parallel.core.utils import communication
        from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelRuntime
        from hyper_parallel.distributed.encoder_parallel.transport import EncoderParallelBatchTransport

        original_gather = communication.differentiable_variable_all_gather
        original_transport = EncoderParallelBatchTransport._transport_patches
        original_count = EncoderParallelRuntime._projector_call_count
        with runtime_patches.dry_run_patches():
            self.assertIs(
                communication.differentiable_variable_all_gather,
                runtime_patches._dry_run_variable_all_gather,
            )
            self.assertIs(
                EncoderParallelBatchTransport._transport_patches,
                runtime_patches._dry_run_transport_patches,
            )
            self.assertIs(
                EncoderParallelRuntime._projector_call_count,
                runtime_patches._dry_run_projector_call_count,
            )
        self.assertIs(communication.differentiable_variable_all_gather, original_gather)
        self.assertIs(EncoderParallelBatchTransport._transport_patches, original_transport)
        self.assertIs(EncoderParallelRuntime._projector_call_count, original_count)


if __name__ == "__main__":
    unittest.main()
