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

    def test_transport_patches_returns_locally_packed_payload(self):
        # Each dry-run rank already holds the batch, so the TP broadcast loop
        # is replaced by one local pack into the same device buffer.
        packed = object()
        bridge = MagicMock()
        bridge.pack_payload.return_value = packed
        transport = SimpleNamespace(runtime=SimpleNamespace(bridge=bridge))
        plan = SimpleNamespace(local_segments=("seg1", "seg2"))
        broadcaster = SimpleNamespace(device="npu:0")
        result = runtime_patches._dry_run_transport_patches(
            transport, {"input_ids": 1}, plan, "dtype", broadcaster)
        self.assertIs(result, packed)
        bridge.pack_payload.assert_called_once_with(
            {"input_ids": 1}, ("seg1", "seg2"), device="npu:0")

    def test_transport_patches_requires_local_batch(self):
        transport = SimpleNamespace(runtime=SimpleNamespace(bridge=MagicMock()))
        with self.assertRaisesRegex(ValueError, "requires a local batch"):
            runtime_patches._dry_run_transport_patches(
                transport, None, SimpleNamespace(local_segments=()), None,
                SimpleNamespace(device="npu:0"))


@unittest.skipUnless(HAS_TORCH, "the variable all-gather patch needs torch tensors")
class TestDryRunVariableAllGather(unittest.TestCase):
    """The local variable all-gather keeps shapes and local gradients."""

    def test_fills_own_slot_and_zeroes_peer_slots(self):
        import torch

        tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        with patch("torch.distributed.get_rank", return_value=1):
            out = runtime_patches._dry_run_variable_all_gather(
                tensor, [1, 2, 3], object())
        self.assertEqual(tuple(out.shape), (6, 3))
        self.assertTrue(torch.equal(out[1:3], tensor))
        self.assertTrue(torch.equal(out[:1], torch.zeros(1, 3)))
        self.assertTrue(torch.equal(out[3:], torch.zeros(3, 3)))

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
