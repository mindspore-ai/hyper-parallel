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
"""CPU-offloaded norm communication without accelerator hardware."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist

from hyper_parallel.core.utils.clip_grad import (
    _all_reduce_maybe_offloaded,
    _get_total_norm,
    _norm_scalar_device,
)

_PG_DEVICE = "hyper_parallel.core.utils.clip_grad.dist.distributed_c10d._get_pg_default_device"


class TestMaybeOffloadedReduction(unittest.TestCase):
    """Reduce on the process group's default device, in place when possible."""

    def test_external_norm_scalar_uses_mesh_device_for_offloaded_parameters(self):
        """CPU parameters must not select CPU scalar collectives on an NPU mesh."""
        for backend in ("npu", "cuda", "cpu"):
            context = SimpleNamespace(device_mesh=SimpleNamespace(device_type=backend))
            self.assertEqual(_norm_scalar_device(torch.device("cpu"), context), torch.device(backend))
        self.assertEqual(_norm_scalar_device(torch.device("cpu"), None), torch.device("cpu"))

    def test_matching_device_reduces_in_place(self):
        """Tensors already on the pg device are reduced without staging."""
        value = MagicMock(spec=torch.Tensor)
        value.device = torch.device("cpu")
        group = object()
        with patch(_PG_DEVICE, return_value=torch.device("cpu")), \
                patch("hyper_parallel.core.utils.clip_grad.dist.all_reduce") as reduce:
            result = _all_reduce_maybe_offloaded(value, op=dist.ReduceOp.SUM, group=group)
        self.assertIs(result, value)
        value.to.assert_not_called()
        reduce.assert_called_once_with(value, op=dist.ReduceOp.SUM, group=group)

    def test_mismatched_device_stages_reduces_and_copies_back(self):
        """Offloaded tensors run the collective on the pg device, in-place copy back."""
        value = MagicMock(spec=torch.Tensor)
        value.device = torch.device("cpu")
        staged = value.to.return_value
        group = object()
        # Any non-cpu type exercises the staging branch; torch on a build
        # without torch_npu only parses its natively registered device types.
        pg_device = torch.device("meta")
        with patch(_PG_DEVICE, return_value=pg_device), \
                patch("hyper_parallel.core.utils.clip_grad.dist.all_reduce") as reduce:
            result = _all_reduce_maybe_offloaded(value, op=dist.ReduceOp.MAX, group=group)
        value.to.assert_called_once_with(pg_device)
        reduce.assert_called_once_with(staged, op=dist.ReduceOp.MAX, group=group)
        staged.to.assert_called_once_with(device=torch.device("cpu"), dtype=value.dtype)
        value.copy_.assert_called_once_with(staged.to.return_value)
        self.assertIs(result, value)

    def test_norm_variants_preserve_cpu_result(self):
        """Finite, L0 and infinite norms all use the offload-aware reduction."""
        group = object()
        mesh = SimpleNamespace(get_group=lambda dim: group)
        key = (id(mesh), (0,))
        grads = [torch.tensor([3.0, 4.0])]
        for order, expected in ((2.0, 5.0), (1.0, 7.0), (0.0, 2.0), (float("inf"), 4.0),
                                (-float("inf"), 3.0)):
            with self.subTest(order=order), \
                    patch("hyper_parallel.core.utils.clip_grad._all_reduce_maybe_offloaded",
                          side_effect=lambda tensor, **kwargs: tensor) as reduce, \
                    patch("hyper_parallel.core.utils.clip_grad.dist.get_process_group_ranks",
                          return_value=[0, 1]):
                result = _get_total_norm({key: grads}, order, {id(mesh): mesh}, torch.device("cpu"), grads, [key])
                self.assertEqual(result.device.type, "cpu")
                self.assertAlmostEqual(float(result), expected)
                reduce.assert_called_once()

    def test_empty_local_shard_still_enters_reduction(self):
        """A rank without gradients contributes an identity instead of skipping."""
        group = object()
        mesh = SimpleNamespace(get_group=lambda dim: group)
        key = (id(mesh), (0,))
        with patch("hyper_parallel.core.utils.clip_grad._all_reduce_maybe_offloaded",
                   side_effect=lambda tensor, **kwargs: tensor) as reduce, \
                patch("hyper_parallel.core.utils.clip_grad.dist.get_process_group_ranks",
                      return_value=[0, 1]):
            result = _get_total_norm({key: []}, 2.0, {id(mesh): mesh}, torch.device("cpu"), [], [])
        self.assertEqual(float(result), 0.0)
        reduce.assert_called_once()
