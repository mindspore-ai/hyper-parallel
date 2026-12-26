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
"""Level-one dry-run tests for one-way CP convolution halos."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.modules.attention.linear_attention_utils import cp_convolution
from hyper_parallel.tools.dryrun.runtime_patches import dry_run_patches


class TestDryRunHalo(unittest.TestCase):
    """Check the first, last and interior ranks without initializing a process group."""

    def test_boundary_halos_keep_zero_gradients(self) -> None:
        """Both endpoints need a local gradient edge even with no peer payload."""
        mesh = SimpleNamespace(rank_list=[0, 8], get_group=Mock(return_value=object()))
        original = cp_convolution.differentiable_all_to_all_single
        with patch.object(cp_convolution.dist, "get_process_group_ranks", return_value=mesh.rank_list), \
                patch.object(cp_convolution.dist, "get_backend", return_value="fake"), dry_run_patches():
            for rank in (0, 1):
                with self.subTest(rank=rank):
                    values = torch.randn(2, 5, 4, dtype=torch.bfloat16, requires_grad=True)
                    halo = cp_convolution.exchange_convolution_halo((values,), 3, mesh, rank, 2)
                    torch.testing.assert_close(halo, torch.zeros_like(values[:, :3]))
                    halo.sum().backward()
                    torch.testing.assert_close(values.grad, torch.zeros_like(values))
        self.assertIs(cp_convolution.differentiable_all_to_all_single, original)

    def test_interior_rank_keeps_collective(self) -> None:
        """Two-way exchanges still use the original split sizes and group."""
        mesh = SimpleNamespace(rank_list=[0, 8, 16], get_group=Mock(return_value=object()))
        values = torch.randn(1, 5, 4)
        with patch.object(cp_convolution.dist, "get_process_group_ranks", return_value=mesh.rank_list), \
                patch.object(cp_convolution, "differentiable_all_to_all_single") as exchange, dry_run_patches():
            exchange.return_value = torch.ones(3, 1, 4)
            halo = cp_convolution.exchange_convolution_halo((values,), 3, mesh, 1, 3)
            torch.testing.assert_close(halo, torch.ones_like(values[:, :3]))
            exchange.assert_called_once()
            self.assertEqual(exchange.call_args.args[1:], ([0, 0, 3], [3, 0, 0]))
            self.assertIs(exchange.call_args.kwargs["group"], mesh.get_group())

    def test_real_backend_keeps_one_way_collective(self) -> None:
        """A real process group must never skip a collective at a boundary."""
        mesh = SimpleNamespace(rank_list=[0, 8], get_group=Mock(return_value=object()))
        values = torch.randn(1, 5, 4)
        with patch.object(cp_convolution.dist, "get_process_group_ranks", return_value=mesh.rank_list), \
                patch.object(cp_convolution.dist, "get_backend", return_value="hccl"), \
                patch.object(cp_convolution, "differentiable_all_to_all_single") as exchange, dry_run_patches():
            exchange.return_value = torch.empty(0, 1, 4)
            cp_convolution.exchange_convolution_halo((values,), 3, mesh, 0, 2)
            exchange.assert_called_once()
            self.assertEqual(exchange.call_args.args[1:], ([0, 3], [0, 0]))
