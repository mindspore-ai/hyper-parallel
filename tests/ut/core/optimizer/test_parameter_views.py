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
"""Gradient validation for local and distributed optimizer parameters."""

import unittest
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel import DTensor, DeviceMesh, Replicate, Shard
from hyper_parallel.core.optimizer.parameter_views import gradient_for_param


class TestGradientForParam(unittest.TestCase):
    """Exercise real CPU layouts without initializing distributed communication."""

    def test_local_gradient_rejects_broadcast_and_preserves_values_on_cast(self) -> None:
        """A broadcastable shape is not a valid gradient for a larger local shard."""
        param = nn.Parameter(torch.zeros(2, 3))
        grad = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).requires_grad_()
        with self.assertRaisesRegex(ValueError, "local shape"):
            gradient_for_param(param, grad[:1])

        result = gradient_for_param(param, grad)
        self.assertFalse(result.requires_grad)
        torch.testing.assert_close(result, grad.float(), rtol=0, atol=0)

    @patch.dict("hyper_parallel.core.dtensor.dtensor._LAYOUT_CACHE", clear=True)
    @patch.dict("hyper_parallel.core.dtensor.device_mesh._DEVICE_MESH_MAP", clear=True)
    @patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0)
    def test_equal_local_shards_require_matching_global_layouts(self, mock_get_rank) -> None:
        """Rank zero may have the same local values under different sharding strategies."""
        del mock_get_rank
        axes = ("replica", "shard")
        mesh = DeviceMesh("cpu", [[0, 1], [2, 3]], mesh_dim_names=axes, _init_backend=False)
        other = DeviceMesh("cpu", [[0, 2], [1, 3]], mesh_dim_names=axes, _init_backend=False)
        placements = (Replicate(), Shard(0))
        local = torch.arange(2, dtype=torch.float32)
        param = nn.Parameter(DTensor.from_local(torch.zeros_like(local), mesh, placements))
        grad = DTensor.from_local(local, mesh, placements)

        self.assertIs(gradient_for_param(param, grad), grad)
        with self.assertRaisesRegex(TypeError, "both be DTensors"):
            gradient_for_param(param, local)

        for error, invalid in (
            ("global shape", DTensor.from_local(local, mesh, placements, shape=(3,), stride=(1,))),
            ("device mesh", DTensor.from_local(local, other, placements)),
            ("placements", DTensor.from_local(local, mesh, (Shard(0), Replicate()))),
        ):
            with self.subTest(mismatch=error):
                torch.testing.assert_close(invalid.to_local(), grad.to_local())
                with self.assertRaisesRegex(ValueError, error):
                    gradient_for_param(param, invalid)
