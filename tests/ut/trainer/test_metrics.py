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
"""Unit tests for distributed loss aggregation."""

import unittest
from unittest.mock import MagicMock, patch

import torch

from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.trainer.runtime import metrics


class TestMeanGlobalLoss(unittest.TestCase):
    """Verify TP token aggregation in eager and traced loss computation."""

    def test_sequence_parallel_reduces_only_across_multiple_ranks(self) -> None:
        """Feature: Skip single-rank sequence-parallel communication.
        Description: Aggregate loss with TP=1 or TP=2 in eager and tracing paths.
        Expectation: TP=1 avoids process groups and collectives, with the same weighted loss and gradient.
        """
        for tracing in (False, True):
            for tp_size in (1, 2):
                with self.subTest(tracing=tracing, tp_size=tp_size):
                    tp_group = MagicMock()
                    tp_group.size.return_value = tp_size
                    tp_mesh = MagicMock()
                    tp_mesh.size.return_value = tp_size
                    tp_mesh.get_group.return_value = tp_group
                    device_mesh = MagicMock(mesh_dim_names=("tp",))
                    device_mesh.__getitem__.return_value = tp_mesh
                    mesh = MeshContext(device_mesh=device_mesh, tp_size=tp_size, sequence_parallel=True)
                    loss = torch.tensor(2.0, requires_grad=True)
                    tokens = torch.tensor(3)

                    with (
                        patch.object(metrics, "_is_tracing_or_compiling", return_value=tracing),
                        patch.object(metrics, "all_reduce", return_value=3 * tp_size) as eager_reduce,
                        patch.object(
                            metrics, "differentiable_all_reduce", return_value=3 * tp_size * torch.ones_like(tokens),
                        ) as traced_reduce,
                    ):
                        weighted_loss = metrics.mean_global_loss(loss, {"foundation_tokens": tokens}, mesh)

                    weighted_loss["foundation_loss"].backward()
                    torch.testing.assert_close(weighted_loss["foundation_loss"], torch.tensor(6.0))
                    torch.testing.assert_close(loss.grad, torch.tensor(3.0))
                    if tp_size == 1:
                        tp_mesh.get_group.assert_not_called()
                        eager_reduce.assert_not_called()
                        traced_reduce.assert_not_called()
                    elif tracing:
                        eager_reduce.assert_not_called()
                        traced_reduce.assert_called_once_with(tokens, "sum", tp_group)
                    else:
                        eager_reduce.assert_called_once_with(3, op="sum", group=tp_group)
                        traced_reduce.assert_not_called()
