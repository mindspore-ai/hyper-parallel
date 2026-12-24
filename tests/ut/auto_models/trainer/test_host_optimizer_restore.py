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
"""Precision-preserving Host optimizer skeleton restore checks."""

import unittest
from copy import deepcopy
from unittest.mock import Mock

import torch

from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.components.modules.engram.host_optimizer import HostSparseOptimizerCoordinator


class TestHostOptimizerRestore(unittest.TestCase):
    """Keep lazy optimizer initialization out of persisted Host state."""

    def test_step_skips_debug_statistics_at_info(self) -> None:
        """Sparse updates still run without touching debug-only weight statistics."""
        table = Mock()
        coordinator = HostSparseOptimizerCoordinator(Mock(optimizers_dict={}), None, {"layer": table})
        coordinator.state = "PREPARED"
        with self.assertNoLogs("hyper_parallel.components.modules.engram.host_optimizer", "INFO"):
            coordinator.step()
        table.install_grad.assert_called_once()
        table.weight.numel.assert_not_called()

    def test_restored_parameter_groups_follow_dense_and_sparse_optimizers(self):
        """Refresh group references replaced by native optimizer load_state_dict."""
        model = torch.nn.Module()
        model.dense = torch.nn.Parameter(torch.ones(2))
        model.sparse = torch.nn.Parameter(torch.ones(2, 2))
        # torch_npu's foreach auto-detection queries NPU hardware even for CPU parameters.
        leaf = torch.optim.AdamW([model.dense], lr=0.1, foreach=False)
        sparse = torch.optim.SparseAdam([model.sparse], lr=0.01)
        dense = ChainedOptimizer(model, {"dense": leaf})
        coordinator = HostSparseOptimizerCoordinator(dense, sparse, {})
        saved = deepcopy(coordinator.state_dict())
        leaf.param_groups[0]["lr"] = 0.0
        coordinator.load_state_dict(saved)
        self.assertIs(coordinator.param_groups[0], leaf.param_groups[0])
        self.assertIs(coordinator.param_groups[1], sparse.param_groups[0])
        self.assertEqual([group["lr"] for group in coordinator.param_groups], [0.1, 0.01])
        leaf.param_groups[0]["lr"] = 0.05
        self.assertEqual(coordinator.param_groups[0]["lr"], 0.05)


if __name__ == "__main__":
    unittest.main()
