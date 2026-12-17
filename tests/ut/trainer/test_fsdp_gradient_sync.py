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
"""Eager Trainer gradient policy for selective FSDP fusion."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from torch import nn

from hyper_parallel.core.fully_shard.api import HSDPModule
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.trainer.runtime.fsdp import configure_fsdp_gradient_sync, model_reshard


class _Unit(HSDPModule, nn.Module):
    """FSDP unit with an explicit replica count and mocked setters."""

    def __init__(self, replicas: int) -> None:
        """Create an owner with the requested replica count."""
        nn.Module.__init__(self)
        HSDPModule.__init__(self)
        state = SimpleNamespace(hsdp_params=[SimpleNamespace(replicate_world_size=replicas)])
        self.hsdp_scheduler = Mock(hsdp_state=state)
        self.set_requires_gradient_sync = Mock()
        self.set_is_last_backward = Mock()
        self.set_requires_all_reduce = Mock()
        self.set_reshard_after_backward = Mock()


class TestFSDPGradientSync(unittest.TestCase):
    """Verify eager policies across differing replica domains and short tails."""

    def test_selective_policy_uses_unit_replica_domains(self) -> None:
        """Feature: Selective FSDP communication fusion.

        Description: Configure expert replica sync when the root has no dense replica group.
        Expectation: Only the expert unit defers replica sync until the final microstep.
        """
        root = _Unit(replicas=1)
        root.experts = _Unit(replicas=2)
        config = FSDP2Config(comm_fusion_modules=["root"], requires_grad_sync=False)

        self.assertIs(configure_fsdp_gradient_sync([root], config, 1, 0, 4), False)
        root.set_requires_gradient_sync.assert_called_once_with(False)
        root.set_is_last_backward.assert_called_once_with(False)
        root.set_requires_all_reduce.assert_not_called()
        root.experts.set_requires_all_reduce.assert_called_once_with(False, recurse=False)

        self.assertIs(configure_fsdp_gradient_sync([root], config, 1, 3, 4), True)
        root.set_requires_gradient_sync.assert_called_with(True)
        root.set_is_last_backward.assert_called_with(True)
        root.experts.set_requires_all_reduce.assert_called_with(True, recurse=False)

    def test_single_microstep_restores_explicit_accumulation_policy(self) -> None:
        """Feature: Selective FSDP communication fusion.

        Description: Run a single-microstep tail after disabling sync earlier in accumulation.
        Expectation: The final microstep synchronizes gradients and reshards parameters.
        """
        root = _Unit(replicas=2)
        config = FSDP2Config(reduce_scatter_wait_depth=0, reshard_after_backward=False, requires_grad_sync=False)
        model_reshard([root], config, 0, 4)
        configure_fsdp_gradient_sync([root], config, 2, 0, 4)
        root.set_reshard_after_backward.assert_called_once_with(False)
        root.set_requires_gradient_sync.assert_called_once_with(False)
        root.set_requires_all_reduce.assert_called_once_with(False, recurse=False)

        model_reshard([root], config, 0, 1)
        configure_fsdp_gradient_sync([root], config, 2, 0, 1)
        root.set_reshard_after_backward.assert_called_with(True)
        root.set_requires_gradient_sync.assert_called_with(True)
        root.set_is_last_backward.assert_called_with(True)
        root.set_requires_all_reduce.assert_called_with(True, recurse=False)
