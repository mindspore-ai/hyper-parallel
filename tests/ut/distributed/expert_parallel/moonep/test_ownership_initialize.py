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
"""CPU-only ownership convergence and current-lease retirement coverage."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import torch

import hyper_parallel.distributed.expert_parallel.moonep.backends.megakernel.megakernel_execution_resources as native_resources
import hyper_parallel.distributed.expert_parallel.moonep.context_execution_service as service_module
import hyper_parallel.distributed.expert_parallel.moonep.expert_binding as adapters
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestOwnershipInitialization(unittest.TestCase):
    """Reject every rank before creating token or weight/gradient payload state."""

    def setUp(self) -> None:
        """Install metadata-only home tensors and fake communication resource factories."""
        owners = [torch.nn.Linear(4, 4, bias=False) for _ in range(2)]
        self.experts = [
            SimpleNamespace(
                owner=owner,
                ranks=2,
                experts=4,
                top_k=2,
                replica_capacity=2,
                home_count=2,
                rank=0,
                group=object(),
                token_dedup=False,
                forward_ratio=0.75,
                backward_ratio=1.0,
                swiglu_limit=None,
            )
            for owner in owners
        ]
        self.runtime = service_module.MoonEPExecutionService(self.experts, execution_backend="megakernel_managed")
        self.enterContext(patch.object(native_resources.routed_experts_provider, "vector_core_count", return_value=48))
        self.home = tuple(
            SimpleNamespace(
                dtype=torch.bfloat16, device=torch.device("npu"), shape=shape, stride=Mock(return_value=stride)
            )
            for shape, stride in (((2, 16, 32), (512, 32, 1)), ((2, 16, 16), (256, 16, 1)))
        )
        for name, value in (
            ("is_initialized", True),
            ("get_world_size", 2),
            ("get_rank", 0),
            ("get_process_group_ranks", [0, 1]),
        ):
            self.enterContext(patch.object(adapters.dist, name, return_value=value))
        self.gather = self.enterContext(patch.object(adapters.dist, "all_gather_object", side_effect=self._gather))
        self.groups = self.enterContext(patch.object(adapters.dist, "new_group", return_value=object()))
        self.workspace = self.enterContext(patch.object(native_resources.routed_experts_provider, "RingWorkspace"))
        self.arena = self.enterContext(patch.object(native_resources.routed_experts_provider, "PhaseArena"))
        self.domains = self.enterContext(patch.object(native_resources, "TransferDomain"))
        self.enterContext(patch.object(native_resources, "communication_stream", return_value=object()))
        self.enterContext(patch.object(torch.npu, "Stream", return_value=object()))
        for name in ("Event", "current_stream", "synchronize", "init"):
            self.enterContext(patch.object(torch.npu, name, side_effect=AssertionError("NPU operation invoked")))

    @staticmethod
    def _gather(output: list, value: Any, **_kwargs: Any) -> None:
        output[:] = [value, value]

    def _assert_no_resources(self) -> None:
        self.groups.assert_not_called()
        self.workspace.assert_not_called()
        self.arena.assert_not_called()
        self.domains.assert_not_called()
        self.assertTrue(self.runtime.policy.poisoned)

    def test_invalid_local_layout_fails_without_control_communication(self) -> None:
        """A local shape error is rejected without creating groups or payload storage."""
        bad = (SimpleNamespace(dtype=torch.float32, device=torch.device("npu")), self.home[1])
        with self.assertRaisesRegex(ValueError, "NPU BF16"):
            self.runtime._initialize_megakernel_resources(self.experts[0], bad)
        self.gather.assert_not_called()
        self._assert_no_resources()

    def test_every_layer_partition_is_admitted_before_resources(self) -> None:
        """Later mismatches cannot reach a different count or replica collective."""
        peer = self.experts[1]
        changes = (
            ("ranks", 1),
            ("rank", 1),
            ("experts", 8),
            ("home_count", 4),
            ("top_k", 1),
            ("replica_capacity", 0),
            ("ranks", True),
        )
        for name, value in changes:
            with self.subTest(field=name):
                original = getattr(peer, name)
                setattr(peer, name, value)
                self.runtime = service_module.MoonEPExecutionService(
                    self.experts, execution_backend="megakernel_managed"
                )
                self.gather.reset_mock()
                with self.assertRaisesRegex(ValueError, "share EP"):
                    self.runtime._initialize_megakernel_resources(self.experts[0], self.home)
                self.gather.assert_not_called()
                self._assert_no_resources()
                setattr(peer, name, original)

    def test_efs_metadata_admits_sharded_experts_without_restoring_weights(self) -> None:
        """Stable ownership admission does not require materializing later EFS weights."""
        expert = self.experts[1]
        manager = SimpleNamespace(shard_world_size=2, sharded_param=expert.owner.weight)
        expert.owner.hsdp_scheduler = SimpleNamespace(
            modules=[expert.owner], cell=expert.owner, hsdp_state=SimpleNamespace(hsdp_params=[manager], is_shard=True)
        )
        expert.read_weights = Mock(side_effect=AssertionError("must not restore a later owner"))
        self.runtime._initialize_megakernel_resources(self.experts[0], self.home)
        self.gather.assert_not_called()
        expert.read_weights.assert_not_called()
        self.workspace.return_value.check_preflight.assert_called_once_with(None)
        self.groups.assert_not_called()
