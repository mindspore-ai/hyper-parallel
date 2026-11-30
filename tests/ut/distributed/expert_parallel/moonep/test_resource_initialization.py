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
"""CPU failure injection for terminal sparse resource initialization state."""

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
class TestResourceInitialization(unittest.TestCase):
    """Replace device factories and collectives before exercising startup."""

    def setUp(self) -> None:
        """Create metadata-only admitted owners and trap every real device operation."""
        self.experts = [
            SimpleNamespace(
                owner=torch.nn.Linear(4, 4, bias=False),
                ranks=2,
                experts=4,
                home_count=2,
                top_k=2,
                replica_capacity=2,
                rank=0,
                group=object(),
                token_dedup=False,
                forward_ratio=0.75,
                backward_ratio=1.0,
                swiglu_limit=None,
            )
        ]
        self.home = tuple(
            SimpleNamespace(
                dtype=torch.bfloat16, device=torch.device("npu"), shape=shape, stride=Mock(return_value=stride)
            )
            for shape, stride in (((2, 16, 32), (512, 32, 1)), ((2, 16, 16), (256, 16, 1)))
        )
        self.runtime = service_module.MoonEPExecutionService(self.experts, execution_backend="megakernel_managed")
        self.enterContext(patch.object(native_resources.routed_experts_provider, "capabilities", return_value=(1, 1, (), ())))
        self.enterContext(patch.object(native_resources.routed_experts_provider, "vector_core_count", return_value=48))
        for name, value in (
            ("is_initialized", True),
            ("get_world_size", 2),
            ("get_rank", 0),
            ("get_process_group_ranks", [0, 1]),
        ):
            self.enterContext(patch.object(adapters.dist, name, return_value=value))
        self.gather = self.enterContext(patch.object(adapters.dist, "all_gather_object", side_effect=self._gather))
        self.groups = self.enterContext(patch.object(adapters.dist, "new_group", return_value=object()))
        self.destroy = self.enterContext(patch.object(adapters.dist, "destroy_process_group"))
        self.workspace = Mock()
        self.workspace.check_preflight.side_effect = self._preflight
        self.workspace_factory = self.enterContext(
            patch.object(native_resources.routed_experts_provider, "RingWorkspace", return_value=self.workspace)
        )
        self.arena = Mock()
        self.arena_factory = self.enterContext(
            patch.object(native_resources.routed_experts_provider, "PhaseArena", return_value=self.arena)
        )
        self.weight, self.gradient = Mock(), Mock()
        self.domains = self.enterContext(
            patch.object(native_resources, "TransferDomain", side_effect=[self.weight, self.gradient])
        )
        self.payload_stream = object()
        self.enterContext(patch.object(native_resources, "communication_stream", return_value=self.payload_stream))
        self.enterContext(patch.object(torch.npu, "Stream", return_value=object()))
        for name in ("Event", "current_stream", "synchronize", "init"):
            self.enterContext(patch.object(torch.npu, name, side_effect=AssertionError("NPU operation invoked")))

    @staticmethod
    def _gather(output: list, value: Any, **_kwargs: Any) -> None:
        output[:] = [value for _ in output]

    @staticmethod
    def _preflight(error: Exception | None) -> None:
        if error is not None:
            raise RuntimeError("mock shared admission failed") from error

    def _assert_terminal_retry(self) -> None:
        self.assertTrue(self.runtime.policy.poisoned)
        self.assertTrue(self.runtime.policy._initialization_failed)
        calls = tuple(
            mock.call_count
            for mock in (self.gather, self.groups, self.workspace_factory, self.arena_factory, self.domains)
        )
        with self.assertRaisesRegex(RuntimeError, "poisoned.*whole-job termination"):
            self.runtime._initialize_megakernel_resources(self.experts[0], self.home)
        self.assertEqual(
            calls,
            tuple(
                mock.call_count
                for mock in (self.gather, self.groups, self.workspace_factory, self.arena_factory, self.domains)
            ),
        )

    def test_constructor_failures_preserve_cause_and_forbid_retry(self) -> None:
        """Every group, workspace, arena, and domain construction failure is terminal."""
        for stage in ("workspace", "arena", "weight", "gradient"):
            with self.subTest(stage=stage):
                self.runtime = service_module.MoonEPExecutionService(
                    self.experts, execution_backend="megakernel_managed"
                )
                failure = RuntimeError("injected " + stage)
                self.groups.side_effect = None
                self.workspace_factory.side_effect = None
                self.arena_factory.side_effect = None
                self.domains.side_effect = [self.weight, self.gradient]
                if stage == "workspace":
                    self.workspace_factory.side_effect = failure
                elif stage == "arena":
                    self.arena_factory.side_effect = failure
                elif stage == "weight":
                    self.domains.side_effect = failure
                else:
                    self.domains.side_effect = [self.weight, failure]
                with self.assertRaises(RuntimeError) as caught:
                    self.runtime._initialize_megakernel_resources(self.experts[0], self.home)
                self.assertIs(caught.exception, failure)
                self._assert_terminal_retry()
                self.weight.materialize.assert_not_called()
                self.gradient.submit_gradient_payload.assert_not_called()

    def test_success_keeps_idempotent_initialization_and_collective_close(self) -> None:
        """A fully initialized runtime retains its existing drain and free sequence."""
        self.experts[0].token_dedup = True
        self.runtime._initialize_megakernel_resources(self.experts[0], self.home)
        self.runtime._initialize_megakernel_resources(self.experts[0], self.home)
        self.gather.assert_not_called()
        self.assertFalse(self.runtime.policy._initialization_failed)
        self.runtime.close()
        self.runtime.close()
        self.weight.drain.assert_called_once_with()
        self.gradient.drain.assert_called_once_with()
        self.workspace.close.assert_called_once_with()
        self.arena.close.assert_called_once_with()
        self.destroy.assert_not_called()
        self.assertTrue(self.runtime.policy.closed)
        self.domains.side_effect = [self.weight, self.gradient]
        reused = service_module.MoonEPExecutionService(self.experts, execution_backend="megakernel_managed")
        reused._initialize_megakernel_resources(self.experts[0], self.home)
        self.groups.assert_not_called()
        self.assertIs(self.workspace_factory.call_args.kwargs["stream"], self.payload_stream)
        for call in self.domains.call_args_list:
            self.assertIs(call.args[0], self.experts[0].group)
            self.assertIs(call.kwargs["stream"], self.payload_stream)
        reused.close()

    def test_ep64_and_sharded_ep_subgroup_admit_without_world_rank_assumptions(self) -> None:
        """Resource membership follows EP while full home geometry remains unchanged."""
        for members, shard_size in ((tuple(range(64)), 1), (tuple(range(32, 64)), 2)):
            with self.subTest(ep=len(members), efs=shard_size):
                expert = self.experts[0]
                expert.ranks, expert.experts, expert.rank = len(members), 2 * len(members), 7
                runtime = service_module.MoonEPExecutionService(self.experts, execution_backend="megakernel_managed")
                expert.owner.hsdp_scheduler = SimpleNamespace(
                    modules=[expert.owner],
                    cell=expert.owner,
                    hsdp_state=SimpleNamespace(
                        is_shard=True,
                        hsdp_params=[SimpleNamespace(shard_world_size=shard_size, sharded_param=expert.owner.weight)],
                    ),
                )
                self.domains.side_effect = [self.weight, self.gradient]
                self.groups.reset_mock()
                with (
                    patch.object(
                        adapters.dist,
                        "get_world_size",
                        side_effect=lambda group=None: 64 if group is None else len(members),
                    ),
                    patch.object(
                        adapters.dist, "get_rank", side_effect=lambda group=None: members[7] if group is None else 7
                    ),
                    patch.object(adapters.dist, "get_process_group_ranks", return_value=list(members)),
                ):
                    runtime._initialize_megakernel_resources(expert, self.home)
                self.groups.assert_not_called()
                self.assertEqual(
                    runtime.resources.home_geometry, ((2, 16, 32), (2, 16, 16), (512, 32, 1), (256, 16, 1))
                )
                del expert.owner.hsdp_scheduler

    def test_missing_provider_is_admitted_as_rank_failure_before_workspace(self) -> None:
        """A rank-local package/API failure follows the existing home admission."""
        with patch.object(
            native_resources.routed_experts_provider, "capabilities", side_effect=RuntimeError("provider API mismatch")
        ):
            with self.assertRaisesRegex(RuntimeError, "provider API mismatch"):
                self.runtime._initialize_megakernel_resources(self.experts[0], self.home)
        self.gather.assert_not_called()
        self.workspace_factory.assert_not_called()
        self.assertTrue(self.runtime.policy.poisoned)

    def test_startup_has_no_control_collectives_or_auxiliary_groups(self) -> None:
        """Feature: Local startup validation.
        Description: Forbid object collectives and Gloo construction during resource setup.
        Expectation: Valid local resources initialize using only the existing payload group.
        """
        self.gather.side_effect = AssertionError("object collective in startup")
        self.groups.side_effect = AssertionError("auxiliary group in startup")
        self.runtime._initialize_megakernel_resources(self.experts[0], self.home)
        self.gather.assert_not_called()
        self.groups.assert_not_called()
        self.assertTrue(all("control_group" not in call.kwargs for call in self.domains.call_args_list))
        self.assertNotIn("control_group", self.workspace_factory.call_args.kwargs)
        self.assertFalse(self.runtime.policy.poisoned)
