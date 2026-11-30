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
"""Verify current support boundaries for a recurrent, weight-tied expert module."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import DefaultDeviceType

from hyper_parallel.components.modules.megakernel_utils import prepare_module_runtimes, close_module_runtimes
from hyper_parallel.distributed.expert_parallel.moonep.execution_policy import MegakernelExecutionPolicy
from hyper_parallel.distributed.expert_parallel.moonep.execution_lifecycle import ExecutionKey
from hyper_parallel.distributed.expert_parallel.moonep.checkpoint_replay import wrap_moonep_checkpoint
from tests.common.moonep.hook_owner import make_module_hook_owner
from tests.common.moonep.loop_model import make_loop_models
from tests.common.grouped_experts_family import (
    cpu_grouped_matmul,
    cpu_swiglu,
    cpu_token_permute,
    cpu_token_unpermute,
)


from tests.common.mark_utils import arg_mark

class TestLoopTransformerSupport(unittest.TestCase):
    """Separate real CPU recurrence parity from explicit FSDP/native admission limits."""

    def setUp(self):
        """Use CPU equivalents only for the default family hardware operations."""
        self.previous_device = DefaultDeviceType.get_device_type()
        DefaultDeviceType.set_device_type("cpu")
        self.addCleanup(DefaultDeviceType.set_device_type, self.previous_device)
        # The default family delegates these four operations to NPU kernels.
        target = "hyper_parallel.components.modules.moe.grouped_experts.grouped_experts."
        for name, replacement in (
            ("moe_token_permute", cpu_token_permute),
            ("moe_token_unpermute", cpu_token_unpermute),
            ("grouped_matmul", cpu_grouped_matmul),
            ("npu_swiglu", cpu_swiglu),
        ):
            self.enterContext(patch(target + name, replacement))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_standalone_default_and_nf_match_shared_autograd_reference(self):
        """Feature: MoonEP execution and replay.
        Description: Three forwards share Parameters and accumulate all contributions over two SGD updates.
        Expectation: The asserted numerical, ordering, ownership and admission contracts hold.
        """
        for backend in ("collective_autograd", "collective_managed"):
            for replay in (False, True):
                with self.subTest(backend=backend, replay=replay):
                    model, reference = make_loop_models(backend, replay=replay)
                    prepare_module_runtimes(model)
                    identities = tuple(id(p) for p in model.parameters())
                    self.assertEqual(len(identities), 3)
                    service = model.experts.ep_context.execution_service
                    for step in range(2):
                        generator = torch.Generator().manual_seed(317 + step)
                        inputs = torch.randn(7, 8, generator=generator).requires_grad_()
                        expected_inputs = inputs.detach().clone().requires_grad_()
                        output, expected = model(inputs), reference(expected_inputs)
                        torch.testing.assert_close(output, expected, rtol=1.0e-5, atol=1.0e-6)
                        if service is not None:
                            self.assertEqual([key.layer for key in service.trace], [0, 0, 0])
                            self.assertEqual(len({key.invocation for key in service.trace}), 3)
                            self.assertEqual(len({id(pair[0]) for pair in service.executions.values()}), 1)
                        output.square().sum().backward()
                        expected.square().sum().backward()
                        torch.testing.assert_close(inputs.grad, expected_inputs.grad, rtol=2.0e-5, atol=2.0e-6)
                        actual_params = (model.experts.gate_up_proj, model.experts.down_proj, model.router)
                        expected_params = (
                            reference.experts.gate_up_proj,
                            reference.experts.down_proj,
                            reference.router,
                        )
                        for actual_param, expected_param in zip(actual_params, expected_params):
                            torch.testing.assert_close(actual_param.grad, expected_param.grad, rtol=3.0e-5, atol=3.0e-6)
                        if service is not None:
                            service.finish_step()
                            self.assertFalse(service.executions)
                            self.assertFalse(service.weight_leases)
                        with torch.no_grad():
                            for actual_param, expected_param in zip(actual_params, expected_params):
                                actual_param.add_(actual_param.grad, alpha=-0.01)
                                expected_param.add_(expected_param.grad, alpha=-0.01)
                                torch.testing.assert_close(actual_param, expected_param, rtol=1.0e-5, atol=1.0e-6)
                                actual_param.grad = expected_param.grad = None
                        self.assertEqual(tuple(id(p) for p in model.parameters()), identities)
                    close_module_runtimes(model)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_nf_fsdp_hook_rejects_second_live_original_call(self):
        """Feature: MoonEP execution and replay.
        Description: The real input hook rejects loop reuse before backward, independent of device setup.
        Expectation: The asserted numerical, ordering, ownership and admission contracts hold.
        """
        model, _ = make_loop_models("collective_managed")
        prepare_module_runtimes(model)
        member = model.experts
        service = member.ep_context.execution_service
        hook = make_module_hook_owner(member.execution_binding, service)
        hidden, ids, scores = torch.ones(3, 8), torch.tensor([[0, 1]] * 3), torch.ones(3, 2)
        hook.fsdp_pre_forward(None, (hidden, ids, scores), {})
        first = service.forward_inputs.pop(0)[0]
        service.executions[first] = member.execution_binding, object()
        with self.assertRaisesRegex(RuntimeError, "backward before reusing"):
            hook.fsdp_pre_forward(None, (hidden, ids, scores), {})

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_native_policy_rejects_repeated_registered_module(self):
        """Feature: MoonEP execution and replay.
        Description: One registered module does not admit a second original F before controlled B.
        Expectation: The asserted numerical, ordering, ownership and admission contracts hold.
        """
        policy = MegakernelExecutionPolicy()
        executor = SimpleNamespace(layer=0)
        key = ExecutionKey(0, 2, 0)
        service = SimpleNamespace(executors=[executor], version=0, sequence=2, trace=[ExecutionKey(0, 1, 0), key])
        header = policy.forward_header(service, executor, key, failed=False)
        self.assertEqual(header[-1], 1)
        with self.assertRaisesRegex(RuntimeError, "rank-consistent order"):
            policy.admit_forward_headers(service, torch.tensor([header], dtype=torch.int64))
        self.assertTrue(policy.poisoned)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_whole_region_replays_repeated_expert_and_router_over_two_updates(self):
        """Feature: MoonEP execution and replay.
        Description: One whole region contains three calls, including a repeated binding/router.
        Expectation: The asserted numerical, ordering, ownership and admission contracts hold.
        """

        def run(whole):
            first, _ = make_loop_models("collective_managed")
            second, _ = make_loop_models("collective_managed")
            model = torch.nn.Sequential(first.block, second.block, first.block)
            prepare_module_runtimes(model)
            service = first.experts.ep_context.execution_service
            self.assertIs(service, second.experts.ep_context.execution_service)
            if whole:
                model = wrap_moonep_checkpoint(model)
            # Keep CPU SGD from probing the installed NPU foreach capabilities.
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01, foreach=False)
            results = []
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                x = torch.randn(6, 8, generator=torch.Generator().manual_seed(900 + step)).requires_grad_()
                output = model(x)
                output.square().sum().backward()
                results.append(
                    [
                        output.detach().clone(),
                        x.grad.clone(),
                        *(parameter.grad.clone() for parameter in model.parameters()),
                    ]
                )
                service.finish_step()
                self.assertFalse(service.replay_released)
                self.assertFalse(service.weight_leases)
                self.assertLessEqual(service.statistics["max_live_weight_leases"], 2)
                optimizer.step()
            self.assertEqual(service.statistics["plans"], 6)
            self.assertEqual(service.statistics["recomputations"], 6 if whole else 0)
            close_module_runtimes(model)
            return results

        for actual_step, expected_step in zip(run(True), run(False)):
            for actual, expected in zip(actual_step, expected_step):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
