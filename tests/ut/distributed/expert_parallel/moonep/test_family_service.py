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
"""Family parameter ownership and service borrowing on CPU."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts import MoonEPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from hyper_parallel.distributed.expert_parallel.moonep_context import MoonEPContext
from hyper_parallel.distributed.expert_parallel.moonep.execution_lifecycle import ExecutionKey
from tests.common.moonep.hook_owner import make_module_hook_owner
from hyper_parallel.components.modules.megakernel_utils import prepare_module_runtimes, close_module_runtimes


class TestFamilyService(unittest.TestCase):
    """Prove model-owned parameters survive service setup and group close."""

    def test_shared_service_keeps_parameter_identity_and_closes_once(self):
        config = GroupedExpertsConfig(4, 8, 4, num_layers=1, top_k=2, routing_weight_mode="output")
        mesh = SimpleNamespace(ndim=1, size=lambda: 2, get_local_rank=lambda: 0, get_group=lambda: None)
        model = torch.nn.ModuleList(
            [
                MoonEPGroupedExperts(config=config, execution_backend="collective_managed", overlap_shared_expert=False)
                for _ in range(2)
            ]
        )
        for member in model:
            member.ep_context = MoonEPContext(mesh, num_experts=4, overlap_shared_expert=False)
        parameters = tuple(model.parameters())
        state_keys = tuple(model.state_dict())
        service = Mock()
        path = "hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts"
        with patch(
            path + ".CollectiveExpertBinding", side_effect=lambda *a, **k: SimpleNamespace(prefetch_depth=1)
        ), patch(path + ".MoonEPExecutionService", return_value=service) as constructor:
            prepare_module_runtimes(model)
        constructor.assert_called_once()
        self.assertTrue(all(before is after for before, after in zip(parameters, model.parameters())))
        self.assertEqual(state_keys, tuple(model.state_dict()))
        self.assertIs(model[0].ep_context.execution_service, model[1].ep_context.execution_service)
        model[1].close_runtime()
        service.close.assert_not_called()
        close_module_runtimes(model)
        close_module_runtimes(model)
        service.close.assert_called_once()

    def test_restoration_hook_normalizes_family_keyword_aliases(self):
        member = MoonEPGroupedExperts(config=GroupedExpertsConfig(4, 8, 4, num_layers=1))
        hidden, ids, scores = torch.ones(2, 8), torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1)
        key = ExecutionKey(0, 0, 0)
        executor = SimpleNamespace(owner=member, layer=0)
        runtime = SimpleNamespace(forward_inputs={}, executions={}, create_execution_key=lambda _: key)
        extension = make_module_hook_owner(executor, runtime)
        extension.fsdp_pre_forward(None, (hidden,), {"top_k_index": ids, "top_k_weights": scores})
        self.assertIs(runtime.forward_inputs[0][1][1], ids)
        self.assertIs(runtime.forward_inputs[0][1][2], scores)
