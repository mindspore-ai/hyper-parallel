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
"""Public module-family selection, parameter identity and binder contracts for EPLB."""

from types import SimpleNamespace
import unittest

from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import EPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.ep.eplb_grouped_experts import EPLBGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from hyper_parallel.distributed.expert_parallel.ep_context import EPContext
from hyper_parallel.distributed.expert_parallel.eplb_context import EPLBContext
from hyper_parallel.distributed.expert_parallel.moonep_context import MoonEPContext
from hyper_parallel.distributed.module_binding import _build_ep_context
from hyper_parallel.trainer.config.resolver import resolve_config



class TestEPLBGroupedExperts(unittest.TestCase):
    """Exercise actual family construction and the declared EP binding."""

    def setUp(self) -> None:
        """Create canonical expert dimensions for each case."""
        self.config = GroupedExpertsConfig(4, 8, 12, num_layers=2)

    def test_selection_and_checkpoint_identity(self) -> None:
        """Feature: Family parameter ownership.
        Description: Select and reselect EPLB from canonical experts.
        Expectation: Parameter identity and checkpoint keys are preserved.
        """
        baseline = GroupedExperts(config=self.config)
        selected = GroupedExperts(module=baseline, context={"ep_size": 2}, enable_expert_relocation=True)
        self.assertIs(type(selected), EPLBGroupedExperts)
        self.assertIs(selected.gate_up_proj, baseline.gate_up_proj)
        self.assertIs(selected.down_proj, baseline.down_proj)
        self.assertEqual(list(selected.state_dict()), ["gate_up_proj", "down_proj"])
        ordinary = GroupedExperts(module=selected, context={"ep_size": 2})
        self.assertIs(type(ordinary), EPGroupedExperts)
        self.assertIs(ordinary.gate_up_proj, baseline.gate_up_proj)
        self.assertEqual(set(ordinary.state_dict()), set(selected.state_dict()))

    def test_yaml_resolver_and_binding(self) -> None:
        """Feature: YAML and EP binder.
        Description: Build the public family target and bind the selected context.
        Expectation: EPLB options reach the job context and mismatches are rejected.
        """
        resolved = resolve_config({
            "model": {"_target_": "torch.nn.Identity"},
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.01},
            "plan_overrides": [{"match": "experts", "replace": {
                "kind": "module", "implementation": {
                    "_target_": "hyper_parallel.components.modules.GroupedExperts",
                    "enable_expert_relocation": True,
                },
            }}],
        })
        request = resolved.plan_overrides[0].replace.implementation
        selected = request.build(module=GroupedExperts(config=self.config), context={"ep_size": 2})
        self.assertIs(type(selected), EPLBGroupedExperts)
        mesh = SimpleNamespace(ndim=1, size=lambda: 2, get_local_rank=lambda: 0)
        spec = selected.parallel_module_spec()
        self.assertEqual(spec.protocol, "grouped_experts.slots.ep")
        context = _build_ep_context(SimpleNamespace(axis_mesh=lambda _name: mesh), spec)
        self.assertIsInstance(context, EPLBContext)
        selected.bind_parallel(SimpleNamespace(mesh_binding=None, ep_context=context))
        self.assertIs(selected.ep_context, context)
        with self.assertRaisesRegex(ValueError, "EPLBContext"):
            selected.bind_parallel(SimpleNamespace(mesh_binding=None, ep_context=MoonEPContext(mesh, num_experts=4)))
        with self.assertRaisesRegex(ValueError, "EPLBContext"):
            selected.bind_parallel(SimpleNamespace(mesh_binding=None, ep_context=EPContext(mesh, num_experts=4)))
        ordinary = GroupedExperts(config=self.config, context={"ep_size": 2})
        with self.assertRaisesRegex(ValueError, "EP context"):
            ordinary.bind_parallel(SimpleNamespace(mesh_binding=None, ep_context=context))

    def test_invalid_combinations(self) -> None:
        """Feature: EPLB configuration validation.
        Description: Build invalid selectors, combinations and relocation cadence.
        Expectation: Errors are raised before communication.
        """
        with self.assertRaisesRegex(TypeError, "must be bool"):
            GroupedExperts(config=self.config, context={"ep_size": 2}, enable_expert_relocation="true")
        for options in ({"enable_expert_relocation": True, "moonep": True},
                        {"enable_expert_relocation": True, "megakernel": True},
                        {"enable_expert_relocation": True, "use_mxfp8": True},
                        {"print_expert_load": True, "weight_format": "mxfp4", "act_format": "mxfp8"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                GroupedExperts(config=self.config, context={"ep_size": 2}, **options)
        with self.assertRaises(ValueError):
            GroupedExperts(config=self.config, enable_expert_relocation=True)
        for frequency in (-1, True, 1.5):
            with self.subTest(frequency=frequency), self.assertRaisesRegex(ValueError, "freq"):
                GroupedExperts(config=self.config, context={"ep_size": 2}, enable_expert_relocation=True,
                               expert_relocation_freq=frequency)
        observed = GroupedExperts(config=self.config, context={"ep_size": 2}, print_expert_load=True)
        self.assertIs(type(observed), EPLBGroupedExperts)
        self.assertFalse(observed.parallel_module_spec().options["enable_expert_relocation"])
        self.assertTrue(observed.parallel_module_spec().options["print_expert_load"])
