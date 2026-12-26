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
"""Separate-matrix SiTU ownership, activation gradients and supported topology."""

import unittest
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace

import torch

from hyper_parallel.components.modules import MLP, SiTUMLPModule
from hyper_parallel.components.modules.mlp.mlp_family import mlp_sharding, validate_mlp_layout
from hyper_parallel.components.modules.module_family import FamilyRequest, FamilyShardingContext, build_family
from hyper_parallel.components.modules.module_family import get_family_build_info, get_module_family, resolve_family
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.mesh import LogicalDeviceMesh
from hyper_parallel.models.replacement import (
    ModuleReplacementRequest, apply_module_replacements, compile_module_replacements,
)
from hyper_parallel.models.module_build import prepare_model_components


class TestSiTUMLP(unittest.TestCase):
    """Compare public activation equations and retained optimizer matrix identities."""

    def test_source_adoption_preserves_three_matrices_and_activation_gradients(self) -> None:
        """Feature: SiTU source ownership and precision.
        Description: Adopt separate source projections and compare an independent saturation formula.
        Expectation: State keys, parameter identities, outputs and gradients are preserved.
        """
        config = SimpleNamespace(hidden_size=8, intermediate_size=12, hidden_act="situ", mlp_bias=False,
                                 activation_situ_beta=1.5, activation_situ_linear_beta=2.0)
        source = MLP(config=config)
        member = MLP(module=source)
        self.assertEqual(tuple(member.state_dict()), tuple(source.state_dict()))
        for name, parameter in source.named_parameters():
            self.assertIs(member.get_parameter(name), parameter)
        values = torch.randn(2, 3, 8, requires_grad=True)
        gate, up = source.gate_proj(values).float(), source.up_proj(values).float()
        expected = source.down_proj(1.5 * torch.tanh(gate / 1.5) * torch.sigmoid(gate)
                                    * (2.0 * torch.tanh(up / 2.0)))
        actual = member(x=values)
        torch.testing.assert_close(actual, expected)
        parameters = (values, *tuple(member.parameters()))
        expected_gradients = torch.autograd.grad(expected.square().sum(), parameters)
        actual_gradients = torch.autograd.grad(actual.square().sum(), parameters)
        for gradient, target in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(gradient, target)

    @staticmethod
    def _config(state_layout: str = "gate_up_down") -> SimpleNamespace:
        return SimpleNamespace(hidden_size=8, intermediate_size=12, hidden_act="situ", mlp_bias=True,
                               activation_situ_beta=1.5, activation_situ_linear_beta=2.0,
                               mlp_state_layout=state_layout)

    def test_one_family_and_configured_activation_paths(self) -> None:
        """Feature: Canonical MLP family selection.
        Description: Select activations from configuration through the callable and family name.
        Expectation: Both entry forms select the declared activation within the same family.
        """
        swiglu_config = SimpleNamespace(hidden_size=8, intermediate_size=12, bias=False, hidden_act="silu")
        swiglu = MLP(config=swiglu_config)
        family = get_family_build_info(swiglu).resolved.family
        self.assertEqual(family.name, "mlp")
        self.assertIs(family.baseline, MLP)
        self.assertEqual(len(family.variants), 2)
        for activation, config in (
            ("swiglu", swiglu_config),
            ("swiglu", SimpleNamespace(hidden_size=8, intermediate_size=12, bias=False, hidden_act="swiglu")),
            ("situ", self._config()),
        ):
            for member in (MLP(config=config), build_family("mlp", config=config)):
                info = get_family_build_info(member)
                self.assertIs(info.resolved.family, family)
                self.assertIs(info.request.target, MLP)
                self.assertEqual(info.resolved.selectors["activation"], activation)
                self.assertEqual(info.resolved.variant, activation)
            self.assertEqual(resolve_family(FamilyRequest(MLP, {"config": config})).variant, activation)
        self.assertIs(get_module_family(MLP), family)
        package = import_module("hyper_parallel.components.modules.mlp")
        implementation = import_module("hyper_parallel.components.modules.mlp.situ_mlp")
        self.assertIs(package.MLP, MLP)
        self.assertIs(package.SiTUMLPModule, implementation.SiTUMLPModule)
        self.assertIs(package.SiTUActivation, implementation.SiTUActivation)

    def test_replacement_preserves_both_layouts_and_bf16_gradients(self) -> None:
        """Feature: SiTU replacement through the unified factory.
        Description: Replace each state layout in FP32 and BF16, including an independently frozen bias.
        Expectation: Source projection identities, state order, outputs and all gradients match.
        """
        for layout in ("gate_up_down", "w1_w3_w2"):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(layout=layout, dtype=dtype):
                    source = MLP(config=self._config(layout)).to(dtype=dtype)
                    source.eval()
                    gate, up, down = source.projection_names
                    source.get_submodule(up).bias.requires_grad_(False)
                    reference = deepcopy(source)
                    model = torch.nn.Sequential(source)
                    request = ModuleReplacementRequest(("0",), MLP)
                    plan = compile_module_replacements(model, defaults=(request,))
                    model, _ = apply_module_replacements(model, plan)
                    member = model[0]
                    self.assertIs(type(member), SiTUMLPModule)
                    self.assertFalse(member.training)
                    self.assertEqual(tuple(member.state_dict()), tuple(source.state_dict()))
                    for name, parameter in source.named_parameters():
                        self.assertIs(member.get_parameter(name), parameter)
                    values = torch.randn(2, 3, 8, dtype=dtype, requires_grad=True)
                    other = values.detach().clone().requires_grad_()
                    projected_gate = reference.get_submodule(gate)(other).float()
                    projected_up = reference.get_submodule(up)(other).float()
                    hidden = (1.5 * torch.tanh(projected_gate / 1.5) * torch.sigmoid(projected_gate)
                              * (2.0 * torch.tanh(projected_up / 2.0)))
                    expected = reference.get_submodule(down)(hidden.to(dtype))
                    actual = member(x=values)
                    torch.testing.assert_close(actual, source(x=values), atol=0, rtol=0)
                    tolerance = {"atol": 2e-2, "rtol": 2e-2} if dtype == torch.bfloat16 else {
                        "atol": 2e-6, "rtol": 2e-5,
                    }
                    torch.testing.assert_close(actual, expected, **tolerance)
                    actual.float().square().sum().backward()
                    expected.float().square().sum().backward()
                    torch.testing.assert_close(values.grad, other.grad, **tolerance)
                    for name, parameter in member.named_parameters():
                        torch.testing.assert_close(parameter.grad, reference.get_parameter(name).grad, **tolerance)

    def test_shared_sharding_validates_aliases_and_parameter_roles(self) -> None:
        """Feature: Shared MLP layout validation.
        Description: Build biased SiTU CP layouts for both state conventions and apply invalid overrides.
        Expectation: Parameters replicate, tokens shard on CP and incompatible overrides fail.
        """
        for state_layout in ("gate_up_down", "w1_w3_w2"):
            module = MLP(config=self._config(state_layout))
            context = FamilyShardingContext(("cp",), {"tp": 1, "cp": 2}, {})
            layout = mlp_sharding(module=module, module_fqn="", member=None, context=context)
            self.assertEqual(layout.params, {name: {"cp": Replicate()} for name, _ in module.named_parameters()})
            self.assertEqual(layout.in_src, {name: {"cp": Shard(1)} for name in ("hidden_states", "x")})
            self.assertEqual(layout.out_src, layout.out_dst)
            validate_mlp_layout(module=module, sharding=layout, context=context)
            layout.in_src["x"]["cp"] = Replicate()
            with self.assertRaisesRegex(ValueError, "aliases must use the same layout"):
                validate_mlp_layout(module=module, sharding=layout, context=context)
            layout = mlp_sharding(module=module, module_fqn="", member=None, context=context)
            layout.params[f"{module.projection_names[0]}.weight"]["cp"] = Shard(0)
            with self.assertRaisesRegex(ValueError, "unsupported parameter layout"):
                validate_mlp_layout(module=module, sharding=layout, context=context)

    def test_situ_tp_layouts_and_bias_deferral(self) -> None:
        """Feature: SiTU tensor parallelism.
        Description: Plan both state layouts under TP2/CP2 with and without sequence parallelism.
        Expectation: Gate/up rows and down columns pair with correct token layouts and deferred down bias.
        """
        for state_layout in ("gate_up_down", "w1_w3_w2"):
            for sequence_parallel in (False, True):
                for bias in (False, True):
                    config = self._config(state_layout)
                    config.mlp_bias = bias
                    member = MLP(config=config, context={"tp_size": 2, "cp_size": 2})
                    plan = ShardingPlanner().plan(member, LogicalDeviceMesh(("cp", "tp"), (2, 2)),
                                                  tp_size=2, cp_size=2, sequence_parallel=sequence_parallel)
                    layout = plan.modules[""]
                    gate, up, down = member.projection_names
                    for name in (gate, up):
                        self.assertEqual(layout.params[f"{name}.weight"], {"cp": Replicate(), "tp": Shard(0)})
                    self.assertEqual(layout.params[f"{down}.weight"], {"cp": Replicate(), "tp": Shard(1)})
                    self.assertEqual(layout.out_src, {"output": {"cp": Shard(1), "tp": Partial()}})
                    tokens = {"cp": Shard(1), "tp": Shard(1) if sequence_parallel else Replicate()}
                    self.assertEqual(layout.in_src, {name: tokens for name in ("hidden_states", "x")})
                    self.assertEqual(layout.out_dst, {"output": tokens})
                    self.assertEqual(getattr(layout, "_deferred_bias_params"), (f"{down}.bias",) if bias else ())

    def test_situ_tp_rejects_nondivisible_intermediate_width(self) -> None:
        """Feature: Balanced SiTU parameter sharding.
        Description: Plan an intermediate width that is not divisible by TP2.
        Expectation: Planning rejects the layout before parameter localization.
        """
        config = self._config()
        config.intermediate_size = 13
        member = MLP(config=config, context={"tp_size": 2})
        with self.assertRaisesRegex(ValueError, "intermediate size must be divisible"):
            ShardingPlanner().plan(member, LogicalDeviceMesh(("tp",), (2,)), tp_size=2)

    def test_meta_materialization_and_invalid_selections(self) -> None:
        """Feature: Explicit MLP activation contracts.
        Description: Materialize SiTU from meta and request unsupported activation or state combinations.
        Expectation: Valid members initialize and incompatible selections fail before execution.
        """
        with torch.device("meta"):
            member = MLP(config=self._config("w1_w3_w2"))
        member.to_empty(device="cpu")
        member.reset_parameters()
        self.assertTrue(torch.isfinite(member(torch.randn(2, 8))).all())
        for activation in (None, "gelu", "unknown", 1):
            config = self._config()
            config.hidden_act = activation
            with self.assertRaisesRegex(ValueError, "MLP requires hidden_act"):
                MLP(config=config)
        with self.assertRaisesRegex(ValueError, "MLP requires hidden_act"):
            MLP(config=SimpleNamespace(hidden_size=8, intermediate_size=12, bias=False))
        with self.assertRaisesRegex(ValueError, "SwiGLU MLP uses"):
            MLP(config=SimpleNamespace(hidden_act="silu", mlp_state_layout="w1_w3_w2"))
        with self.assertRaisesRegex(ValueError, "SiTU MLP supports"):
            MLP(config=self._config("unknown"))
        self.assertEqual(resolve_family(FamilyRequest(MLP, {}), config=self._config()).variant, "situ")

    def test_public_mlp_rejects_activation_and_layout_overrides(self) -> None:
        """Feature: Model-owned MLP semantics.
        Description: Supply the removed public keywords through callable and string construction.
        Expectation: Neither path can override the model's activation or parameter naming.
        """
        for arguments in ({"activation": "swiglu"}, {"state_layout": "w1_w3_w2"}):
            with self.subTest(arguments=arguments):
                with self.assertRaises(TypeError):
                    MLP(config=self._config(), **arguments)
                with self.assertRaisesRegex(TypeError, "unknown replacement arguments"):
                    build_family("mlp", config=self._config(), **arguments)

    def test_situ_preparation_retains_configured_member_and_source_names(self) -> None:
        """Feature: Configuration-derived selection throughout model preparation.
        Description: Prepare direct and adopted w1/w3/w2 members for a TP2 job.
        Expectation: Preparation retains SiTU, matrix identities and the actual source naming.
        """
        for adopted in (False, True):
            with self.subTest(adopted=adopted):
                source = MLP(config=self._config("w1_w3_w2"))
                if adopted:
                    # Existing source keys take precedence over a naming preference in config.
                    source.config.mlp_state_layout = "gate_up_down"
                    source = MLP(module=source)
                parameters = dict(source.named_parameters())
                model, _ = prepare_model_components(torch.nn.Sequential(source), {"tp_size": 2})
                self.assertIs(model[0], source)
                self.assertEqual(get_family_build_info(model[0]).resolved.variant, "situ")
                self.assertEqual(model[0].projection_names, ("w1", "w3", "w2"))
                for name, parameter in model[0].named_parameters():
                    self.assertIs(parameter, parameters[name])
