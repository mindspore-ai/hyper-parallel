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
from types import SimpleNamespace

import torch

from hyper_parallel.components.modules import (
    FamilyShardingContext, MLP, SiTUMLPModule, SwiGLUMLP, get_family_build_info,
)
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.family_layout import collect_owned_layouts
from hyper_parallel.models.replacement import (
    ModuleReplacementRequest, apply_module_replacements, compile_module_replacements,
)


class _SeparateSource(torch.nn.Module):
    """Expose the independent-projection forward signature used by source models."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run gate and up projections before applying the source activation."""
        gate, up = (self.get_submodule(name)(hidden_states) for name in ("w1", "w3"))
        activated = self.get_submodule("act_fn")(torch.cat((gate, up), dim=-1))
        return self.get_submodule("w2")(activated)


class TestSiTUMLP(unittest.TestCase):
    """Compare public activation equations and retained optimizer matrix identities."""

    def test_source_adoption_preserves_three_matrices_and_activation_gradients(self) -> None:
        """The adopted family keeps state keys and matches an independent saturated-gate expression."""
        config = SimpleNamespace(hidden_size=8, intermediate_size=12, hidden_act="situ", mlp_bias=False,
                                 activation_situ_beta=1.5, activation_situ_linear_beta=2.0)
        source = MLP(config=config, activation="situ")
        member = MLP(module=source, activation="situ")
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

    def test_replacement_keeps_w1_w2_w3_state_and_situ_layout(self) -> None:
        """Choose SiTU through replacement arguments and retain its CP layout provider."""
        config = SimpleNamespace(hidden_size=8, intermediate_size=12, hidden_act="situ", mlp_bias=False)
        direct = MLP(config=config, activation="situ", state_layout="w1_w3_w2")
        self.assertIs(type(direct), SiTUMLPModule)
        expected_keys = ("w1.weight", "w2.weight", "w3.weight")
        self.assertEqual(tuple(direct.state_dict()), expected_keys)

        source = _SeparateSource()
        source.config = config
        for name, child in direct.named_children():
            source.add_module(name, child)
        model = torch.nn.Sequential(source)
        request = ModuleReplacementRequest(match=("0",), target=MLP, kwargs={"activation": "situ"})
        context = {"cp_size": 2}
        plan = compile_module_replacements(model, defaults=(request,))
        model, _ = apply_module_replacements(model, plan, context=context)
        member = model[0]
        self.assertEqual(tuple(member.state_dict()), expected_keys)
        for key in expected_keys:
            self.assertIs(member.get_parameter(key), source.get_parameter(key))
        values = torch.randn(2, 3, 8, dtype=torch.bfloat16)
        model.bfloat16()
        gate, up = source.w1(values).float(), source.w3(values).float()
        expected = source.w2((gate.tanh() * gate.sigmoid() * up).to(values.dtype))
        torch.testing.assert_close(member(values), expected, rtol=0, atol=0)

        layout_context = FamilyShardingContext(("cp",), {"cp": 2, "tp": 1}, {})
        layout = collect_owned_layouts(model, layout_context).specs["0"]
        self.assertEqual(layout.params, {key: {"cp": Replicate()} for key in expected_keys})
        self.assertEqual(layout.in_dst["hidden_states"], {"cp": Shard(1)})
        tp_context = FamilyShardingContext(("tp",), {"cp": 1, "tp": 2}, {}, sequence_parallel=True)
        layout = collect_owned_layouts(model, tp_context).specs["0"]
        self.assertEqual(layout.params, {
            "w1.weight": {"tp": Shard(0)}, "w3.weight": {"tp": Shard(0)}, "w2.weight": {"tp": Shard(1)},
        })

    def test_activation_shares_one_family_with_member_sharding(self) -> None:
        """Use the same registration and a layout provider for each activation."""
        config = SimpleNamespace(hidden_size=8, intermediate_size=12, bias=False)
        swiglu = SwiGLUMLP(config=config, state_layout="separate")
        situ = MLP(config=config, activation="situ")
        swiglu_info, situ_info = (get_family_build_info(member) for member in (swiglu, situ))
        self.assertIs(swiglu_info.resolved.family, situ_info.resolved.family)
        self.assertIsNotNone(swiglu_info.resolved.sharding)
        self.assertIsNotNone(situ_info.resolved.sharding)
        with self.assertRaisesRegex(ValueError, "Unsupported SiTU state_layout"):
            MLP(config=config, activation="situ", state_layout="linear_fc")
