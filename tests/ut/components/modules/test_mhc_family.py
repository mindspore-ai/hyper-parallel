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
"""mHC family construction, state and portable execution regression."""
import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch

from examples.torch.module_family.config import MHCPreConfig, MHCPostConfig, MegaMhcConfig, PipelinedMhcConfig
from hyper_parallel.components.modules import (
    MHCPre, MHCPost, MegaMhc, PipelinedMhc, get_family_build_info,
    MhcPreModule, MhcPostModule, PipelinedMhcModule,
)
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.replacement import ModuleReplacementSpec
from hyper_parallel.components.modules.module_family import FamilyShardingContext
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache, init_device_mesh
from hyper_parallel.core.dtensor.placement_types import Partial, Replicate, Shard
from hyper_parallel.distributed import ShardingPlanner
from hyper_parallel.distributed._builder.family_layout import collect_owned_layouts, validate_owned_layouts


class TestMHCFamily(unittest.TestCase):
    """Verify the three distinct component contracts."""

    @staticmethod
    def _layout_cases(use_gamma: bool) -> tuple:
        """Build each public boundary with explicit parameter and port expectations."""
        pre_params = {"phi.weight", "branch_alpha", "branch_beta"}
        pipe_params = {"fn", "base", "scale"}
        if use_gamma:
            pre_params.add("norm_gamma")
            pipe_params.add("input_norm.weight")
        return (
            (MHCPre(config=MHCPreConfig(4, 16, use_gamma=use_gamma)), pre_params,
             ("x",), ("h_in", "h_post", "h_res", "residual")),
            (MHCPost(config=MHCPostConfig(4)), set(), ("x", "residual", "h_post", "h_res"), ("output",)),
            (PipelinedMhc(config=SimpleNamespace(**vars(PipelinedMhcConfig(4, 16)), use_gamma=use_gamma)), pipe_params,
             ("hidden_streams",), ("pre", "post", "residual")),
            (MegaMhc(config=MegaMhcConfig(16)), {"phi", "alpha", "bias", "norm_weight"},
             ("previous_output", "residual", "previous_pre_mix", "previous_post_mix", "previous_residual_mix"),
             ("updated", "pre", "post", "mixing", "block_input")),
        )

    def test_all_families_own_parameters_and_token_ports(self) -> None:
        """All boundaries retain complete features under CP, TP and sequence parallelism."""
        for use_gamma in (False, True):
            for member, params, inputs, outputs in self._layout_cases(use_gamma):
                model = torch.nn.Sequential(member)
                for tp, cp, sp in ((1, 1, False), (2, 1, False), (2, 1, True),
                                   (1, 2, False), (2, 2, False), (2, 2, True)):
                    with self.subTest(member=type(member).__name__, gamma=use_gamma, tp=tp, cp=cp, sp=sp):
                        context = FamilyShardingContext(("tp", "cp"), {"tp": tp, "cp": cp}, {}, sp)
                        owned = collect_owned_layouts(model, context)
                        spec = owned.specs["0"]
                        tokens = {"tp": Shard(1) if tp > 1 and sp else Replicate(),
                                  "cp": Shard(1) if cp > 1 else Replicate()}
                        self.assertEqual(set(spec.params), params)
                        self.assertEqual(owned.owned_names, set(dict(model.named_parameters())))
                        self.assertEqual(spec.params, dict.fromkeys(params, {"tp": Replicate(), "cp": Replicate()}))
                        self.assertEqual(spec.in_src, dict.fromkeys(inputs, tokens))
                        self.assertEqual(spec.in_dst, spec.in_src)
                        self.assertEqual(spec.out_src, dict.fromkeys(outputs, tokens))
                        self.assertEqual(spec.out_dst, spec.out_src)
                        self.assertEqual(spec.out_names, outputs)
                        self.assertEqual(owned.parallel["0"].binding_kind, "none")
                        validate_owned_layouts(model, SimpleNamespace(modules=owned.specs), owned, context)

    def test_all_families_validate_final_overrides(self) -> None:
        """Unsupported feature shards and coefficient ownership fail before execution."""
        context = FamilyShardingContext(("tp", "cp"), {"tp": 2, "cp": 2}, {}, True)
        for member, _, inputs, outputs in self._layout_cases(True):
            model = torch.nn.Sequential(member)
            owned = collect_owned_layouts(model, context)
            changes = [("in_dst", inputs[0], "tp", Replicate()),
                       ("in_src", inputs[-1], "tp", Shard(-1)),
                       ("out_src", outputs[-1], "cp", Replicate()),
                       ("out_dst", outputs[0], "cp", Partial())]
            changes.extend(("params", name, "tp", Shard(0)) for name in owned.specs["0"].params)
            for field, name, axis, placement in changes:
                with self.subTest(member=type(member).__name__, field=field, name=name):
                    layouts = deepcopy(owned.specs)
                    getattr(layouts["0"], field)[name][axis] = placement
                    if axis == "cp":
                        other = "out_dst" if field == "out_src" else "out_src"
                        getattr(layouts["0"], other)[name][axis] = placement
                    with self.assertRaisesRegex(ValueError, "MHC"):
                        validate_owned_layouts(model, SimpleNamespace(modules=layouts), owned, context)
            for field, name in (("in_dst", inputs[0]), ("out_src", outputs[0])):
                layouts = deepcopy(owned.specs)
                del getattr(layouts["0"], field)[name]
                with self.assertRaises(ValueError):
                    validate_owned_layouts(model, SimpleNamespace(modules=layouts), owned, context)
            layouts = deepcopy(owned.specs)
            layouts["0"].out_names = tuple(reversed(outputs)) if len(outputs) > 1 else ("wrong",)
            with self.assertRaisesRegex(ValueError, "MHC"):
                validate_owned_layouts(model, SimpleNamespace(modules=layouts), owned, context)
            if owned.specs["0"].params:
                layouts = deepcopy(owned.specs)
                layouts["0"].params.pop(next(iter(layouts["0"].params)))
                with self.assertRaisesRegex(ValueError, "required parameter ownership"):
                    validate_owned_layouts(model, SimpleNamespace(modules=layouts), owned, context)
            member.register_parameter("extra", torch.nn.Parameter(torch.ones(1)))
            with self.assertRaisesRegex(ValueError, "no declared sharding role"):
                collect_owned_layouts(model, context)

    def test_external_tp_ports_can_change_without_changing_computation(self) -> None:
        """The existing boundary executor may redistribute external TP token ports."""
        for sp in (False, True):
            context = FamilyShardingContext(("tp", "cp"), {"tp": 2, "cp": 2}, {}, sp)
            for member, _, _, _ in self._layout_cases(True):
                model = torch.nn.Sequential(member)
                owned = collect_owned_layouts(model, context)
                layouts = deepcopy(owned.specs)
                for field in ("in_src", "out_dst"):
                    for placements in getattr(layouts["0"], field).values():
                        placements["tp"] = Replicate() if sp else Shard(1)
                validate_owned_layouts(model, SimpleNamespace(modules=layouts), owned, context)

    def test_shifted_tp_port_overrides_fail_during_planning(self) -> None:
        """Torch and Mega advance reject token redistribution before any execution."""
        clear_device_mesh_cache()
        self.addCleanup(clear_device_mesh_cache)
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("tp",), rank_list=(0, 1), init_backend=False)
        config = SimpleNamespace(num_stream=4, hidden_size=8, sinkhorn_iters=20,
                                 hc_eps=1e-6, norm_eps=1e-6, use_gamma=False)
        ports = (("in_src", "hidden_streams"), ("out_dst", "pre"),
                 ("out_dst", "post"), ("out_dst", "residual"))
        for sp in (False, True):
            for mega in (False, True):
                config.optimized_modules = {"pipelined_mhc": {"shifted": True, "megakernel": mega}}
                model = torch.nn.Sequential(PipelinedMhc(config))
                plan = ShardingPlanner(derive=False).plan(model, mesh, tp_size=2, sequence_parallel=sp)
                self.assertEqual(plan.modules["0"].in_src, plan.modules["0"].in_dst)
                self.assertEqual(plan.modules["0"].out_src, plan.modules["0"].out_dst)
                for field, port in ports:
                    with self.subTest(sp=sp, mega=mega, field=field, port=port):
                        placement = Replicate() if sp else Shard(1)
                        override = deepcopy(plan.modules["0"])
                        getattr(override, field)[port]["tp"] = placement
                        with self.assertRaisesRegex(ValueError, "Shifted MHC.*unchanged TP"):
                            ShardingPlanner({"0": override}, derive=False).plan(
                                model, mesh, tp_size=2, sequence_parallel=sp,
                            )

    def test_model_owned_config(self):
        """Independent model configs retain direct and source construction validation."""
        settings = {"num_stream": 4, "hidden_size": 16, "sinkhorn_iters": 3,
                    "hc_eps": 1e-6, "norm_eps": 1e-6, "use_gamma": True}
        for factory in (MHCPre, MHCPost, PipelinedMhc):
            with self.subTest(factory=factory.__name__):
                member = factory(config=SimpleNamespace(**settings))
                self.assertIsNotNone(get_family_build_info(member))
                restored = factory(module=member)
                for name, parameter in member.named_parameters():
                    self.assertIs(parameter, restored.get_parameter(name))
                with self.assertRaises(ValueError):
                    factory(config=SimpleNamespace(**{**settings, "num_stream": 0}))
        with self.assertRaises(ValueError):
            MHCPre(config=SimpleNamespace(**{**settings, "hc_eps": float("nan")}))

    def test_build_source_and_prepare(self):
        """Source installation reuses parameters, buffers and frozen state."""
        for factory, config in (
            (MHCPre, MHCPreConfig(4, 16, use_gamma=True)),
            (MHCPost, MHCPostConfig(4)),
            (PipelinedMhc, PipelinedMhcConfig(4, 16)),
        ):
            with self.subTest(factory=factory.__name__):
                concrete = {MHCPre: MhcPreModule, MHCPost: MhcPostModule,
                            PipelinedMhc: PipelinedMhcModule}[factory]
                source = concrete(config=config)
                source.eval()
                source.requires_grad_(False)
                weights = dict(source.named_parameters())
                model = torch.nn.Sequential(source)
                context = {"module_replacements": (ModuleReplacementSpec(("0",), factory),)}
                model, _ = prepare_model_components(model, context)
                self.assertFalse(model[0].training)
                for name, parameter in model[0].named_parameters():
                    self.assertIs(parameter, weights[name])
                    self.assertFalse(parameter.requires_grad)
                self.assertEqual(get_family_build_info(model[0]).origin, "replacement")
                prepare_model_components(model, context)

    def test_meta_reset_and_checkpoint(self):
        """Meta construction resets owned parameters and restores direct state."""
        for factory, config in (
            (MHCPre, MHCPreConfig(4, 16)),
            (MHCPre, MHCPreConfig(4, 16, use_gamma=True)),
            (PipelinedMhc, PipelinedMhcConfig(4, 16)),
        ):
            with self.subTest(factory=factory.__name__):
                with torch.device("meta"):
                    member = factory(config=config)
                member.to_empty(device="cpu")
                member.reset_parameters()
                restored = factory(config=config)
                restored.load_state_dict(member.state_dict())
                for name, parameter in member.named_parameters():
                    self.assertTrue(torch.isfinite(parameter).all())
                    torch.testing.assert_close(parameter, restored.state_dict()[name])

    def test_coefficients_and_post_backward(self):
        """Portable coefficient/post composition preserves gradients and checkpoint state."""
        member = PipelinedMhc(config=PipelinedMhcConfig(4, 16, sinkhorn_iters=3))
        reference = PipelinedMhc(config=PipelinedMhcConfig(4, 16, sinkhorn_iters=3))
        reference.load_state_dict(member.state_dict())
        x = torch.randn(2, 3, 4, 16, requires_grad=True)
        rx = x.detach().clone().requires_grad_()
        actual, expected = member(x), reference(rx)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)
        sum(t.square().sum() for t in actual).backward()
        sum(t.square().sum() for t in expected).backward()
        torch.testing.assert_close(x.grad, rx.grad)
        for p, q in zip(member.parameters(), reference.parameters()):
            torch.testing.assert_close(p.grad, q.grad)
        post = MHCPost(config=MHCPostConfig(4))
        output = torch.randn(2, 3, 16, requires_grad=True)
        residual = torch.randn(2, 3, 64, requires_grad=True)
        h_post, h_res = actual[1].detach(), actual[2].detach()
        combined = post(output, residual, h_post, h_res)
        independent = h_post.unsqueeze(-1) * output.unsqueeze(-2)
        independent = independent + torch.einsum("bsij,bsih->bsjh", h_res, residual.unflatten(-1, (4, 16)))
        torch.testing.assert_close(combined, independent.flatten(2))
        combined.sum().backward()
        self.assertIsNotNone(output.grad)
        self.assertIsNotNone(residual.grad)

    def test_invalid_config(self):
        """Reject non-finite epsilons and ambiguous construction sources."""
        for values in ((0, 16), (True, 16), (4, 0)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                MHCPreConfig(*values)
        with self.assertRaises(ValueError):
            PipelinedMhcConfig(4, 16, hc_eps=float("nan"))
        with self.assertRaises(ValueError):
            MHCPost(config=MHCPostConfig(4), module=MHCPost(config=MHCPostConfig(4)))

    def test_owned_layout_covers_normalization_and_cp_sp_tokens(self) -> None:
        """Default ownership includes child scales and follows CP/SP without splitting coefficient matrices."""
        for sequence_parallel in (False, True):
            with self.subTest(sequence_parallel=sequence_parallel):
                member = PipelinedMhc(config=PipelinedMhcConfig(4, 16))
                model = torch.nn.Sequential(member)
                context = FamilyShardingContext(
                    ("tp", "cp", "ep"), {"tp": 2, "cp": 2, "ep": 1}, {}, sequence_parallel,
                )
                owned = collect_owned_layouts(model, context)
                spec = owned.specs["0"]
                self.assertEqual(set(spec.params), set(dict(member.named_parameters())))
                self.assertIn("input_norm.weight", spec.params)
                for placements in spec.params.values():
                    self.assertTrue(all(placement == Replicate() for placement in placements.values()))
                self.assertEqual(spec.in_dst["hidden_streams"]["cp"], Shard(1))
                self.assertEqual(spec.in_dst["hidden_streams"]["tp"],
                                 Shard(1) if sequence_parallel else Replicate())
                self.assertEqual(spec.out_names, ("pre", "post", "residual"))
                plan = SimpleNamespace(modules=owned.specs)
                validate_owned_layouts(model, plan, owned, context)
                spec.region_dispatch = False
                with self.assertRaisesRegex(ValueError, "legacy compute injection"):
                    validate_owned_layouts(model, plan, owned, context)

    def test_fused_shifted_member_supports_tp_cp(self) -> None:
        """Feature: Shifted mHC topology and selector validation.
        Description: Build native shifted members with TP/CP and validate selector combinations.
        Expectation: TP/CP retain the native member; invalid selector combinations still fail.
        """
        config = SimpleNamespace(num_stream=4, hidden_size=16, sinkhorn_iters=20,
                                 hc_eps=1e-6, norm_eps=1e-6, use_gamma=False,
                                 optimized_modules={"pipelined_mhc": {"shifted": True, "megakernel": True}})
        member = PipelinedMhc(config, context={"cp_size": 4})
        resolved = get_family_build_info(member).resolved
        cp_size = resolved.axis_sizes["cp"]
        self.assertEqual(cp_size, 4, f"The fused member must retain CP4, got CP{cp_size}")
        self.assertEqual(resolved.variant, "shifted_npu",
                         f"megakernel=True must select shifted_npu, got {resolved.variant}")
        self.assertRaisesRegex(TypeError, "use_fused_ops", PipelinedMhc, config, use_fused_ops=True)
        for tp_size, cp_size in ((2, 1), (4, 1), (2, 2), (4, 2)):
            with self.subTest(tp=tp_size, cp=cp_size):
                member = PipelinedMhc(config, context={"tp_size": tp_size, "cp_size": cp_size})
                resolved = get_family_build_info(member).resolved
                self.assertEqual(resolved.variant, "shifted_npu")
                self.assertEqual(resolved.axis_sizes["tp"], tp_size)
                self.assertEqual(resolved.axis_sizes["cp"], cp_size)
                self.assertEqual(type(member).__name__, "MegaShiftedPipelinedMhcModule")
        config.optimized_modules["pipelined_mhc"]["shifted"] = False
        with self.assertRaisesRegex(ValueError, "unsupported selector combination"):
            PipelinedMhc(config)
