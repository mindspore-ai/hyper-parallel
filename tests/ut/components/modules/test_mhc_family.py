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
from unittest.mock import patch, sentinel

import torch

from examples.torch.module_family.config import MHCPreConfig, MHCPostConfig, PipelinedMhcConfig
from hyper_parallel.components.modules import (
    MHCPre, MHCPost, PipelinedMhc, get_family_build_info,
    MhcPreModule, MhcPostModule, PipelinedMhcModule,
)
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.replacement import ModuleReplacementSpec
from hyper_parallel.components.modules.module_family import FamilyShardingContext
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.family_layout import collect_owned_layouts, validate_owned_layouts


class TestMHCFamily(unittest.TestCase):
    """Verify the three distinct component contracts."""

    def test_pre_post_forward_selected_backend(self) -> None:
        """Model settings select the functional backend for both direct and source family builds."""
        settings = {"num_stream": 4, "hidden_size": 16, "sinkhorn_iters": 20,
                    "hc_eps": 1e-6, "norm_eps": 1e-6, "use_gamma": True}
        for backend in ("cann", "omni"):
            for factory, function, args in (
                (MHCPre, "hyper_parallel.components.modules.mhc.mhc_pre.mhc_pre", (sentinel.x,)),
                (MHCPost, "hyper_parallel.components.modules.mhc.mhc_post.mhc_post",
                 (sentinel.x, sentinel.residual, sentinel.h_post, sentinel.h_res)),
            ):
                with self.subTest(backend=backend, factory=factory.__name__):
                    member = factory(config=SimpleNamespace(**settings, backend=backend))
                    for current in (member, factory(module=member)):
                        with patch(function, return_value=sentinel.result) as compute:
                            self.assertIs(current(*args), sentinel.result)
                        self.assertEqual(compute.call_args.kwargs["backend"], backend)
        for factory in (MHCPre, MHCPost):
            self.assertEqual(factory(config=SimpleNamespace(**settings)).backend, "cann")
            with self.assertRaisesRegex(ValueError, "backend"):
                factory(config=SimpleNamespace(**settings, backend="invalid"))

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

    def test_fused_shifted_member_retains_explicit_parallel_limit(self) -> None:
        """Unqualified fused advance boundaries fail before any device kernel is imported."""
        config = SimpleNamespace(num_stream=4, hidden_size=16, sinkhorn_iters=20,
                                 hc_eps=1e-6, norm_eps=1e-6, use_gamma=False)
        for context in ({"tp_size": 2}, {"cp_size": 4}):
            with self.subTest(context=context), self.assertRaisesRegex(NotImplementedError, "TP=CP=1"):
                PipelinedMhc(config=config, context=context, shifted=True, use_fused_ops=True)

    def test_pre_post_own_parameters_and_align_every_token_port(self) -> None:
        """Pre/post preserve complete stream features and optional gamma under CP and SP."""
        for use_gamma in (False, True):
            model = torch.nn.Module()
            model.pre = MHCPre(config=MHCPreConfig(4, 16, use_gamma=use_gamma))
            model.post = MHCPost(config=MHCPostConfig(4))
            for tp, cp, sp in ((1, 1, False), (2, 1, False), (2, 2, False), (2, 2, True)):
                with self.subTest(use_gamma=use_gamma, tp=tp, cp=cp, sp=sp):
                    context = FamilyShardingContext(("tp", "cp"), {"tp": tp, "cp": cp}, {}, sp)
                    owned = collect_owned_layouts(model, context)
                    self.assertEqual(set(owned.specs), {"pre", "post"})
                    self.assertEqual(owned.owned_names, set(dict(model.named_parameters())))
                    pre, post = owned.specs["pre"], owned.specs["post"]
                    expected = {"phi.weight", "branch_alpha", "branch_beta"}
                    if use_gamma:
                        expected.add("norm_gamma")
                    self.assertEqual(set(pre.params), expected)
                    self.assertEqual(post.params, {})
                    self.assertEqual(pre.out_names, ("hidden_states", "h_post", "h_res", "residual"))
                    self.assertEqual(set(post.in_src), {"x", "residual", "h_post", "h_res"})
                    tokens = {"tp": Shard(1) if tp > 1 and sp else Replicate(),
                              "cp": Shard(1) if cp > 1 else Replicate()}
                    for layout in (pre, post):
                        for placements in layout.params.values():
                            self.assertEqual(placements, {"tp": Replicate(), "cp": Replicate()})
                        for field in ("in_src", "in_dst", "out_src", "out_dst"):
                            for placements in getattr(layout, field).values():
                                self.assertEqual(placements, tokens)
                    validate_owned_layouts(model, SimpleNamespace(modules=owned.specs), owned, context)

    def test_pre_post_reject_feature_shards_and_misaligned_coefficients(self) -> None:
        """Overrides cannot shard coefficients, lose parameters or change computation ownership."""
        model = torch.nn.Module()
        model.pre = MHCPre(config=MHCPreConfig(4, 16, use_gamma=True))
        model.post = MHCPost(config=MHCPostConfig(4))
        context = FamilyShardingContext(("tp", "cp"), {"tp": 2, "cp": 2}, {}, True)
        owned = collect_owned_layouts(model, context)
        for owner, field, name, axis, placement in (
            ("pre", "params", "phi.weight", "tp", Shard(0)),
            ("pre", "out_src", "h_res", "cp", Replicate()),
            ("post", "in_dst", "h_post", "tp", Replicate()),
            ("post", "in_src", "residual", "tp", Shard(-1)),
        ):
            with self.subTest(owner=owner, field=field, name=name):
                layouts = deepcopy(owned.specs)
                getattr(layouts[owner], field)[name][axis] = placement
                if field == "out_src" and axis == "cp":
                    layouts[owner].out_dst[name][axis] = placement
                with self.assertRaisesRegex(ValueError, "MHC"):
                    validate_owned_layouts(model, SimpleNamespace(modules=layouts), owned, context)
        layouts = deepcopy(owned.specs)
        del layouts["pre"].params["norm_gamma"]
        with self.assertRaisesRegex(ValueError, "required parameter ownership"):
            validate_owned_layouts(model, SimpleNamespace(modules=layouts), owned, context)
        model.pre.register_parameter("extra", torch.nn.Parameter(torch.ones(1)))
        with self.assertRaisesRegex(ValueError, "no declared sharding role"):
            collect_owned_layouts(model, context)
