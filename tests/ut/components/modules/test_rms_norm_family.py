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
"""RMSNormModule family construction and state tests without NPU execution."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.components.modules import (
    OffsetRMSNormModule, RMSNormModule, RMSNorm, get_family_build_info,
    OffsetRMSNorm, GroupedQueryAttention, GatedGroupedQueryAttention, MultiLatentAttention,
)
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    GroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.attention.multi_latent_attention.multi_latent_attention import (
    MultiLatentAttentionModule,
)
from hyper_parallel.components.modules.family import get_module_family
from hyper_parallel.components.modules.module_family import build_family
from hyper_parallel.models.deepseek_v41.vision import DeepseekV41VisionRMSNorm as VisionRMSNormModule
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.replacement import ModuleReplacementSpec
from tests.common.rms_norm_reference import rms_norm_reference


class DirectSource(torch.nn.RMSNorm):
    """HF-style direct-scale source call contract."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Use the source's named hidden-state argument."""
        values = hidden_states.float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(hidden_states.dtype) * self.weight


class OffsetSource(torch.nn.RMSNorm):
    """Unit-offset source call contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize with the source unit-offset scale."""
        return torch.nn.functional.rms_norm(x, self.normalized_shape, self.weight + 1, self.eps)


class TestRMSNormFusedContracts(unittest.TestCase):
    """Check fused rounding with a CPU stand-in for the NPU kernel."""

    def setUp(self) -> None:
        """Keep CPU unit tests independent of the optional NPU extension."""
        kernel = patch("hyper_parallel.components.modules.common.rms_norm._rms_norm",
                       side_effect=rms_norm_reference)
        kernel.start()
        self.addCleanup(kernel.stop)

    def test_cpu_forward_backward_without_torch_npu(self) -> None:
        """The kernel stand-in checks activation dtype and input/parameter gradients."""
        generator = torch.Generator().manual_seed(26)
        with patch.dict(sys.modules, {"torch_npu": None}):
            for factory in (RMSNorm, OffsetRMSNorm):
                for dtype in (torch.float32, torch.bfloat16, torch.float16):
                    weight_dtypes = ((torch.float32, torch.bfloat16)
                                     if factory is RMSNorm and dtype != torch.float16 else (torch.float32,))
                    for weight_dtype in weight_dtypes:
                        with self.subTest(factory=factory.__name__, dtype=dtype, weight_dtype=weight_dtype):
                            member = factory(hidden_size=8).to(weight_dtype)
                            torch.nn.init.uniform_(member.weight, -0.3, 0.3)
                            weight = member.weight.detach().clone().requires_grad_()
                            inputs = torch.randn(3, 8, generator=generator).to(dtype).requires_grad_()
                            other = inputs.detach().clone().requires_grad_()
                            values = other.float()
                            normalized = values / (values.square().mean(-1, keepdim=True) + member.eps).sqrt()
                            scale = weight.float() + 1 if factory is OffsetRMSNorm else weight.float()
                            expected = (normalized * scale).to(dtype)
                            actual = member(inputs)
                            self.assertEqual(actual.dtype, dtype)
                            torch.testing.assert_close(actual, expected)
                            gradient = torch.randn(actual.shape, generator=generator).to(dtype)
                            actual.backward(gradient)
                            expected.backward(gradient)
                            torch.testing.assert_close(inputs.grad, other.grad)
                            torch.testing.assert_close(member.weight.grad, weight.grad)

    def test_wrapped_norm_uses_fused_rounding_after_adoption(self) -> None:
        """Adoption retains the source weight while applying the fused activation-dtype contract."""
        source = DirectSource(8, eps=1e-6)
        with torch.no_grad():
            source.weight.copy_(torch.linspace(0.1, 1.9, 8))
        wrapped = RMSNorm(module=source)
        adopted = RMSNorm(module=wrapped)
        self.assertIs(adopted.weight, source.weight)
        values = torch.linspace(-1.5, 2.0, 24).reshape(3, 8).bfloat16()
        with patch.dict(sys.modules, {"torch_npu": None}):
            normalized = torch.nn.functional.rms_norm(values.float(), (8,), eps=source.eps)
            expected = (normalized * source.weight.float()).to(values.dtype)
            actual = adopted(values)
        self.assertEqual(actual.dtype, values.dtype)
        self.assertEqual(source(values).dtype, torch.float32)
        torch.testing.assert_close(actual, expected)


class TestRMSNormFamily(unittest.TestCase):
    """Validate production constructors and provenance."""

    def setUp(self) -> None:
        """Stand in for the NPU kernel while testing public module contracts on CPU."""
        kernel = patch("hyper_parallel.components.modules.common.rms_norm._rms_norm",
                       side_effect=rms_norm_reference)
        kernel.start()
        self.addCleanup(kernel.stop)

    def test_attention_config_uses_fused_norms(self):
        """Attention retains fused execution and explicit width/epsilon after Norm construction changes."""
        config = SimpleNamespace(
            hidden_size=16, num_attention_heads=2, num_key_value_heads=1, qk_norm=True,
            q_lora_rank=8, kv_lora_rank=4, qk_nope_head_dim=4, qk_rope_head_dim=4,
            v_head_dim=8, rms_norm_eps=1e-5, dtype=torch.bfloat16,
        )
        for device in ("cpu", "meta"):
            with self.subTest(device=device), torch.device(device):
                gqa = GroupedQueryAttentionModule(config=config)
                mla = MultiLatentAttentionModule(config=config)
                for norm, width in ((gqa.q_norm, 8), (gqa.k_norm, 8),
                                    (mla.q_a_layernorm, 8), (mla.kv_a_layernorm, 4)):
                    self.assertIsInstance(norm, RMSNormModule)
                    self.assertEqual(norm.weight.shape, (width,))
                    self.assertEqual(norm.weight.dtype, torch.bfloat16)
                    self.assertEqual(norm.weight.device.type, device)
                    self.assertEqual(norm.eps, config.rms_norm_eps)

    def test_attention_offset_policy_survives_cp_promotion(self):
        """Feature: Q/K offset Norm construction and CP promotion.
        Description: Construct ordinary/gated, fused/split GQA and promote with matching/conflicting policies.
        Expectation: Offsets reset to zero, Parameters retain identity, and incompatible promotion fails.
        """
        config = SimpleNamespace(hidden_size=32, num_attention_heads=4, num_key_value_heads=2,
                                 qk_norm=True, qk_norm_scale_kind="offset")
        for factory in (GroupedQueryAttention, GatedGroupedQueryAttention):
            for fused in (False, True):
                with self.subTest(factory=factory.__name__, fused=fused):
                    local = factory(config=SimpleNamespace(**vars(config)), fuse_qkv=fused, use_fused_ops=False)
                    local.reset_parameters()
                    self.assertEqual(local.q_norm.weight.count_nonzero().item(), 0)
                    self.assertEqual(local.k_norm.weight.count_nonzero().item(), 0)
                    parallel = factory(module=local, fuse_qkv=fused, use_fused_ops=False,
                                       context={"cp_size": 2}, ulysses_cp_size=2)
                    self.assertIs(parallel.q_norm, local.q_norm)
                    self.assertIs(parallel.k_norm.weight, local.k_norm.weight)
                    self.assertIsInstance(parallel.q_norm, OffsetRMSNormModule)
                    with self.assertRaisesRegex(ValueError, "conflicts"):
                        factory(module=local, fuse_qkv=fused, use_fused_ops=False,
                                context={"cp_size": 2}, qk_norm_scale_kind="scale")

    def test_attention_adopts_public_offset_norm(self):
        """Feature: Public offset Norm source adoption.
        Description: Adopt independent GQA projections and compare Norm derivatives with the offset formula.
        Expectation: Output, input/weight gradients and child state remain correct without replacing Parameters.
        """
        config = SimpleNamespace(hidden_size=16, num_attention_heads=2, num_key_value_heads=1, qk_norm=True)
        local = GroupedQueryAttention(config=config, fuse_qkv=False, use_fused_ops=False)
        source = torch.nn.Module()
        source.config = config
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            source.add_module(name, getattr(local, name))
        for name in ("q_norm", "k_norm"):
            norm = OffsetRMSNorm(hidden_size=8)
            torch.nn.init.uniform_(norm.weight, -0.2, 0.2)
            source.add_module(name, norm.eval())
        member = GroupedQueryAttention(module=source, fuse_qkv=False, use_fused_ops=False)
        self.assertIs(member.q_norm, source.q_norm)
        self.assertIs(member.q_norm.weight, source.q_norm.weight)
        self.assertFalse(member.q_norm.training)
        hidden = torch.randn(2, 3, 8, requires_grad=True)
        reference = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + source.q_norm.eps)
        reference = reference * (1 + source.q_norm.weight)
        actual = member.q_norm(hidden)
        torch.testing.assert_close(actual, reference)
        inputs = (hidden, source.q_norm.weight)
        for actual_grad, reference_grad in zip(torch.autograd.grad(actual.square().sum(), inputs),
                                              torch.autograd.grad(reference.square().sum(), inputs)):
            torch.testing.assert_close(actual_grad, reference_grad)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            GroupedQueryAttention(module=source, fuse_qkv=True, use_fused_ops=False, qk_norm_scale_kind="scale")

    def test_mla_source_norms_survive_cp_promotion(self):
        """Feature: MLA source Norm preservation.
        Description: Adopt mixed-precision source Norms into local/CP members without changing child objects.
        Expectation: Training state, FP32 outputs and Parameters remain unchanged; removed options are rejected.
        """
        config = SimpleNamespace(hidden_size=16, num_attention_heads=2, q_lora_rank=8, kv_lora_rank=4,
                                 qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=8)
        source = MultiLatentAttention(config=config)
        source.q_a_layernorm = DirectSource(8, eps=2e-5).eval()
        source.kv_a_layernorm = DirectSource(4, eps=2e-5).eval()
        for context in (None, {"cp_size": 2}):
            with self.subTest(context=context):
                member = MultiLatentAttention(module=source, context=context)
                for name, width in (("q_a_layernorm", 8), ("kv_a_layernorm", 4)):
                    retained = getattr(member, name)
                    original = getattr(source, name)
                    self.assertIs(retained, original)
                    self.assertIs(retained.weight, original.weight)
                    self.assertFalse(retained.training)
                    values = torch.randn(2, 3, width, dtype=torch.bfloat16, requires_grad=True)
                    self.assertEqual(retained(values).dtype, torch.float32)
                    torch.testing.assert_close(retained(values), original(values), atol=0, rtol=0)
        for option in ("use_fused_norm", "norm_cast_order"):
            with self.subTest(removed=option), self.assertRaisesRegex(TypeError, option):
                MultiLatentAttention(config=config, **{option: False})

    def test_direct_and_legacy(self):
        """Tracked construction retains the original concrete type and layout."""
        member = RMSNorm(hidden_size=8, eps=1e-6)
        self.assertIsInstance(member, RMSNormModule)
        self.assertEqual(get_family_build_info(member).origin, "direct")
        torch.testing.assert_close(member.weight, RMSNormModule(hidden_size=8).weight)
        self.assertEqual(member.eps, 1e-6)

    def test_source_identity(self):
        """Replacement preserves loaded parameters, freezing and eval state."""
        for factory, source_type in ((RMSNorm, DirectSource), (OffsetRMSNorm, OffsetSource)):
            for device in ("cpu", "meta"):
                with self.subTest(factory=factory.__name__, device=device), torch.device(device):
                    source = source_type(8, eps=2e-4).bfloat16().eval()
                    source.weight.requires_grad_(False)
                    source.weight.grad = torch.ones_like(source.weight)
                    member = factory(module=source)
                    adopted = factory(module=member)
                    for target in (member, adopted):
                        self.assertIs(target.weight, source.weight)
                        self.assertIs(target.weight.grad, source.weight.grad)
                        self.assertFalse(target.training)
                        self.assertFalse(target.weight.requires_grad)
                        self.assertEqual(target.eps, source.eps)
                        self.assertEqual(get_family_build_info(target).origin, "replacement")
                        self.assertEqual(target.make_transforms(), [])

    def test_meta_and_checkpoint(self):
        """Both parameter representations retain reset identity and independent checkpoint state."""
        for factory, initial in ((RMSNorm, 1.0), (OffsetRMSNorm, 0.0)):
            with self.subTest(factory=factory.__name__):
                with torch.device("meta"):
                    member = factory(hidden_size=8, eps=1e-5)
                self.assertTrue(member.weight.is_meta)
                self.assertTrue(getattr(member, "_hp_reset_after_materialization", False))
                member.to_empty(device="cpu")
                parameter = member.weight
                member.reset_parameters()
                self.assertIs(member.weight, parameter)
                torch.testing.assert_close(member.weight, torch.full((8,), initial), rtol=0, atol=0)
                restored = factory(hidden_size=8, eps=member.eps)
                self.assertIsNot(restored.weight, member.weight)
                restored.load_state_dict(member.state_dict())
                torch.testing.assert_close(restored.weight, member.weight, rtol=0, atol=0)

    def test_production_replacement_and_idempotent_prepare(self):
        """Actual model preparation installs tracked members without double conversion."""
        for factory, offset in ((RMSNorm, False), (OffsetRMSNorm, True)):
            with self.subTest(offset=offset):
                source = (OffsetSource if offset else DirectSource)(8, eps=1e-6)
                original = torch.clone(source.weight).detach()
                model = torch.nn.Sequential(source)
                context = {"module_replacements": (ModuleReplacementSpec(("0",), factory),)}
                model, _ = prepare_model_components(model, context)
                torch.testing.assert_close(model[0].weight, original)
                self.assertIs(model[0].weight, source.weight)
                self.assertEqual(get_family_build_info(model[0]).origin, "replacement")
                parameter = model[0].weight
                model, _ = prepare_model_components(model, context)
                self.assertIs(model[0].weight, parameter)
                torch.testing.assert_close(model[0].weight, original)

    def test_invalid_configuration(self) -> None:
        """Invalid dimensions and removed legacy arguments fail at the public boundary."""
        for factory in (RMSNorm, OffsetRMSNorm):
            for size in (None, 0, -1, True, 1.5):
                with (
                    self.subTest(factory=factory.__name__, size=size),
                    self.assertRaisesRegex(ValueError, "positive integer"),
                ):
                    factory(hidden_size=size)
            for eps in (0, -1, float("nan"), float("inf")):
                with (
                    self.subTest(factory=factory.__name__, eps=eps),
                    self.assertRaisesRegex(ValueError, "finite and positive"),
                ):
                    factory(hidden_size=8, eps=eps)
            with self.assertRaisesRegex(TypeError, "unknown replacement arguments"):
                build_family(factory, hidden_size=8, epsilon=1e-4)
            for options in ({"config": SimpleNamespace(hidden_size=8, eps=1e-5)},
                            {"use_fused_ops": True}, {"cast_order": "before_weight"},
                            {"fp32_weight": True}, {"source_representation": "scale"}):
                with self.subTest(factory=factory.__name__, options=options), self.assertRaises(TypeError):
                    factory(hidden_size=8, **options)

    def test_offset_loaded_state_and_roundtrip(self):
        """Small BF16 offsets round-trip through independent source and target parameters."""
        source = OffsetSource(8, eps=2e-4).bfloat16()
        original = torch.tensor([0.001, -0.002, 0.125, -0.25] * 2, dtype=torch.bfloat16)
        with torch.no_grad():
            source.weight.copy_(original)
        member = OffsetRMSNorm(module=source)
        self.assertIs(member.weight, source.weight)
        self.assertEqual(tuple(member.state_dict()), ("weight",))
        self.assertEqual(member.make_transforms(), [])
        restored = OffsetRMSNormModule(hidden_size=8, eps=source.eps).bfloat16()
        source_restored = OffsetSource(8, eps=source.eps).bfloat16()
        self.assertIsNot(restored.weight, source.weight)
        self.assertIsNot(source_restored.weight, source.weight)
        restored.load_state_dict(member.state_dict())
        source_restored.load_state_dict(member.state_dict())
        for target in (member, restored, source_restored):
            torch.testing.assert_close(target.weight, original, rtol=0, atol=0)
        values = torch.linspace(-1.0, 1.0, 24).reshape(3, 8).bfloat16()
        torch.testing.assert_close(restored(values), member(values), rtol=0, atol=0)

    def test_family_members_preserve_parameter_representation(self) -> None:
        """Repeated family adoption retains parameters, checkpoint keys and the base variant."""
        for factory, member_type in ((RMSNorm, RMSNormModule), (OffsetRMSNorm, OffsetRMSNormModule)):
            with self.subTest(factory=factory.__name__):
                source = factory(hidden_size=8, eps=1e-5)
                converted = factory(module=source)
                adopted = factory(module=converted)
                self.assertIs(type(source), member_type)
                self.assertIs(type(converted), member_type)
                self.assertIs(converted.weight, source.weight)
                self.assertIs(adopted.weight, source.weight)
                self.assertEqual(get_family_build_info(converted).resolved.variant, "base")
                self.assertEqual(set(get_module_family(factory).variants), {"base"})
                self.assertEqual(tuple(source.state_dict()), tuple(converted.state_dict()))
                values = torch.randn(2, 8, dtype=torch.bfloat16)
                torch.testing.assert_close(source(values), adopted(values))

    def test_epsilon_alias_is_read_only_and_tracks_eps(self) -> None:
        """Both public norm contracts expose the source-compatible epsilon alias."""
        for factory in (RMSNorm, OffsetRMSNorm):
            with self.subTest(factory=factory.__name__):
                member = factory(hidden_size=8, eps=2e-4)
                self.assertEqual(member.variance_epsilon, member.eps)
                member.eps = 1e-5
                self.assertEqual(member.variance_epsilon, 1e-5)
                with self.assertRaises(AttributeError):
                    member.variance_epsilon = 1e-3

    def test_vision_norm_and_all_gradients(self):
        """An independent RMS formula checks native vision outputs and gradients."""
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.randn(3, 8, dtype=dtype, requires_grad=True)
                scale = torch.randn(8, requires_grad=True)
                other = x.detach().clone().requires_grad_()
                normalized = other.float() / (other.float().square().sum(-1, keepdim=True) / 8 + 1e-6).sqrt()
                reference = (normalized * scale).to(dtype)
                member = VisionRMSNormModule(hidden_size=8, eps=1e-6)
                member.weight = torch.nn.Parameter(scale.detach().clone())
                actual = member(x)
                tolerance = 3e-6 if dtype == torch.float32 else 3e-2
                torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)
                upstream = torch.randn_like(reference)
                actual.backward(upstream)
                reference.backward(upstream)
                torch.testing.assert_close(x.grad, other.grad, atol=tolerance, rtol=tolerance)
                torch.testing.assert_close(member.weight.grad, scale.grad, atol=tolerance, rtol=tolerance)
