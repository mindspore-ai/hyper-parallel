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

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.components.modules import (
    OffsetRMSNormModule, RMSNormModule, RMSNorm, get_family_build_info,
    OffsetRMSNorm,
)
from hyper_parallel.components.checkpoint.conversion_ops import AddScalar
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    GroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.attention.multi_latent_attention.multi_latent_attention import (
    MultiLatentAttentionModule,
)
from hyper_parallel.components.modules.family import get_module_family
from hyper_parallel.models._transformers.model_builder import validate_model_init_dtype
from hyper_parallel.models.deepseek_v41.vision import DeepseekV41VisionRMSNorm
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.replacement import ModuleReplacementSpec
from tests.common.mark_utils import arg_mark


class DirectSource(torch.nn.RMSNorm):
    """HF-style direct-scale source call contract."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Use the source's named hidden-state argument."""
        return torch.nn.functional.rms_norm(hidden_states, self.normalized_shape, self.weight, self.eps)


class OffsetSource(torch.nn.RMSNorm):
    """Unit-offset source call contract."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize with the source unit-offset scale."""
        return torch.nn.functional.rms_norm(x, self.normalized_shape, self.weight + 1, self.eps)


class TestRMSNormFamily(unittest.TestCase):
    """Validate production constructors and provenance."""

    def test_attention_config_uses_fused_family_norms(self):
        """Master attention constructors pass explicit dimensions to the fused norm family."""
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
                    self.assertIs(type(norm), RMSNormModule)
                    self.assertEqual(norm.weight.shape, (width,))
                    self.assertEqual(norm.weight.dtype, torch.bfloat16)
                    self.assertEqual(norm.weight.device.type, device)
                    self.assertEqual(norm.eps, config.rms_norm_eps)
                    self.assertEqual(get_family_build_info(norm).origin, "direct")

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_explicit_settings(self):
        """Feature: RMSNorm family integration.
        Description: Both normalization contracts accept explicit dimensions and epsilon.
        Expectation: Valid settings build and invalid normalization settings fail.
        """
        for factory in (RMSNorm, OffsetRMSNorm):
            with self.subTest(factory=factory.__name__):
                member = factory(hidden_size=8, eps=1e-6)
                torch.testing.assert_close(member.weight, torch.ones(8))
                self.assertEqual(member.eps, 1e-6)
                self.assertEqual(member.hidden_size, 8)
                with self.assertRaises(ValueError):
                    factory(hidden_size=0, eps=1e-6)
                with self.assertRaises(ValueError):
                    factory(hidden_size=8, eps=float("nan"))
                self.assertNotIn("config", inspect.signature(factory).parameters)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_direct_construction(self):
        """Feature: RMSNorm family integration.
        Description: Tracked construction retains the original concrete type and layout.
        Expectation: The public factory builds the configured concrete member.
        """
        member = RMSNorm(hidden_size=8, eps=1e-6)
        self.assertIsInstance(member, RMSNormModule)
        self.assertEqual(get_family_build_info(member).origin, "direct")
        torch.testing.assert_close(member.weight, RMSNormModule(hidden_size=8, eps=1e-6).weight)
        self.assertEqual(member.eps, 1e-6)

    def test_source_identity(self):
        """Replacement preserves loaded parameters, freezing and eval state."""
        source = torch.nn.RMSNorm(8, eps=1e-6)
        source.weight.requires_grad_(False)
        source.eval()
        member = RMSNorm(module=source)
        self.assertIs(member.weight, source.weight)
        self.assertFalse(member.training)
        self.assertFalse(member.weight.requires_grad)
        self.assertEqual(get_family_build_info(member).origin, "replacement")

    def test_meta_and_checkpoint(self):
        """Materialization reset and state restoration preserve direct scale."""
        with torch.device("meta"):
            member = RMSNorm(hidden_size=8, eps=1e-5)
        self.assertTrue(member.weight.is_meta)
        member.to_empty(device="cpu")
        member.reset_parameters()
        torch.testing.assert_close(member.weight, torch.ones(8))
        restored = RMSNorm(hidden_size=8, eps=1e-5)
        restored.load_state_dict(member.state_dict())
        torch.testing.assert_close(restored.weight, member.weight)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_production_replacement_and_idempotent_prepare(self):
        """Feature: RMSNorm family integration.
        Description: Actual model preparation installs tracked members without double conversion.
        Expectation: Repeated model preparation preserves converted parameters.
        """
        for factory, offset in ((RMSNorm, False), (OffsetRMSNorm, True)):
            with self.subTest(offset=offset):
                source = (OffsetSource if offset else DirectSource)(8, eps=1e-6)
                original = torch.clone(source.weight).detach()
                model = torch.nn.Sequential(source)
                context = {"module_replacements": (ModuleReplacementSpec(("0",), factory),)}
                model, _ = prepare_model_components(model, context)
                expected = original + 1 if offset else original
                torch.testing.assert_close(model[0].weight, expected)
                if not offset:
                    self.assertIs(model[0].weight, source.weight)
                self.assertEqual(get_family_build_info(model[0]).origin, "replacement")
                parameter = model[0].weight
                model, _ = prepare_model_components(model, context)
                self.assertIs(model[0].weight, parameter)
                torch.testing.assert_close(model[0].weight, expected)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_offset_direct_meta(self):
        """Feature: RMSNorm family integration.
        Description: Direct offset construction materializes the effective scale as ones.
        Expectation: Materialized direct scales reset to ones.
        """
        with torch.device("meta"):
            member = OffsetRMSNorm(hidden_size=8, eps=1e-5)
        member.to_empty(device="cpu")
        member.reset_parameters()
        torch.testing.assert_close(member.weight, torch.ones(8))
        self.assertEqual(get_family_build_info(member).origin, "direct")

    def test_invalid_configuration(self):
        """Invalid sizes and epsilons fail early."""
        for size in (0, -1, True, 1.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                RMSNorm(hidden_size=size)
        for eps in (0, -1, float("nan"), float("inf")):
            with self.subTest(eps=eps), self.assertRaises(ValueError):
                RMSNorm(hidden_size=8, eps=eps)
        with self.assertRaises(ValueError):
            RMSNorm()

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_source_overrides_explicit_settings(self):
        """Feature: RMSNorm source settings.
        Description: Source dimensions and epsilon override explicit construction defaults.
        Expectation: Factories and concrete members expose the source settings and weight shape.
        """
        for factory in (RMSNorm, OffsetRMSNorm, RMSNormModule, OffsetRMSNormModule):
            for explicit_width in (False, True):
                with self.subTest(factory=factory.__name__, explicit_width=explicit_width):
                    source = torch.nn.RMSNorm(8, eps=2e-5)
                    if explicit_width:
                        source.hidden_size = 8
                    member = factory(hidden_size=16, eps=1e-3, module=source)
                    self.assertEqual(member.hidden_size, 8)
                    self.assertEqual(member.eps, 2e-5)
                    self.assertEqual(member.weight.shape, (8,))
        for factory in (RMSNorm, OffsetRMSNorm):
            source = torch.nn.RMSNorm(8, eps=1e-6)
            source.hidden_size = 16
            with self.subTest(factory=factory.__name__), self.assertRaises(ValueError):
                factory(module=source)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_offset_loaded_state_and_roundtrip(self):
        """Feature: RMSNorm family integration.
        Description: Loaded offsets convert once; checkpoint transforms support both directions.
        Expectation: Offsets convert once and checkpoint transforms invert the conversion.
        """
        source = OffsetSource(8, eps=1e-6).eval()
        with torch.no_grad():
            source.weight.copy_(torch.linspace(-0.2, 0.3, 8))
        source.weight.requires_grad_(False)
        original = torch.clone(source.weight).detach()
        member = OffsetRMSNorm(module=source)
        self.assertIsNot(member.weight, source.weight)
        torch.testing.assert_close(member.weight, original + 1)
        torch.testing.assert_close(source.weight, original)
        self.assertFalse(member.training)
        self.assertFalse(member.weight.requires_grad)
        converter = member.make_transforms()[0].operations[0]
        self.assertIsInstance(converter, AddScalar)
        converted = converter.convert({"weight": original}, ["weight"], ["weight"])
        torch.testing.assert_close(converted["weight"], member.weight)
        exported = converter.reverse_op.convert(converted, ["weight"], ["weight"])
        torch.testing.assert_close(exported["weight"], original)
        restored = OffsetRMSNorm(hidden_size=8, eps=1e-5)
        restored.load_state_dict(member.state_dict())
        torch.testing.assert_close(restored.weight, member.weight)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_families_only_register_fused_members(self):
        """Feature: RMSNorm family integration.
        Description: Both factories default to their sole fused member without a backend selector.
        Expectation: Each family exposes one fused member and no selector configuration.
        """
        for factory, member_type in ((RMSNorm, RMSNormModule), (OffsetRMSNorm, OffsetRMSNormModule)):
            with self.subTest(factory=factory.__name__):
                member = factory(hidden_size=8, eps=1e-5)
                self.assertIs(type(member), member_type)
                self.assertEqual(get_family_build_info(member).resolved.variant, "base")
                self.assertEqual(set(get_module_family(factory).variants), {"base"})
                self.assertEqual(get_module_family(factory).selector_specs, {})

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_offset_source_meta(self):
        """Feature: RMSNorm family integration.
        Description: Meta source conversion retains freezing and supports random initialization.
        Expectation: Meta conversion preserves freezing and supports scale initialization.
        """
        with torch.device("meta"):
            source = OffsetSource(8, eps=1e-6).eval()
            source.weight.requires_grad_(False)
            member = OffsetRMSNorm(module=source)
        self.assertTrue(member.weight.is_meta)
        self.assertFalse(member.training)
        self.assertFalse(member.weight.requires_grad)
        member.to_empty(device="cpu")
        member.reset_parameters()
        torch.testing.assert_close(member.weight, torch.ones(8))

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_forward_delegation_and_module_update(self):
        """Feature: RMSNorm family integration.
        Description: A kernel stand-in checks forwarding, input/scale gradients and one optimizer step.
        Expectation: Outputs, gradients and an optimizer update match the kernel stand-in.
        """
        def reference_kernel(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
            """Emulate the fused kernel's output contract on CPU."""
            return torch.nn.functional.rms_norm(x.float(), weight.shape, weight.float(), eps).to(x.dtype)

        for factory, source_type in ((RMSNorm, DirectSource), (OffsetRMSNorm, OffsetSource)):
            with self.subTest(factory=factory.__name__):
                source = source_type(8, eps=1e-6)
                torch.nn.init.uniform_(source.weight, -0.2, 0.3)
                member = factory(module=source)
                values = torch.randn(3, 8, requires_grad=True)
                other = values.detach().clone().requires_grad_()
                source_weight = torch.clone(source.weight).detach().requires_grad_()
                scale = source_weight + 1 if factory is OffsetRMSNorm else source_weight
                expected = reference_kernel(other, scale, source.eps)
                with patch("hyper_parallel.components.modules.common.rms_norm._rms_norm",
                           side_effect=reference_kernel) as kernel:
                    actual = member(values)
                kernel.assert_called_once_with(values, member.weight, source.eps)
                torch.testing.assert_close(actual, expected)
                upstream = torch.randn_like(expected)
                actual.backward(upstream)
                expected.backward(upstream)
                torch.testing.assert_close(values.grad, other.grad)
                torch.testing.assert_close(member.weight.grad, source_weight.grad)
                before = member.weight.detach().clone()
                torch.optim.SGD(member.parameters(), lr=0.1).step()
                torch.testing.assert_close(member.weight, before - 0.1 * source_weight.grad)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_vision_fp32_scale_conversion_and_meta(self):
        """Feature: RMSNorm family integration.
        Description: Vision retains its FP32 scale and gradient when using the fused member.
        Expectation: Vision scale parameters and gradients remain FP32 during conversion.
        """
        member = DeepseekV41VisionRMSNorm(8)
        torch.nn.init.uniform_(member.weight, 0.1, 1.9)
        member.weight.grad = torch.rand_like(member.weight)
        weight, gradient = member.weight.detach().clone(), member.weight.grad.clone()
        member.bfloat16()
        torch.testing.assert_close(member.weight, weight, rtol=0, atol=0)
        torch.testing.assert_close(member.weight.grad, gradient, rtol=0, atol=0)
        validate_model_init_dtype(member, "bfloat16")
        with torch.device("meta"):
            meta = DeepseekV41VisionRMSNorm(8)
        meta.to_empty(device="cpu")
        meta.reset_parameters()
        self.assertEqual(meta.weight.dtype, torch.float32)
        self.assertFalse(meta.weight.is_meta)
