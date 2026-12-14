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
"""Real HF source precision/state contracts and native vision/shared integration."""
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, Qwen3MLP
from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeMLP
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, Qwen3_5MLP
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeMLP
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3RMSNorm, DeepseekV3MLP
from transformers.models.deepseek_v32.modeling_deepseek_v32 import DeepseekV32RMSNorm, DeepseekV32MLP
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4RMSNorm, DeepseekV4MLP

from examples.torch.module_family.config import SharedExpertConfig, SwiGLUMLPConfig
from hyper_parallel.components.modules import RMSNorm, OffsetRMSNorm, SharedExpert, MLP, get_family_build_info
from hyper_parallel.components.modules.mlp import swiglu_activation, SwiGLUMLPModule
from hyper_parallel.components.modules.common.rms_norm import RMSNormModule
from hyper_parallel.models.deepseek_v41.components.vision_attention import (
    DeepseekV41VisionRMSNorm as VisionRMSNormModule,
)
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41VisionTower
from hyper_parallel.models._transformers.model_builder import validate_model_init_dtype
from tests.common.rms_norm_reference import rms_norm_reference


def _mlp_config():
    """Supply the actual attributes read by each HF MLP constructor."""
    return SimpleNamespace(hidden_size=8, intermediate_size=12, hidden_act="silu", mlp_bias=False, swiglu_limit=0.3)


def _source_gradients(source, member, values, *, atol=2e-2, rtol=2e-2):
    """Check independent source execution with a shared upstream gradient."""
    left = values.detach().clone().requires_grad_()
    right = values.detach().clone().requires_grad_()
    expected, actual = source(left), member(right)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    upstream = torch.randn_like(expected)
    expected.backward(upstream)
    actual.backward(upstream)
    torch.testing.assert_close(left.grad, right.grad, atol=atol, rtol=rtol)
    return expected, actual


class TestFamilySourceContracts(unittest.TestCase):
    """Exercise real source behavior rather than synthetic attribute-only wrappers."""

    def setUp(self) -> None:
        """Keep source precision cases reproducible across environments."""
        torch.manual_seed(20261117)
        kernel = patch("hyper_parallel.components.modules.common.rms_norm._rms_norm",
                       side_effect=rms_norm_reference)
        kernel.start()
        self.addCleanup(kernel.stop)

    def test_hf_direct_norm_reference_and_replacement_state(self):
        """Matched-dtype HF sources agree numerically while replacement retains parameter ownership."""
        for source_type in (Qwen3RMSNorm, DeepseekV3RMSNorm, DeepseekV32RMSNorm, DeepseekV4RMSNorm):
            for weight_dtype in (torch.float32, torch.bfloat16):
                with self.subTest(source=source_type.__name__, dtype=weight_dtype):
                    source = source_type(8, eps=1e-6).to(dtype=weight_dtype)
                    nn.init.uniform_(source.weight, 0.1, 1.9)
                    reference = deepcopy(source)
                    member = RMSNorm(module=source)
                    self.assertIs(member.weight, source.weight)
                    self.assertEqual(member.variance_epsilon,
                                     getattr(source, "eps", getattr(source, "variance_epsilon", None)))
                    adopted = RMSNorm(module=member)
                    self.assertIs(adopted.weight, source.weight)
                    values = torch.randn(3, 8).to(weight_dtype)
                    tolerance = 2e-2 if weight_dtype == torch.bfloat16 else 2e-6
                    expected, actual = _source_gradients(reference, adopted, values,
                                                        atol=tolerance, rtol=tolerance)
                    self.assertEqual(actual.dtype, expected.dtype)
                    torch.testing.assert_close(member.weight.grad, reference.weight.grad,
                                               atol=tolerance, rtol=tolerance)

    def test_offset_source_retains_low_precision_offsets_and_state(self):
        """Offset scales add one in FP32 without storing a rounded direct-scale replacement."""
        source = Qwen3_5RMSNorm(8).bfloat16()
        nn.init.uniform_(source.weight, -0.3, 0.3)
        reference = deepcopy(source)
        member = OffsetRMSNorm(module=source)
        self.assertIs(member.weight, source.weight)
        self.assertEqual(member.make_transforms(), [])
        _source_gradients(reference, member, torch.randn(3, 8).bfloat16(), atol=0, rtol=0)
        torch.testing.assert_close(member.weight.grad, reference.weight.grad, atol=0, rtol=0)
        restored = OffsetRMSNorm(dim=8, eps=member.eps).bfloat16()
        restored.load_state_dict(member.state_dict())
        values = torch.randn(3, 8).bfloat16()
        torch.testing.assert_close(restored(values), member(values), atol=0, rtol=0)
        adopted = OffsetRMSNorm(module=member)
        self.assertIs(adopted.weight, member.weight)

    def test_fp32_scale_conversion_and_meta(self):
        """Vision dtype conversion retains loaded FP32 weights and gradients without rounding."""
        member = VisionRMSNormModule(hidden_size=8, eps=1e-5)
        nn.init.uniform_(member.weight, 0.1, 1.9)
        member.weight.grad = torch.rand_like(member.weight)
        weight, gradient = member.weight.detach().clone(), member.weight.grad.clone()
        member.bfloat16()
        torch.testing.assert_close(member.weight, weight, rtol=0, atol=0)
        torch.testing.assert_close(member.weight.grad, gradient, rtol=0, atol=0)
        validate_model_init_dtype(member, "bfloat16")
        with torch.device("meta"):
            meta = VisionRMSNormModule(hidden_size=8, eps=1e-5)
        meta.to_empty(device="cpu")
        meta.reset_parameters()
        self.assertEqual(meta.weight.dtype, torch.float32)
        self.assertFalse(meta.weight.is_meta)
        self.assertRaises(TypeError, RMSNorm,
                          module=nn.RMSNorm(8, eps=1e-6).bfloat16(), fp32_weight=True)

    def test_hf_mlp_and_shared_sources(self):
        """Feature: HF MLP replacement parity.
        Description: Replace real Qwen and DeepSeek MLPs in FP32 and BF16.
        Expectation: Outputs, inputs and projection gradients match the source.
        """
        for source_type in (Qwen2MoeMLP, Qwen3MLP, Qwen3_5MLP, Qwen3_5MoeMLP,
                            DeepseekV3MLP, DeepseekV32MLP, DeepseekV4MLP):
            for factory in (MLP, SharedExpert):
                for dtype in (torch.float32, torch.bfloat16):
                    with self.subTest(source=source_type.__name__, factory=factory.__name__, dtype=dtype):
                        config = _mlp_config()
                        # The same extra config attribute must not invent clamp in other HF MLPs.
                        source = (source_type(config, 12) if source_type in (Qwen3_5MLP, Qwen3_5MoeMLP)
                                  else source_type(config)).to(dtype=dtype)
                        reference = deepcopy(source)
                        member = factory(module=source)
                        _source_gradients(reference, member, torch.randn(2, 3, 8).to(dtype),
                                          atol=2e-2 if dtype == torch.bfloat16 else 2e-6,
                                          rtol=2e-2 if dtype == torch.bfloat16 else 2e-5)
                        if factory is MLP:
                            for name in ("gate_proj", "up_proj", "down_proj"):
                                torch.testing.assert_close(getattr(member, name).weight.grad,
                                                           getattr(reference, name).weight.grad,
                                                           atol=2e-2, rtol=2e-2)
                        else:
                            expected_gate = torch.cat((reference.gate_proj.weight.grad, reference.up_proj.weight.grad))
                            torch.testing.assert_close(member.linear_fc1.weight.grad, expected_gate,
                                                       atol=2e-2, rtol=2e-2)
                            torch.testing.assert_close(member.linear_fc2.weight.grad, reference.down_proj.weight.grad,
                                                       atol=2e-2, rtol=2e-2)

    def test_v41_shared_separate_state_and_fp32_no_clamp(self):
        """V4.1 override keeps projection names and FP32 activation even with clamp disabled."""
        for limit in (0.0, -1.0, 0.3):
            with self.subTest(limit=limit):
                source = DeepseekV4MLP(_mlp_config()).bfloat16()
                source.limit = limit
                source.config.optimized_modules = {
                    "shared_expert": {"preserve_source_layout": True, "swiglu_limit": limit,
                                      "activation_dtype": "float32"},
                }
                member = SharedExpert(module=source)
                self.assertIs(member.gate_proj.weight, source.gate_proj.weight)
                self.assertEqual(tuple(member.state_dict()), tuple(source.state_dict()))
                self.assertEqual(member.make_transforms(), [])
                x = torch.randn(3, 8).bfloat16().requires_grad_()
                gate, up = source.gate_proj(x).float(), source.up_proj(x).float()
                if limit > 0:
                    gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
                expected = source.down_proj((torch.nn.functional.silu(gate) * up).to(x.dtype))
                torch.testing.assert_close(member(x), expected, rtol=0, atol=0)
                member(x).float().sum().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
        gate, up = torch.randn(2, 8).bfloat16(), torch.randn(2, 8).bfloat16()
        self.assertEqual(swiglu_activation(gate, up, activation_dtype="float32").dtype, torch.float32)

    def test_native_vision_family_calls_and_state(self):
        """Feature: Native vision MLP integration.
        Description: Copy and convert a vision tower containing a separate public MLP.
        Expectation: Projection state keys survive copying and dtype conversion.
        """
        config = SimpleNamespace(v41_vision_hidden_size=8, v41_vision_patch_size=2,
                                 v41_vision_num_attention_heads=2, v41_vision_rope_theta=10000.0,
                                 v41_vision_intermediate_size=12, v41_vision_num_hidden_layers=1)
        vision = DeepseekV41VisionTower(config)
        self.assertIsInstance(vision.norm, RMSNormModule)
        self.assertIsInstance(vision.blocks[0].mlp, SwiGLUMLPModule)
        self.assertIsNone(get_family_build_info(vision.norm))
        self.assertIsNone(get_family_build_info(vision.blocks[0].mlp))
        cloned = deepcopy(vision)
        self.assertIsNot(cloned.norm.weight, vision.norm.weight)
        torch.testing.assert_close(cloned.norm.weight, vision.norm.weight)
        for name in ("gate_proj", "up_proj", "down_proj"):
            self.assertIn(f"blocks.0.mlp.{name}.weight", vision.state_dict())
        self.assertNotIn("blocks.0.mlp.linear_fc1.weight", vision.state_dict())
        vision.bfloat16()
        self.assertEqual(vision.norm.weight.dtype, torch.float32)
        self.assertEqual(vision.blocks[0].mlp.gate_proj.weight.dtype, torch.bfloat16)
        validate_model_init_dtype(vision, "bfloat16")

    def test_explicit_config_and_invalid_contracts(self):
        """Feature: Explicit module construction contracts.
        Description: Supply incompatible activation policies and materialize a meta MLP.
        Expectation: Invalid policies fail and the valid MLP exposes separate state keys.
        """
        for factory in (SharedExpert, MLP):
            with self.subTest(factory=factory.__name__), self.assertRaises(ValueError):
                factory(config=SimpleNamespace(hidden_size=8, intermediate_size=12, bias=False,
                                               return_bias_tuple=False, activation_dtype="float16"))
        for factory, width_name in ((RMSNorm, "hidden_size"), (OffsetRMSNorm, "dim")):
            for options in ({"cast_order": "unknown"}, {"fp32_weight": True},
                            {"source_representation": "scale"}, {"use_fused_ops": True}):
                with self.subTest(factory=factory.__name__, options=options), self.assertRaises(TypeError):
                    factory(**{width_name: 8, **options})
            with self.assertRaises(TypeError):
                factory(module=nn.Module())
            with self.assertRaises(ValueError):
                factory(module=nn.RMSNorm((2, 4), eps=1e-6))
        low_precision = Qwen3_5RMSNorm(8).bfloat16()
        retained = OffsetRMSNorm(module=low_precision)
        self.assertIs(retained.weight, low_precision.weight)
        adopted = OffsetRMSNorm(module=retained)
        self.assertIs(adopted.weight, retained.weight)
        self.assertEqual(adopted.make_transforms(), [])
        self.assertEqual(adopted.weight.dtype, torch.bfloat16)
        source = DeepseekV4MLP(_mlp_config())
        source.limit = 0
        with self.assertRaises(ValueError):
            MLP(module=source)
        config = SimpleNamespace(
            **vars(SharedExpertConfig(8, 12, return_bias_tuple=True)),
            optimized_modules={"shared_expert": {"preserve_source_layout": True}},
        )
        with self.assertRaises(ValueError):
            SharedExpert(config=config)
        with torch.device("meta"):
            separate = MLP(config=SwiGLUMLPConfig(8, 12))
        separate.to_empty(device="cpu")
        separate.reset_parameters()
        self.assertEqual(tuple(separate.state_dict()),
                         ("gate_proj.weight", "up_proj.weight", "down_proj.weight"))
