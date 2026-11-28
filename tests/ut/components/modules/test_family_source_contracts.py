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
from unittest.mock import patch
from copy import deepcopy
from types import SimpleNamespace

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
from hyper_parallel.components.modules import RMSNorm, OffsetRMSNorm, SharedExpert, SwiGLUMLP, get_family_build_info
from hyper_parallel.components.modules.mlp import swiglu_activation, SwiGLUMLPModule
from hyper_parallel.components.modules.common.rms_norm import RMSNormModule
from hyper_parallel.models.deepseek_v41.vision import DeepseekV41VisionTower
from hyper_parallel.models._transformers.model_builder import validate_model_init_dtype
from tests.common.mark_utils import arg_mark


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

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_hf_direct_norm_parameters_and_kernel_delegation(self):
        """Feature: RMSNorm family integration.
        Description: HF direct-scale replacements preserve parameters and call the fused functional.
        Expectation: Replacement reuses the source scale and forwards its epsilon.
        """
        for source_type in (Qwen3RMSNorm, DeepseekV3RMSNorm, DeepseekV32RMSNorm, DeepseekV4RMSNorm):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(source=source_type.__name__, dtype=dtype):
                    source = source_type(8, eps=1e-6).to(dtype=dtype)
                    member = RMSNorm(module=source)
                    self.assertIs(member.weight, source.weight)
                    values = torch.randn(3, 8, dtype=dtype)
                    output = torch.empty_like(values)
                    with patch("hyper_parallel.components.modules.common.rms_norm._rms_norm",
                               return_value=output) as kernel:
                        self.assertIs(member(values), output)
                    kernel.assert_called_once_with(values, source.weight, member.eps)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_offset_source_converts_to_direct_scale_and_state(self):
        """Feature: RMSNorm family integration.
        Description: HF offsets convert to a direct scale while preserving the checkpoint inverse.
        Expectation: Offset conversion and checkpoint restoration preserve direct scales.
        """
        source = Qwen3_5RMSNorm(8).bfloat16()
        nn.init.uniform_(source.weight, -0.3, 0.3)
        original = source.state_dict()["weight"].clone()
        member = OffsetRMSNorm(module=source)
        torch.testing.assert_close(member.weight, original + 1)
        torch.testing.assert_close(source.weight, original)
        restored = OffsetRMSNorm(hidden_size=8, eps=1e-5).bfloat16()
        restored.load_state_dict(member.state_dict())
        torch.testing.assert_close(restored.weight, member.weight)
        adopted = OffsetRMSNorm(module=member)
        self.assertIs(adopted.weight, member.weight)
        converter = member.make_transforms()[0].operations[0]
        converted = converter.convert({"weight": original}, ["weight"], ["weight"])
        torch.testing.assert_close(converted["weight"], member.weight)

    def test_hf_mlp_and_shared_sources(self):
        """Actual Qwen/DeepSeek projection and activation contracts survive fusion."""
        for source_type in (Qwen2MoeMLP, Qwen3MLP, Qwen3_5MLP, Qwen3_5MoeMLP,
                            DeepseekV3MLP, DeepseekV32MLP, DeepseekV4MLP):
            for factory in (SwiGLUMLP, SharedExpert):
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
                        if factory is SwiGLUMLP:
                            for name in ("gate_proj", "up_proj", "down_proj"):
                                torch.testing.assert_close(getattr(member, name).weight.grad,
                                                           getattr(reference, name).weight.grad, atol=2e-2, rtol=2e-2)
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
                member = SharedExpert(module=source, preserve_source_layout=True,
                                      swiglu_limit=limit, activation_dtype="float32")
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

    def test_mlp_activation_settings_from_config_and_source(self):
        """Config and source metadata retain clamping and activation precision through both constructors."""
        for limit, dtype in ((0.0, "float32"), (0.3, "input"), (0.3, None)):
            config = SimpleNamespace(hidden_size=8, intermediate_size=12, bias=False,
                                     swiglu_limit=limit, activation_dtype=dtype)
            source = SwiGLUMLPModule(config=config).bfloat16()
            resolved_dtype = dtype if dtype is not None else "float32"
            for factory in (SwiGLUMLP, SwiGLUMLPModule):
                for construction in ({"config": config}, {"module": source}):
                    with self.subTest(limit=limit, dtype=dtype, factory=factory.__name__,
                                      construction=next(iter(construction))):
                        member = factory(**construction).bfloat16()
                        self.assertEqual(member.swiglu_limit, limit)
                        self.assertEqual(member.activation_dtype, resolved_dtype)
                        x = torch.linspace(-6, 6, 48, dtype=torch.bfloat16).reshape(2, 3, 8)
                        gate, up = member.gate_proj(x), member.up_proj(x)
                        if resolved_dtype == "float32":
                            gate, up = gate.float(), up.float()
                        if limit > 0:
                            gate = torch.minimum(gate, gate.new_tensor(limit))
                            up = torch.minimum(torch.maximum(up, up.new_tensor(-limit)), up.new_tensor(limit))
                        expected = member.down_proj((torch.nn.functional.silu(gate) * up).to(x.dtype))
                        torch.testing.assert_close(member(x), expected, rtol=0, atol=0)

    def test_native_vision_family_calls_and_state(self):
        """Real vision reuses public members while tracked provenance awaits the external copy fix."""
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
        self.assertIn("blocks.0.mlp.gate_proj.weight", vision.state_dict())
        self.assertNotIn("blocks.0.mlp.linear_fc1.weight", vision.state_dict())
        vision.bfloat16()
        self.assertEqual(vision.norm.weight.dtype, torch.float32)
        self.assertEqual(vision.blocks[0].mlp.gate_proj.weight.dtype, torch.bfloat16)
        validate_model_init_dtype(vision, "bfloat16")

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
              card_mark="onecard", essential_mark="essential")
    def test_explicit_config_and_invalid_contracts(self):
        """Feature: RMSNorm family integration.
        Description: Incompatible policies fail rather than silently changing activation/state semantics.
        Expectation: Unsupported configurations fail during construction.
        """
        for factory in (SharedExpert, SwiGLUMLP):
            with self.subTest(factory=factory.__name__), self.assertRaises(ValueError):
                config = SimpleNamespace(hidden_size=8, intermediate_size=12, bias=False,
                                         return_bias_tuple=False, activation_dtype="float16")
                factory(config=config)
        source = DeepseekV4MLP(_mlp_config())
        source.limit = 0
        with self.assertRaises(ValueError):
            SwiGLUMLP(module=source)
        with self.assertRaises(ValueError):
            SharedExpert(config=SharedExpertConfig(8, 12, return_bias_tuple=True), preserve_source_layout=True)
        with torch.device("meta"):
            separate = SwiGLUMLP(config=SwiGLUMLPConfig(8, 12))
        separate.to_empty(device="cpu")
        separate.reset_parameters()
        self.assertEqual(tuple(separate.state_dict()), ("gate_proj.weight", "up_proj.weight", "down_proj.weight"))
