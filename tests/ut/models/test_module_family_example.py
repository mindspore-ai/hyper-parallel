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
"""Acceptance of the documented user API without fixture registration calls."""

import copy
import importlib
import unittest
from unittest.mock import patch

import torch
from transformers import (
    DeepseekV2Config, DeepseekV2ForCausalLM, DeepseekV3Config, DeepseekV3ForCausalLM, Qwen2MoeConfig,
    Qwen2MoeForCausalLM, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
)

from examples.torch.module_family import CausalAttention, DecoderConfig, FamilyDecoder, GroupedExperts
from hyper_parallel.components.modules.family import get_module_family
from hyper_parallel.distributed import ShardingPlanner
from hyper_parallel.distributed.mesh import LogicalDeviceMesh
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models.deepseek_v3.deepseek_v3_spec import MODEL_SPEC as V3_SPEC
from hyper_parallel.models.deepseek_v3.deepseek_v3_spec import V2_SPEC
from hyper_parallel.models.module_build import build_module_context, prepare_model_components
from hyper_parallel.models.qwen2_moe.qwen2_moe_spec import MODEL_SPEC as QWEN2_MOE_SPEC
from hyper_parallel.models.qwen3.qwen3_spec import MODEL_SPEC as QWEN3_SPEC
from hyper_parallel.models.qwen3_moe.qwen3_moe_spec import MODEL_SPEC as QWEN3_MOE_SPEC
from tests.common.grouped_experts_family import mock_grouped_expert_kernels
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
class TestPublicModuleFamilyExample(unittest.TestCase):
    """Exercise final public construction, real math and ordinary optimization."""

    def setUp(self) -> None:
        """Keep model initialization from changing other tests' RNG streams."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def test_import_and_repeated_public_construction(self) -> None:
        """Feature: User imports install model-owned family declarations.
        Description: Build twice through the public facade without register/prepare calls.
        Expectation: Both models train and every owned weight receives finite gradients.
        """
        self.assertIsNotNone(get_module_family(CausalAttention))
        self.assertIsNotNone(get_module_family(GroupedExperts))
        auto = importlib.import_module("hyper_parallel.models._transformers.auto_model")
        with patch.object(auto, "_current_device", return_value=torch.device("cpu")):
            for _ in range(2):
                model = HyperAutoModelForCausalLM.from_config(
                    DecoderConfig(top_k=4), model_factory=FamilyDecoder, torch_dtype=torch.float32)
                optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
                inputs = torch.randn(2, 4, 8, requires_grad=True)
                before = {name: value.detach().clone() for name, value in model.named_parameters()}
                outputs = model(inputs)
                self.assertEqual(tuple(outputs.shape), (2, 4, 8))
                outputs.square().mean().backward()
                self.assertTrue(torch.isfinite(inputs.grad).all())
                for param in model.parameters():
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all())
                optimizer.step()
                self.assertTrue(any(not torch.equal(value, before[name])
                                    for name, value in model.named_parameters()))

    def test_local_stages_and_causal_mask(self) -> None:
        """Feature: Ordinary members compute real algorithms with identity transport.
        Description: Alter future tokens and compare the unchanged causal prefix.
        Expectation: No collective is entered and the first token output is unchanged.
        """
        model = FamilyDecoder(DecoderConfig())
        inputs = torch.randn(2, 4, 8)
        changed = inputs.clone()
        changed[:, 1:] += 100
        with patch("torch.distributed.all_to_all_single", side_effect=AssertionError("collective")), \
                patch("torch.distributed.all_gather", side_effect=AssertionError("collective")):
            torch.testing.assert_close(model(inputs)[:, :1], model(changed)[:, :1])

    def test_invalid_dimensions_fail_before_construction(self) -> None:
        """Feature: Public model config validates the structural contract.
        Description: Supply invalid head division and expert selection counts.
        Expectation: Invalid structures fail with useful ValueError messages.
        """
        for kwargs in ({"hidden_size": 7}, {"top_k": 5}, {"num_experts": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DecoderConfig(**kwargs)


class TestNativeTextFamilies(unittest.TestCase):
    """Compare selected family defaults with the original HF computation."""

    @mock_grouped_expert_kernels()
    def test_deepseek_dense_to_moe_source_parity(self) -> None:
        """Both V2 and V3 preserve logits and gradients across their latent weight layouts."""
        for config_cls, model_cls, spec, layout in (
            (DeepseekV2Config, DeepseekV2ForCausalLM, V2_SPEC, "bnsd"),
            (DeepseekV3Config, DeepseekV3ForCausalLM, V3_SPEC, "bsnd"),
        ):
            with self.subTest(model=spec.model_type):
                config = config_cls(
                    hidden_size=32, intermediate_size=48, moe_intermediate_size=16, num_hidden_layers=2,
                    first_k_dense_replace=1, n_routed_experts=4, n_shared_experts=1, n_group=1, topk_group=1,
                    num_experts_per_tok=2, num_attention_heads=2, num_key_value_heads=2, q_lora_rank=8,
                    kv_lora_rank=8, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8, vocab_size=64,
                    use_cache=False,
                )
                config._attn_implementation = "eager"
                source = model_cls(config).eval()
                adopted = copy.deepcopy(source)
                source_parameters = dict(adopted.named_parameters())
                target, _ = prepare_model_components(
                    adopted, build_module_context(model_spec=spec, config=config),
                )
                self.assertIsNotNone(ShardingPlanner().plan(target, LogicalDeviceMesh(("dp",), (1,))))
                attention = target.model.layers[0].self_attn
                self.assertEqual(attention.key_expansion_layout, layout)
                self.assertEqual(attention.fuse_latent_qkv, spec is V3_SPEC)
                if spec is V2_SPEC:
                    self.assertEqual(target.model.rotary_emb.output_format, "complex")
                    for name, parameter in target.named_parameters():
                        self.assertIs(parameter, source_parameters[name])

                ids = torch.tensor([[1, 2, 3, 4]])
                expected, actual = source(input_ids=ids).logits, target(input_ids=ids).logits
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                expected.square().mean().backward()
                actual.square().mean().backward()
                reference = dict(source.named_parameters())
                for name, parameter in target.named_parameters():
                    if ".linear_qkv." in name:
                        q = reference[name.replace(".linear_qkv.", ".q_a_proj.")]
                        kv = reference[name.replace(".linear_qkv.", ".kv_a_proj_with_mqa.")]
                        torch.testing.assert_close(parameter, torch.cat((q, kv)), rtol=0, atol=0)
                        expected_gradient = torch.cat((q.grad, kv.grad))
                    else:
                        expected_gradient = reference[name].grad
                    torch.testing.assert_close(parameter.grad, expected_gradient, rtol=1e-4, atol=1e-6)

    @mock_grouped_expert_kernels()
    def test_qwen_dense_and_moe_source_parity(self) -> None:
        """Dense, shared-expert and routed-only defaults agree with HF on padded CPU inputs."""
        ids = torch.tensor([[1, 2, 3, 4], [5, 6, 0, 0]])
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
        for config_cls, model_cls, spec, experts in (
            (Qwen3Config, Qwen3ForCausalLM, QWEN3_SPEC, {}),
            (Qwen2MoeConfig, Qwen2MoeForCausalLM, QWEN2_MOE_SPEC, {"shared_expert_intermediate_size": 12}),
            (Qwen3MoeConfig, Qwen3MoeForCausalLM, QWEN3_MOE_SPEC, {}),
        ):
            with self.subTest(model=spec.model_type):
                if spec is not QWEN3_SPEC:
                    experts = {"moe_intermediate_size": 8, "num_experts": 4, "num_experts_per_tok": 2, **experts}
                config = config_cls(
                    hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                    num_key_value_heads=1, head_dim=8, vocab_size=32, use_cache=False, **experts,
                )
                config._attn_implementation = "eager"
                source = model_cls(config).eval()
                target, _ = prepare_model_components(
                    copy.deepcopy(source), build_module_context(model_spec=spec, config=config),
                )
                expected = source(input_ids=ids, attention_mask=mask).logits
                actual = target(input_ids=ids, attention_mask=mask).logits
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                expected.square().mean().backward()
                actual.square().mean().backward()
                reference = dict(source.named_parameters())
                for name, parameter in target.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    if name in reference:
                        torch.testing.assert_close(parameter.grad, reference[name].grad, rtol=1e-4, atol=1e-6)
