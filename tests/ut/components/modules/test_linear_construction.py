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
"""Construct Dense family members from path policies without replacing a module tree."""

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from transformers import Qwen3Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Attention

from hyper_parallel.components.modules import (
    CompressedSparseAttention2, DeepseekSparseAttention, GroupedQueryAttention, KPoolSparseAttention,
    MLP, SharedExpert, SpatialMergeProjector,
)
from hyper_parallel.components.modules.linear import Linear, LowPrecisionLinear
from hyper_parallel.components.modules.module_family import (
    FamilyRequest, build_family, get_family_build_info, get_family_construction_context,
)
from hyper_parallel.components.quantization.config import LowPrecisionConfig
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.models.kimi_k3.components.latent_moe import KimiLatentMoE
from hyper_parallel.models.module_build import prepare_model_components
from hyper_parallel.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from hyper_parallel.trainer.config.resolver import resolve_config
from tests.ut.components.modules.test_deepseek_sparse_attention import _config as _dsa_config
from tests.ut.components.quantization.test_mxfp8_memory import IdentityMXOps, PreparedWeight


def _policy(pattern: str, **options) -> LowPrecisionConfig:
    return LowPrecisionConfig(enabled=True, linear=[{"match": pattern, **options}])


def _csa_config() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=32, q_lora_rank=32, num_attention_heads=2, head_dim=32,
        o_groups=2, o_lora_rank=16, rms_norm_eps=1e-6, qk_rope_head_dim=0,
        sliding_window=8, attention_dropout=0.0, layer_types=["sliding_attention"],
        v41_compress_ratios=[2], v41_kv_source_layer_ids=[0], v41_index_source_layer_ids=[0],
        index_n_heads=2, index_head_dim=32, index_topk=4,
    )


class _TestProjection(Linear):
    """A specialized forward without a separate family registration."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply an offset to distinguish the subclass from a regular Linear."""
        return super().forward(inputs) + 1


class TestLinearConstruction(unittest.TestCase):
    """Cover configuration, direct allocation and actual CPU autograd execution."""

    def test_subclass_selection_and_rebuild(self) -> None:
        """Feature: One family constructs the requested projection class.
        Description: Allocate and rebuild an unregistered subclass for all three precision variants.
        Expectation: The subclass owns the parameters and the class stays outside public configuration.
        """
        factory = "hyper_parallel.components.quantization.functional.linear_strategy_factory."
        for variant in ("local", "mxfp8", "hif8"):
            with self.subTest(variant=variant), patch(factory + "validate_npu_runtime"), \
                    patch(factory + "validate_hifloat8_runtime"):
                context = {} if variant == "local" else {
                    "low_precision": _policy("proj", weight_format=variant, act_format=variant),
                }
                module = _TestProjection.from_shape(32, 64, name="proj", context=context)
                info = get_family_build_info(module)
                self.assertIs(info.request.target, Linear)
                self.assertIs(info.request.member_cls, _TestProjection)
                self.assertNotIn("member_cls", info.request.kwargs)
                self.assertEqual(info.resolved.variant, variant)
                for projection in (module, build_family(info.request, context=context, module_fqn="proj")):
                    self.assertIs(type(projection), _TestProjection)
                    self.assertEqual(tuple(projection.state_dict()), ("weight", "bias"))
                    self.assertEqual(bool(projection.quantized_parameter_specs()), variant != "local")
                    self.assertFalse(projection._hp_module_replacement)
                if variant == "local":
                    inputs = torch.zeros(1, 32)
                    torch.testing.assert_close(module(inputs), module.bias.unsqueeze(0) + 1)
        with self.assertRaisesRegex(TypeError, "unknown replacement arguments"):
            FamilyRequest(Linear, {"member_cls": _TestProjection})
        with self.assertRaisesRegex(TypeError, "subclass"):
            FamilyRequest(Linear, {}, member_cls=nn.Linear)

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_projection_from_linear(self, probe) -> None:
        """Feature: Reuse loaded projection state.
        Description: Adopt both plain and already quantized sources into a specialized subclass.
        Expectation: Preserve mode, parameter identity, recipes and the requested class on rebuild.
        """
        plain = nn.Linear(32, 64).eval()
        selected = Linear.from_shape(32, 64, name="q", context={"low_precision": _policy("q")}).eval()
        for source in (plain, selected):
            with self.subTest(source=type(source)):
                projection = _TestProjection.from_linear(source)
                self.assertIs(type(projection), _TestProjection)
                self.assertIs(projection.weight, source.weight)
                self.assertIs(projection.bias, source.bias)
                self.assertFalse(projection.training)
                self.assertIs(projection.strategy, getattr(source, "strategy", None))
                self.assertIs(get_family_build_info(projection).request.member_cls, _TestProjection)
        probe.assert_called_once()

    def test_absorbed_kv_stays_plain(self) -> None:
        """
        Feature: Absorbed KV projections.
        Description: Construct DSA and KPool with and without a matching precision rule.
        Expectation: KV remains an ordinary Linear and unsupported requests report its path.
        """
        for factory in (DeepseekSparseAttention, KPoolSparseAttention):
            with self.subTest(factory=factory):
                config = _dsa_config()
                config.rms_norm_eps = 1e-6
                if factory is KPoolSparseAttention:
                    config.qk_rope_head_dim = 0
                    config.index_kpool = 4
                    config.index_kpool_always_select_tail = True
                layer = factory(config=config, layer_idx=0, module_fqn="attn")
                self.assertIs(type(layer.kv_b_proj), nn.Linear)
                for fmt in ("mxfp8", "hif8"):
                    policy = _policy("attn.kv_b_proj", weight_format=fmt, act_format=fmt)
                    with self.assertRaisesRegex(ValueError, r"attn\.kv_b_proj.*unsupported"):
                        factory(config=config, layer_idx=0, module_fqn="attn", context={"low_precision": policy})

    def setUp(self) -> None:
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())

    def test_yaml_rules_roundtrip_and_conflicts(self) -> None:
        """Parse rules without replacement declarations and reject ambiguous matches."""
        config = resolve_config({
            "model": {"_target_": "torch.nn.Identity"},
            "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.01},
            "training": {"low_precision": {"enabled": True, "linear": [
                {"match": "model.layers.*.self_attn.q_proj", "weight_format": "hif8", "act_format": "hif8"},
            ]}},
        })
        policy = config.training.low_precision
        restored = LowPrecisionConfig(**policy.to_dict())
        self.assertEqual(restored.linear, policy.linear)
        self.assertEqual(restored.resolve_linear_scheme("model.layers.2.self_attn.q_proj").weight_format, "hif8")
        self.assertIsNone(restored.resolve_linear_scheme("model.layers.2.self_attn.k_proj"))
        disabled = LowPrecisionConfig(enabled=False, linear=[{"match": "*"}])
        self.assertIsNone(disabled.resolve_linear_scheme("q_proj"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            LowPrecisionConfig(linear=[{"match": "*"}, {"match": "*"}])
        ambiguous = LowPrecisionConfig(enabled=True, linear=[{"match": "*"}, {"match": "*.q_proj"}])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            ambiguous.resolve_linear_scheme("attn.q_proj")
        for invalid in ({"match": ""}, {"match": "*", "weight_format": "mxfp4"}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                LowPrecisionConfig(linear=[invalid])

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_hifloat8_runtime")
    def test_shape_allocation_formats_and_meta(self, hif8_probe, mxfp8_probe) -> None:
        """Allocate selected parameters with the requested dtype, device and bias."""
        for fmt, shape in (("mxfp8", (32, 64)), ("hif8", (7, 13))):
            policy = _policy("attn.q_proj", weight_format=fmt, act_format=fmt)
            with self.subTest(fmt=fmt):
                linear = Linear.from_shape(*shape, bias=False, module_fqn="attn.q_proj",
                                           context={"low_precision": policy}, device="meta", dtype=torch.float64)
                self.assertIsInstance(linear, LowPrecisionLinear)
                info = get_family_build_info(linear)
                self.assertEqual(info.origin, "direct")
                self.assertEqual(info.resolved.variant, fmt)
                self.assertIsNone(info.resolved.family.sharding)
                self.assertEqual(linear.weight.shape, (shape[1], shape[0]))
                self.assertEqual(linear.weight.dtype, torch.float64)
                self.assertTrue(linear.weight.is_meta)
                self.assertIsNone(linear.bias)
        hif8_probe.assert_called_once()
        mxfp8_probe.assert_called_once()
        plain = Linear.from_shape(7, 13, context={"low_precision": _policy("other")})
        self.assertIs(type(plain), nn.Linear)
        with self.assertRaisesRegex(ValueError, "specialized"):
            Linear.from_shape(32, 32, module_fqn="q", context={"low_precision": _policy("*")},
                              low_precision_supported=False)
        with self.assertRaisesRegex(ValueError, "multiples of 32"):
            Linear.from_shape(7, 13, module_fqn="q", context={"low_precision": _policy("*")})
        with self.assertRaisesRegex(NotImplementedError, "pipeline"):
            Linear.from_shape(32, 32, context={"pp": True, "low_precision": _policy("*")})

    def test_selected_linear_forward_backward_and_update(self) -> None:
        """Exercise real Dense autograd using the established identity quantization adapter."""
        strategy = MXFP8LinearStrategy(MXFP8Quantizer(npu_ops=IdentityMXOps()))
        with patch(
            "hyper_parallel.components.modules.linear.linear_family.build_linear_strategy", return_value=strategy,
        ):
            torch.manual_seed(12)
            linear = Linear.from_shape(32, 32, module_fqn="q", context={"low_precision": _policy("q")})
        reference = nn.Linear(32, 32)
        reference.load_state_dict(linear.state_dict())
        inputs = torch.randn(4, 32, requires_grad=True)
        expected_inputs = inputs.detach().clone().requires_grad_()
        prepared_weight = PreparedWeight.apply(linear.weight, strategy.quantizer)
        actual = torch.func.functional_call(linear, {"weight": prepared_weight}, (inputs,))
        expected = reference(expected_inputs)
        gradient = torch.randn_like(actual)
        actual.backward(gradient)
        expected.backward(gradient)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(inputs.grad, expected_inputs.grad)
        for parameter, expected_parameter in zip(linear.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, expected_parameter.grad)
        torch.optim.SGD(linear.parameters(), lr=0.01, foreach=False).step()
        torch.optim.SGD(reference.parameters(), lr=0.01, foreach=False).step()
        for parameter, expected_parameter in zip(linear.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter, expected_parameter)

    def test_csa2_plain_initialization_matches_original_parameter_tree(self) -> None:
        """Preserve seeded standard and grouped weights when adopting the source layout."""
        config = _csa_config()
        torch.manual_seed(37)
        reference = DeepseekV4Attention(config, 0)
        torch.manual_seed(37)
        actual = CompressedSparseAttention2(config=config)
        # Sinks are intentionally empty until the enclosing model initializes them.
        self.assertEqual(actual.sinks.shape, reference.sinks.shape)
        for name, parameter in reference.named_parameters():
            if name != "sinks":
                torch.testing.assert_close(actual.get_parameter(name), parameter, rtol=0, atol=0)

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_csa2_child_paths_and_unmatched_rule(self, probe) -> None:
        """Nested Indexer paths inherit the parent context while grouped weights remain ordinary."""
        del probe
        config = _csa_config()
        policy = _policy("attn.indexer.q_b_proj")
        selected = CompressedSparseAttention2(config=config, module_fqn="attn", context={"low_precision": policy})
        self.assertIsInstance(selected.indexer.q_b_proj, LowPrecisionLinear)
        self.assertIs(type(selected.q_a_proj), nn.Linear)
        self.assertNotIsInstance(selected.o_a_proj, LowPrecisionLinear)
        self.assertEqual(get_family_construction_context()[0], "")
        bad = _policy("attn.missing_proj")
        model = nn.Module()
        model.attn = CompressedSparseAttention2(config=config, module_fqn="attn", context={"low_precision": bad})
        with self.assertRaisesRegex(ValueError, "matched no supported"):
            prepare_model_components(model, {"low_precision": bad})

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_native_model_paths_and_context_restoration(self, probe) -> None:
        """A native model receives the same path policy through its normal constructor."""
        del probe
        config = Qwen3Config.from_dict({
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "use_cache": False,
        })
        policy = LowPrecisionConfig(enabled=True, linear=[
            {"match": "model.layers.*.self_attn.q_proj"}, {"match": "model.layers.1.mlp.up_proj"},
        ])
        torch.manual_seed(23)
        reference = Qwen3ForCausalLM(copy.deepcopy(config))
        torch.manual_seed(23)
        selected = Qwen3ForCausalLM(copy.deepcopy(config), context={"low_precision": policy})
        for index, layer in enumerate(selected.model.layers):
            self.assertIs(type(layer.mlp.up_proj), LowPrecisionLinear if index == 1 else nn.Linear)
            self.assertIs(type(layer.mlp.down_proj), nn.Linear)
            self.assertIsInstance(layer.self_attn.q_proj, LowPrecisionLinear)
            self.assertIs(type(layer.self_attn.k_proj), nn.Linear)
        self.assertEqual(tuple(selected.state_dict()), tuple(reference.state_dict()))
        for name, parameter in selected.named_parameters():
            torch.testing.assert_close(parameter, reference.get_parameter(name), rtol=0, atol=0)
        prepare_model_components(selected, {"low_precision": policy})
        self.assertIs(type(Linear.from_shape(32, 32, name="q_proj")), nn.Linear)
        bad = _policy("attn.q_proj", weight_format="mxfp8", act_format="mxfp8")
        tiny = SimpleNamespace(hidden_size=7, num_attention_heads=1, num_key_value_heads=1, head_dim=7,
                               attention_bias=False, attention_dropout=0.0, rms_norm_eps=1e-6)
        with self.assertRaisesRegex(ValueError, "multiples of 32"):
            GroupedQueryAttention(config=tiny, fuse_qkv=False, module_fqn="attn", context={"low_precision": bad})
        self.assertEqual(get_family_construction_context()[0], "")

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_family_projection_paths(self, probe) -> None:
        """
        Feature: Direct construction of independent family projections.
        Description: Match a single child in each supported MLP layout, shared expert and spatial projector.
        Expectation: Only the selected projection binds the rule in both shared expert layouts.
        """
        del probe
        config = SimpleNamespace(hidden_size=32, intermediate_size=64, hidden_act="situ", bias=False,
                                 num_layers=1, return_bias_tuple=False)
        spatial = SimpleNamespace(input_size=32, hidden_size=64, output_size=32, downsample_ratio=2, bias=True)
        for factory, settings, target, other in (
            (MLP, config, "gate_proj", "down_proj"),
            (MLP, SimpleNamespace(**vars(config), mlp_state_layout="w1_w3_w2"), "w3", "w2"),
            (SharedExpert, SimpleNamespace(**vars(config), preserve_source_layout=True), "down_proj", "up_proj"),
            (SpatialMergeProjector, spatial, "w1", "w2"),
        ):
            with self.subTest(factory=factory, target=target):
                context = {"low_precision": _policy(f"block.{target}")}
                layer = factory(config=settings, context=context, module_fqn="block")
                self.assertIsInstance(getattr(layer, target), LowPrecisionLinear)
                self.assertIs(type(getattr(layer, other)), nn.Linear)
        for target, other in (("linear_fc1", "linear_fc2"), ("linear_fc2", "linear_fc1")):
            with self.subTest(target=target):
                context = {"low_precision": _policy(f"block.{target}")}
                fused = SharedExpert(config=config, module_fqn="block", context=context)
                self.assertEqual(get_family_build_info(getattr(fused, target)).resolved.variant, "mxfp8")
                self.assertEqual(get_family_build_info(getattr(fused, other)).resolved.variant, "local")
                self.assertIsNone(getattr(fused, other).strategy)

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_fuse_separate_shared_projections(self, probe) -> None:
        """Feature: Build packed low precision projections from a separate shared expert.
        Description: Select both packed names while preserving the source parameter values.
        Expectation: FC1 concatenates gate and up, FC2 reuses down, and both bind the policy.
        """
        del probe
        config = SimpleNamespace(hidden_size=32, intermediate_size=64, hidden_act="silu", bias=True,
                                 num_layers=1, return_bias_tuple=False)
        source = SharedExpert(config=SimpleNamespace(**vars(config), preserve_source_layout=True))
        context = {"low_precision": _policy("block.linear_fc*")}
        fused = SharedExpert(module=source, module_fqn="block", context=context)
        for layer in (fused.linear_fc1, fused.linear_fc2):
            self.assertEqual(get_family_build_info(layer).resolved.variant, "mxfp8")
        for key in ("weight", "bias"):
            packed = torch.cat((getattr(source.gate_proj, key), getattr(source.up_proj, key)))
            torch.testing.assert_close(getattr(fused.linear_fc1, key), packed)
            self.assertIs(getattr(fused.linear_fc2, key), getattr(source.down_proj, key))

    @patch("hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime")
    def test_kimi_nested_projection_paths(self, probe) -> None:
        """
        Feature: Kimi latent MoE nested MLP construction.
        Description: Select a latent projection and one nested shared projection.
        Expectation: The child family retains the outer path and restores it for the latent branch.
        """
        del probe
        config = SimpleNamespace(
            hidden_size=64, num_experts=4, num_experts_per_token=2, hidden_act="situ",
            routed_expert_hidden_size=32, moe_intermediate_size=32, num_shared_experts=1,
            activation_situ_beta=4.0, activation_situ_linear_beta=25.0, moe_router_activation_func="sigmoid",
            moe_renormalize=True, routed_scaling_factor=1.0, quantile_balance_num_bins=128,
        )
        policy = LowPrecisionConfig(enabled=True, linear=[
            {"match": "layer.mlp.shared_experts.gate_proj"}, {"match": "layer.mlp.routed_expert_up_proj"},
        ])
        layer = KimiLatentMoE(config=config, module_fqn="layer.mlp", context={"low_precision": policy})
        self.assertIsInstance(layer.shared_experts.gate_proj, LowPrecisionLinear)
        self.assertIsInstance(layer.routed_expert_up_proj, LowPrecisionLinear)
        self.assertIs(type(layer.routed_expert_down_proj), nn.Linear)
        self.assertIs(type(layer.shared_experts.up_proj), nn.Linear)
