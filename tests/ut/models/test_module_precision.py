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
"""Module-scoped precision through the shared AutoModel preparation pipeline."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers import PretrainedConfig
from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

from hyper_parallel.components.modules import CompressedSparseAttention2, GroupedExperts, module_family as registry
from hyper_parallel.components.modules.linear import LowPrecisionLinear
from hyper_parallel.components.modules.module_family import FamilyRequest, collect_family_modules, get_family_build_info
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.quantization.config import (
    CSA2PrecisionConfig, GroupedExpertsPrecisionConfig, LowPrecisionConfig,
)
from hyper_parallel.distributed.mesh import DistributedSetup
from hyper_parallel.models._transformers import HyperAutoModelForCausalLM
from hyper_parallel.models.deepseek_v41.configuration_deepseek_v41 import DeepseekV41BuildOptions
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import (
    DSparkMoE, DeepseekV41DecoderLayer, deepseek_v41_dspark,
)
from hyper_parallel.models.module_build import build_module_context, prepare_model_components
from hyper_parallel.trainer.config.resolver import normalize_value
from tests.common.module_family_fixtures import LinearConfig, LinearFamily, MegaLinear, register_linear_family


class TestModulePrecisionConfig(unittest.TestCase):
    """Typed YAML and Python policies share validation and serialization."""

    def test_yaml_and_python_roundtrip(self):
        """Nested formats, one rule and rule lists normalize without losing their match."""
        raw = {
            "enabled": True,
            "grouped_experts": {"match": "experts", "fused": True},
            "compressed_sparse_attention2": [
                {"match": ["attention"], "indexer_qk": {"act_format": "mxfp4"},
                 "main_kv": {"act_format": "fp4_e2m1", "scale_format": "e4m3"},
                 "swa_kv": {"act_format": "fp8_e4m3"},
                 "linear_format": "mxfp8", "quantized_linears": ["q_a_proj", "o_b_proj"]},
            ],
        }
        python_config = LowPrecisionConfig(**raw)
        yaml_config = normalize_value(raw, LowPrecisionConfig, path="training.low_precision")
        self.assertEqual(python_config, yaml_config)
        self.assertIsInstance(yaml_config.grouped_experts[0], GroupedExpertsPrecisionConfig)
        self.assertIsInstance(yaml_config.compressed_sparse_attention2[0], CSA2PrecisionConfig)
        self.assertEqual(yaml_config.compressed_sparse_attention2[0].swa_kv.scale_format, "e8m0")
        self.assertEqual(LowPrecisionConfig(**yaml_config.to_dict()), yaml_config)

    def test_invalid_policies(self):
        """Malformed rules and unsupported combinations fail before backend loading."""
        cases = (
            {"grouped_experts": {"match": []}},
            {"grouped_experts": {"match": ["experts", "experts"]}},
            {"grouped_experts": {"fused": 1}},
            {"grouped_experts": {"fused": True, "weight_format": "mxfp4"}},
            {"grouped_experts": {"is_fake_quantize": True}},
            {"grouped_experts": {}, "dtype_schemes": {"old": {}}},
            {"compressed_sparse_attention2": {}},
            {"compressed_sparse_attention2": {"linear_format": "mxfp8"}},
            {"compressed_sparse_attention2": {"quantized_linears": ["q_a_proj"]}},
            {"compressed_sparse_attention2": {"linear_format": "mxfp8", "quantized_linears": ["o_a_proj"]}},
            {"compressed_sparse_attention2": {"main_kv": {"act_format": "fp4_e2m1", "scale_format": "bad"}}},
        )
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises((ValueError, TypeError)):
                LowPrecisionConfig(**raw)


def _attention_config():
    """Small aligned projections with a real CSA2 source and a reuse layer."""
    config = DeepseekV4Config.from_dict({
        "vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 32, "q_lora_rank": 32, "o_lora_rank": 32, "o_groups": 2,
        "index_n_heads": 2, "index_head_dim": 32, "index_topk": 2, "partial_rotary_factor": 0.5,
        "n_routed_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 64,
        "layer_types": ["sliding_attention", "sliding_attention"], "mlp_layer_types": ["moe", "moe"],
    })
    config.v41_compress_ratios = [2, 2]
    config.v41_kv_source_layer_ids = [0]
    config.v41_index_source_layer_ids = [0]
    return config


def _model(*, context=None, activation_dtype="input", activation=None, megakernel=False,
           experts_fqn="experts"):
    """Compose actual families so selection and parameter adoption are exercised."""
    model = nn.Module()
    model.experts = GroupedExperts(config=GroupedExpertsConfig(
        num_experts=2, hidden_size=32, intermediate_size=64, num_layers=1, routing_weight_mode="output",
        activation_dtype=activation_dtype, activation=activation,
    ), module_fqn=experts_fqn, context=context, megakernel=megakernel)
    model.other_experts = GroupedExperts(config=GroupedExpertsConfig(
        num_experts=2, hidden_size=32, intermediate_size=64, num_layers=1, routing_weight_mode="output",
    ), module_fqn="other_experts", context=context)
    model.attention = CompressedSparseAttention2(
        config=_attention_config(), layer_idx=0, module_fqn="attention", context=context,
    )
    model.reuse_attention = CompressedSparseAttention2(
        config=_attention_config(), layer_idx=1, module_fqn="reuse_attention", context=context,
    )
    return model


def _prepare(model, policy):
    """Use the same build context and preparation entry as HyperAutoModel."""
    context = build_module_context(low_precision_config=policy)
    return prepare_model_components(model, context)[0]


class TestModulePrecisionBinding(unittest.TestCase):
    """Select scoped precision at first construction; preparation only audits it."""

    def setUp(self):
        """Only bypass hardware capability checks, keeping real selection and constructors."""
        for name in (
            "hyper_parallel.components.quantization.functional.strategy_factory.validate_npu_gmm_runtime",
            "hyper_parallel.components.quantization.functional.strategy_factory.validate_hifloat8_gmm_runtime",
            "hyper_parallel.components.quantization.functional.strategy_factory.validate_w4a8_gmm_runtime",
            "hyper_parallel.components.quantization.functional.strategy_factory.validate_fake_w4a8_gmm_runtime",
            "hyper_parallel.components.quantization.functional.linear_strategy_factory.validate_npu_runtime",
            "hyper_parallel.components.modules.moe.grouped_experts.quantized_grouped_experts.validate_npu_gmm_runtime",
            "hyper_parallel.components.modules.moe.grouped_experts."
            "quantized_grouped_experts.validate_npu_swiglu_runtime",
        ):
            check = patch(name)
            check.start()
            self.addCleanup(check.stop)

    def test_first_construction_selects_precision_without_preparation_rebuild(self):
        """Matched members are already quantized before preparation and keep the same identities."""
        policy = LowPrecisionConfig(enabled=True,
            grouped_experts={"match": "experts", "fused": True},
            compressed_sparse_attention2={
                "match": "attention", "indexer_qk": {"act_format": "mxfp4"},
                "main_kv": {"act_format": "fp4_e2m1", "scale_format": "e4m3"},
                "swa_kv": {"act_format": "fp8_e4m3"}, "linear_format": "mxfp8",
                "quantized_linears": ["q_a_proj", "q_b_proj", "o_b_proj"],
            })
        context = build_module_context(low_precision_config=policy)
        with patch.object(registry, "_build_family_member", wraps=registry._build_family_member) as build:
            model = _model(context=context)
            calls = build.call_count
            self.assertEqual(get_family_build_info(model.experts).resolved.variant, "local_fused_mxfp8")
            self.assertIsNotNone(model.attention._main_kv_qat_strategy)
            self.assertIsNotNone(model.attention.indexer._qk_policy)
            self.assertIsInstance(model.attention.q_a_proj, LowPrecisionLinear)
            before = dict(model.named_modules())
            parameters = dict(model.named_parameters())
            model.experts_alias = model.experts
            prepare_model_components(model, context)
            self.assertEqual(build.call_count, calls)
        for name, module in before.items():
            self.assertIs(model.get_submodule(name), module)
        for name, parameter in parameters.items():
            self.assertIs(model.get_parameter(name), parameter)
        self.assertIs(model.experts_alias, model.experts)
        self.assertIsNone(model.reuse_attention._swa_kv_qat_strategy)
        self.assertNotIsInstance(model.attention.kv_proj, LowPrecisionLinear)

    def test_cache_rules_have_independent_formats(self):
        """Cache formats are bound independently on the first construction of each layer."""
        policy = LowPrecisionConfig(enabled=True, compressed_sparse_attention2=[
            {"match": "attention", "swa_kv": {"act_format": "fp8_e4m3", "scale_format": "e8m7"}},
            {"match": "reuse_attention", "swa_kv": {"act_format": "fp8_e4m3", "scale_format": "e8m0"}},
        ])
        context = build_module_context(low_precision_config=policy)
        model = _model(context=context)
        self.assertEqual(model.attention._swa_kv_qat_strategy.format_config.scale_format, "e8m7")
        self.assertEqual(model.reuse_attention._swa_kv_qat_strategy.format_config.scale_format, "e8m0")
        self.assertIsNone(model.attention._main_kv_qat_strategy)
        prepare_model_components(model, context)

    def test_unmatched_rules_and_alias_conflicts_fail_model_audit(self):
        """Preparation catches missing patterns and conflicting alias rules without reconfiguration."""
        for rules in (
            {"match": "typo"}, {"match": "attention"}, {"match": ["experts", "typo"]},
            [{"match": "experts"}, {"match": "experts_alias"}],
        ):
            policy = LowPrecisionConfig(enabled=True, grouped_experts=rules)
            context = build_module_context(low_precision_config=policy)
            model = _model(context=context)
            model.experts_alias = model.experts
            original = model.experts
            with self.subTest(rules=rules), self.assertRaisesRegex(ValueError, "matched no|Conflicting"):
                prepare_model_components(model, context)
            self.assertIs(model.experts, original)

    def test_duplicate_rules_fail_before_member_construction(self):
        """No default or quantized member is allocated when one declared FQN matches two rules."""
        policy = LowPrecisionConfig(enabled=True, grouped_experts=[
            {"match": "experts"}, {"match": "*experts"},
        ])
        context = build_module_context(low_precision_config=policy)
        with patch.object(registry, "_build_family_member", wraps=registry._build_family_member) as build:
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                _model(context=context)
            build.assert_not_called()

    def test_explicit_fqn_is_required_with_scoped_rules(self):
        """A family cannot guess its eventual path before registration on its parent."""
        policy = LowPrecisionConfig(enabled=True, grouped_experts={"match": "experts"})
        context = build_module_context(low_precision_config=policy)
        with self.assertRaisesRegex(ValueError, "explicit non-empty module_fqn"):
            _model(context=context, experts_fqn="")
        model = _model(context=context, experts_fqn="wrong_path")
        with self.assertRaisesRegex(ValueError, "differs from registered paths"):
            prepare_model_components(model, context)

    def test_policy_cannot_be_applied_after_construction(self):
        """Adding context only at preparation fails instead of replacing an existing direct member."""
        model = _model()
        original = model.experts
        with self.assertRaisesRegex(ValueError, "at construction"):
            _prepare(model, LowPrecisionConfig(enabled=True, grouped_experts={"match": "experts"}))
        self.assertIs(model.experts, original)

    def test_disabled_policy_does_not_select_low_precision(self):
        """Disabled policies do not run matching even when their patterns are unmatched."""
        policy = LowPrecisionConfig(grouped_experts={"match": "typo", "fused": True})
        context = build_module_context(low_precision_config=policy)
        model = _model(context=context)
        original = model.experts
        prepare_model_components(model, context)
        self.assertIs(model.experts, original)
        self.assertEqual(get_family_build_info(model.experts).resolved.variant, "local")

    def test_fused_activation_constraints_are_preserved(self):
        """Invalid FP32/custom activations fail in the initial selected-member constructor."""
        policy = LowPrecisionConfig(enabled=True, grouped_experts={"match": "experts", "fused": True})
        context = build_module_context(low_precision_config=policy)
        for options in ({"activation_dtype": "float32"}, {"activation": torch.mul}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "activation_dtype|SwiGLU"):
                _model(context=context, **options)

    def test_source_adaptation_uses_policy_and_retains_parameters(self):
        """An existing source is adopted directly by the selected member using its actual path."""
        source = _model().attention
        parameter = source.q_a_proj.weight
        policy = LowPrecisionConfig(enabled=True, compressed_sparse_attention2={
            "match": "attention", "swa_kv": {"act_format": "fp8_e4m3"},
            "linear_format": "mxfp8", "quantized_linears": ["q_a_proj"],
        })
        context = build_module_context(low_precision_config=policy)
        model = nn.Module()
        model.attention = CompressedSparseAttention2(module=source, module_fqn="attention", context=context)
        self.assertIs(model.attention.q_a_proj.weight, parameter)
        self.assertIsNotNone(model.attention._swa_kv_qat_strategy)
        self.assertIsNone(source._swa_kv_qat_strategy)
        original = model.attention
        prepare_model_components(model, context)
        self.assertIs(model.attention, original)

    def test_failed_source_policy_does_not_mutate_adopted_children(self):
        """Failed source adaptation does not publish a partially bound indexer policy."""
        source = _model().attention
        policy = LowPrecisionConfig(enabled=True, compressed_sparse_attention2={
            "match": "attention", "indexer_qk": {"act_format": "mxfp4"},
            "linear_format": "mxfp8", "quantized_linears": ["typo"],
        })
        with self.assertRaisesRegex(ValueError, "does not exist"):
            CompressedSparseAttention2(module=source, module_fqn="attention",
                                       context=build_module_context(low_precision_config=policy))
        self.assertIsNone(source.indexer._qk_policy)

    def test_auto_model_materializes_initially_selected_members(self):
        """The public AutoModel facade selects precision during meta construction and retains it."""
        policy = LowPrecisionConfig(enabled=True, grouped_experts={"match": "experts"},
                                    compressed_sparse_attention2={
                                        "match": "attention", "swa_kv": {"act_format": "fp8_e4m3"},
                                    })
        seen = []

        def factory(config, *, context):
            """Observe precision before the model enters the preparation pipeline."""
            del config
            model = _model(context=context)
            self.assertEqual(get_family_build_info(model.experts).resolved.variant, "local_w8a8")
            self.assertIsNotNone(model.attention._swa_kv_qat_strategy)
            seen.append((model.experts, model.attention))
            return model

        with patch("hyper_parallel.models._transformers.auto_model._current_device", return_value=torch.device("cpu")):
            model = HyperAutoModelForCausalLM.from_config(
                PretrainedConfig(), model_factory=factory, torch_dtype=torch.float32,
                distributed_setup=DistributedSetup(low_precision_config=policy),
            )
        self.assertIs(model.experts, seen[0][0])
        self.assertIs(model.attention, seen[0][1])
        self.assertTrue(all(not value.is_meta for value in model.parameters()))

    def test_expert_precision_variants(self):
        """Every existing expert format can be selected by its first Family call."""
        for weight, act, fake, variant, strategy in (
            ("mxfp8", "mxfp8", False, "local_w8a8", "MXFP8GroupedLinear"),
            ("hif8", "hif8", False, "local_hif8", "HiFloat8GroupedLinear"),
            ("mxfp4", "mxfp8", False, "local_w4a8", "W4A8GroupedLinear"),
            ("mxfp4", "mxfp8", True, "local_fake_w4a8", "FakeW4A8GroupedLinear"),
        ):
            with self.subTest(weight=weight, act=act, fake=fake):
                policy = LowPrecisionConfig(enabled=True, grouped_experts={
                    "match": "experts", "weight_format": weight, "act_format": act, "is_fake_quantize": fake,
                })
                model = _model(context=build_module_context(low_precision_config=policy))
                self.assertEqual(get_family_build_info(model.experts).resolved.variant, variant)
                self.assertEqual(type(model.experts.grouped_linear).__name__, strategy)
                _prepare(model, policy)

    def test_mega_and_duplicate_precision_are_rejected_at_construction(self):
        """Transport and explicit precision conflicts are caught before allocating the target member."""
        policy = LowPrecisionConfig(enabled=True, grouped_experts={"match": "experts"})
        context = build_module_context(low_precision_config=policy)
        with self.assertRaisesRegex(ValueError, "megakernel=False"):
            _model(context=context, megakernel=True)
        config = get_family_build_info(_model().experts).config_snapshot
        with self.assertRaisesRegex(ValueError, "configured in both"):
            GroupedExperts(config=config, use_mxfp8=True, module_fqn="experts", context=context)

    def test_cache_only_policy_selects_cp_member(self):
        """The constructor selects CP and binds its cache policy once from the same context."""
        policy = LowPrecisionConfig(enabled=True, compressed_sparse_attention2={
            "match": "attention", "swa_kv": {"act_format": "fp8_e4m3"},
        })
        setup = SimpleNamespace(mesh_context=SimpleNamespace(cp_size=2))
        context = build_module_context(setup, low_precision_config=policy)
        model = _model(context=context)
        original = model.attention
        self.assertEqual(get_family_build_info(original).resolved.variant, "cp")
        self.assertIsNotNone(original._swa_kv_qat_strategy)
        self.assertIsNone(model.reuse_attention._swa_kv_qat_strategy)
        prepare_model_components(model, context)
        self.assertIs(model.attention, original)


    def test_v41_decoder_passes_registered_fqns_to_families(self):
        """A real V4.1 decoder constructs low-precision attention and experts at their final paths."""
        policy = LowPrecisionConfig(enabled=True,
            linear=[{"match": "model.layers.*.self_attn.q_a_proj", "enable_2d_quantization": True},
                    {"match": "model.layers.*.self_attn.o_a_proj"},
                    {"match": "model.layers.*.mlp.shared_experts.gate_proj"}],
            grouped_experts={"match": "model.layers.*.mlp.experts"},
            compressed_sparse_attention2={
                "match": "model.layers.*.self_attn", "swa_kv": {"act_format": "fp8_e4m3"},
            })
        context = build_module_context(low_precision_config=policy)
        model = nn.Module()
        model.model = nn.Module()
        decoder = DeepseekV41DecoderLayer(
            _attention_config(), 0, context=context, options=DeepseekV41BuildOptions(),
            module_fqn="model.layers.0",
        )
        model.model.layers = nn.ModuleList([decoder])
        self.assertEqual(get_family_build_info(decoder.mlp.experts).resolved.variant, "local_w8a8")
        self.assertIsNotNone(decoder.self_attn._swa_kv_qat_strategy)
        for child in ("self_attn", "mlp.gate", "mlp.experts", "mlp.shared_experts",
                      "input_layernorm", "post_attention_layernorm", "attn_hc", "ffn_hc"):
            self.assertEqual(get_family_build_info(decoder.get_submodule(child)).module_fqn, f"model.layers.0.{child}")
        for boundary in collect_family_modules(model):
            self.assertIn(boundary.info.module_fqn, boundary.fqns)
        original = decoder.mlp.experts
        prepare_model_components(model, context)
        self.assertIs(decoder.mlp.experts, original)
        self.assertIsInstance(decoder.self_attn.q_a_proj, LowPrecisionLinear)
        self.assertTrue(decoder.self_attn.q_a_proj.strategy.quantizer.enable_2d_quantization)
        self.assertIsInstance(decoder.self_attn.o_a_proj, LowPrecisionLinear)
        self.assertIsInstance(decoder.mlp.shared_experts.gate_proj, LowPrecisionLinear)
        self.assertNotIsInstance(decoder.self_attn.kv_proj, LowPrecisionLinear)

    def test_dspark_stage_fqns_select_only_the_requested_experts(self):
        """Stage-specific paths reach the nested draft MoE during its first construction."""
        config = _attention_config()
        config.v41_dspark_noise_token_id = 63
        config.v41_dspark_window = 4
        config.v41_dspark_depth = 2
        config.v41_dspark_block_size = 2
        config.v41_dspark_target_layer_ids = [0, 1]
        config.v41_dspark_confidence_coeff = 0.1
        config.v41_dspark_markov_rank = 8
        policy = LowPrecisionConfig(enabled=True, grouped_experts={"match": "dspark.stages.1.mlp.experts"})
        context = build_module_context(low_precision_config=policy)

        def rotary_factory(*, config, context, module_fqn):
            """Provide a stateless rotary fixture without external assets."""
            del config, context
            self.assertEqual(module_fqn, "dspark.rotary_emb")
            return nn.Identity()

        model = nn.Module()
        model.dspark = deepseek_v41_dspark(
            config=config, moe=DSparkMoE, rotary_factory=rotary_factory, module_fqn="dspark", context=context,
        )
        first, second = (stage.mlp.experts for stage in model.dspark.stages)
        self.assertEqual(get_family_build_info(first).resolved.variant, "local")
        self.assertEqual(get_family_build_info(second).resolved.variant, "local_w8a8")
        for boundary in collect_family_modules(model):
            self.assertIn(boundary.info.module_fqn, boundary.fqns)
        prepare_model_components(model, context)
        self.assertIs(model.dspark.stages[1].mlp.experts, second)


class TestFamilyPrecisionExtension(unittest.TestCase):
    """Different selector vocabularies are handled by Family callbacks during construction."""

    def setUp(self):
        """Restore the full registry and random state after each extension test."""
        handle = patch.dict(registry._FAMILIES)
        handle.start()
        self.addCleanup(handle.stop)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        register_linear_family()

    def test_family_callback_owns_selector_mapping_and_preserves_math(self):
        """The callback runs exactly once before the first member is created."""
        observed = []

        def configure(*, request, rule, module_fqn):
            """Translate the fixture's choice into its own selector vocabulary."""
            observed.append((request, rule, module_fqn))
            return FamilyRequest(request.target, {**request.kwargs, "kernel": "megakernel"}), rule.dtype_scheme()

        family = replace(registry.get_module_family(LinearFamily),
                         precision_config="grouped_experts", configure_precision=configure)
        registry._FAMILIES[id(LinearFamily)] = family
        policy = LowPrecisionConfig(enabled=True, grouped_experts={"match": "projection"})
        context = build_module_context(low_precision_config=policy)
        reference = LinearFamily(config=LinearConfig())
        model = nn.Module()
        model.projection = LinearFamily(config=LinearConfig(), module_fqn="projection", context=context)
        self.assertIsInstance(model.projection, MegaLinear)
        parameter = model.projection.weight
        inputs = torch.randn(2, 4, requires_grad=True)
        expected = reference(inputs)
        expected_grad = torch.autograd.grad(expected.sum(), inputs)[0]
        prepare_model_components(model, context)
        self.assertIs(model.projection.weight, parameter)
        actual = model.projection(inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs)[0], expected_grad, rtol=0, atol=0)
        self.assertEqual(len(observed), 1)
        self.assertIs(observed[0][0].target, LinearFamily)
        self.assertIs(observed[0][1], policy.grouped_experts[0])
        self.assertEqual(observed[0][2], "projection")

    def test_precision_extension_registration_contract(self):
        """The policy key and callback must be declared together with valid types."""
        original = registry._FAMILIES.pop(id(LinearFamily))
        for fields, error, message in (
            ({"precision_config": "grouped_experts"}, TypeError, "requires callable"),
            ({"configure_precision": lambda **kwargs: None}, ValueError, "requires precision_config"),
            ({"precision_config": "not valid", "configure_precision": lambda **kwargs: None},
             ValueError, "configuration field name"),
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(error, message):
                registry.register_module_family(replace(original, **fields))

    def test_callback_cannot_change_the_family_identity(self):
        """A callback cannot redirect the initial construction to a different family."""
        def configure(*, request, rule, module_fqn):
            """Return a deliberately invalid target to exercise the generic guard."""
            del request, rule, module_fqn
            return FamilyRequest(CompressedSparseAttention2, {}), None

        family = replace(registry.get_module_family(LinearFamily),
                         precision_config="grouped_experts", configure_precision=configure)
        registry._FAMILIES[id(LinearFamily)] = family
        policy = LowPrecisionConfig(enabled=True, grouped_experts={"match": "projection"})
        with self.assertRaisesRegex(TypeError, "retain the requested family target"):
            LinearFamily(config=LinearConfig(), module_fqn="projection",
                         context=build_module_context(low_precision_config=policy))
