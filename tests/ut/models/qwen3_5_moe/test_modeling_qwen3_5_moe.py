# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Qwen3.5-MoE HP-native text decoder: identity, layout and routing contracts."""

import glob
import os
import re
import unittest
from importlib.resources import files
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForCausalLM as HfQwen3_5MoeForCausalLM,
    load_balancing_loss_func,
)

from hyper_parallel.components.checkpoint.load_groups import sorted_checkpoint_keys
from hyper_parallel.components.modules.attention.gated_delta_net.gated_delta_net import (
    GatedDeltaNetModule,
)
from hyper_parallel.components.modules.attention.gated_grouped_query_attention.gated_grouped_query_attention import (
    GatedGroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.common.rms_norm import OffsetRMSNormModule
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import (
    GroupedExpertsModule,
)
from hyper_parallel.components.modules.moe.router import GateModule
from hyper_parallel.models.module_build import model_weight_mapping
from hyper_parallel.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForCausalLM,
    _full_attention_config,
    _rows_are_independent,
    _gdn_ulysses_degree,
    _rotary_config,
)


RECIPE = files("hyper_parallel.models.qwen3_5_moe") / "recipe" / "qwen3_5_moe.yaml"


def _pattern_matches(pattern: str, key: str) -> bool:
    """Return whether a checkpoint key matches one (possibly wildcard) pattern."""
    if "*" not in pattern:
        return pattern == key
    expression = re.compile("^" + re.escape(pattern).replace(r"\*", "[^.]+") + "$")
    return expression.match(key) is not None


def _tiny_config(**kwargs) -> Qwen3_5MoeTextConfig:
    """Build a compact mixed GDN/full-attention MoE configuration for CPU checks."""
    return Qwen3_5MoeTextConfig(  # pylint: disable=unexpected-keyword-arg
        vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
        shared_expert_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, linear_num_value_heads=4, linear_num_key_heads=2,
        linear_key_head_dim=32, linear_value_head_dim=32, linear_conv_kernel_dim=4,
        num_experts=4, num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
        use_cache=False, **kwargs,
    )


class TestQwen35MoeNativeConstruction(unittest.TestCase):
    """The HP decoder assembles the family modules with source parameter names."""

    def test_direct_construction_selects_families_and_keeps_source_names(self) -> None:
        """Each layer's token mixer and MoE block use the HP module families."""
        config = _tiny_config()
        model = Qwen3_5MoeForCausalLM(config)
        names = {name for name, _ in model.named_parameters()}

        gdn_layer, attention_layer = model.model.layers
        self.assertIsInstance(gdn_layer.linear_attn, GatedDeltaNetModule)
        self.assertIsInstance(attention_layer.self_attn, GatedGroupedQueryAttentionModule)
        self.assertIsInstance(gdn_layer.mlp.experts, GroupedExpertsModule)
        self.assertIsInstance(gdn_layer.mlp.gate, GateModule)
        for module in (gdn_layer.input_layernorm, attention_layer.post_attention_layernorm):
            self.assertIsInstance(module, OffsetRMSNormModule)
        # One-centered Q/K norms preserve the checkpoint's offset semantics.
        self.assertIsInstance(attention_layer.self_attn.q_norm, OffsetRMSNormModule)
        self.assertIsInstance(attention_layer.self_attn.k_norm, OffsetRMSNormModule)

        expected = {
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.layers.0.linear_attn.conv1d.weight",
            "model.layers.0.linear_attn.A_log",
            "model.layers.1.self_attn.linear_qkv.weight",
            "model.layers.1.mlp.experts.gate_up_proj",
            "model.layers.1.mlp.experts.down_proj",
            "model.layers.1.mlp.gate.weight",
            "model.layers.1.mlp.shared_expert.gate_proj.weight",
            "model.layers.1.mlp.shared_expert_gate.weight",
        }
        self.assertTrue(expected.issubset(names), f"missing={expected - names}")

    def test_rotary_config_applies_partial_factor_in_default_mode(self) -> None:
        """Qwen3.5 rotates only the partial head prefix, including default rope."""
        config = _tiny_config()
        rotary = _rotary_config(config)
        expected_dim = int(config.head_dim * config.rope_parameters["partial_rotary_factor"])
        self.assertEqual(rotary.dim, expected_dim)
        config._experts_implementation = "eager"  # pylint: disable=protected-access
        reference = HfQwen3_5MoeForCausalLM(config).model.rotary_emb
        hp = Qwen3_5MoeForCausalLM(config).model.rotary_emb
        torch.testing.assert_close(hp.inv_freq, reference.inv_freq, rtol=1e-6, atol=0)


class TestQwen35MoeCheckpointConversions(unittest.TestCase):
    """The declared transitions restore the released checkpoint layout."""

    @staticmethod
    def _checkpoint_state(config: Qwen3_5MoeTextConfig, directory: str) -> dict:
        """Save the HF reference and read the released per-expert checkpoint keys."""
        reference = HfQwen3_5MoeForCausalLM(config).eval()
        reference.save_pretrained(directory)
        shard = glob.glob(os.path.join(directory, "*.safetensors"))[0]
        return load_file(shard)

    def _converted_state(
        self, config: Qwen3_5MoeTextConfig,
    ) -> tuple[dict, Qwen3_5MoeForCausalLM, HfQwen3_5MoeForCausalLM]:
        """Build the HP model and HF reference sharing the checkpoint weights."""
        torch.manual_seed(42)
        config._experts_implementation = "eager"  # pylint: disable=protected-access
        reference = HfQwen3_5MoeForCausalLM(config).eval()
        model = Qwen3_5MoeForCausalLM(config).eval()
        with TemporaryDirectory() as directory:
            reference.save_pretrained(directory)
            shard = glob.glob(os.path.join(directory, "*.safetensors"))[0]
            source = load_file(shard)
        targets = {}
        for transform in model._weight_conversions:
            matched = [
                (key, pattern) for key in sorted_checkpoint_keys(source)
                for pattern in transform.source_patterns
                if _pattern_matches(pattern, key)
            ]
            for key, pattern in matched:
                transform.add_tensor(key, key, pattern, source[key])
            result = transform.convert(
                matched[0][0] if matched else transform.source_patterns[0])
            targets.update(result)
        hp_params = dict(model.named_parameters())
        with torch.no_grad():
            for name, parameter in hp_params.items():
                if name in targets:
                    parameter.copy_(targets[name])
                elif name in source:
                    parameter.copy_(source[name])
            # Both branches read the same checkpoint values for shared-layout weights.
            for name, parameter in reference.named_parameters():
                if name in source:
                    parameter.copy_(source[name])
        return source, model, reference

    def test_conversions_cover_every_fused_parameter(self) -> None:
        """Every checkpoint key either converts or copies into the HP model."""
        config = _tiny_config()
        source, model, _ = self._converted_state(config)
        hp_params = dict(model.named_parameters())
        converted_sources = {
            key for transform in model._weight_conversions
            for key in source
            if any(_pattern_matches(pattern, key) for pattern in transform.source_patterns)
        }
        copied = {name for name in source if name in hp_params}
        self.assertEqual(
            converted_sources | copied, set(source),
            f"unclaimed sources={sorted(set(source) - converted_sources - copied)}",
        )

    def test_converted_gdn_rows_reproduce_the_source_projection(self) -> None:
        """Interleaved Q/K/V groups carry the source rows per key head."""
        config = _tiny_config()
        source, model, _ = self._converted_state(config)
        gdn = model.model.layers[0].linear_attn
        key_dim = config.linear_num_key_heads * config.linear_key_head_dim
        value_dim = config.linear_num_value_heads * config.linear_value_head_dim
        groups = config.linear_num_value_heads // config.linear_num_key_heads
        # The fused output interleaves [q, k, v] per key head while the source
        # lays out [all q, all k, all v]; compare the convolution input rows.
        weight = source["model.layers.0.linear_attn.in_proj_qkv.weight"]
        hp_weight = gdn.in_proj_qkv.weight
        source_q, source_k, source_v = torch.split(weight, [key_dim, key_dim, value_dim], dim=0)
        grouped = hp_weight.view(
            config.linear_num_key_heads, 2 * config.linear_key_head_dim + groups * config.linear_value_head_dim, -1)
        hp_q = grouped[:, :config.linear_key_head_dim].reshape(-1, config.hidden_size)
        hp_k = grouped[:, config.linear_key_head_dim:2 * config.linear_key_head_dim].reshape(-1, config.hidden_size)
        hp_v = grouped[:, 2 * config.linear_key_head_dim:].reshape(-1, config.hidden_size)
        torch.testing.assert_close(hp_q, source_q, rtol=0, atol=0)
        torch.testing.assert_close(hp_k, source_k, rtol=0, atol=0)
        torch.testing.assert_close(hp_v, source_v, rtol=0, atol=0)

    def test_converted_gated_attention_rows_reproduce_the_sources(self) -> None:
        """The fused linear_qkv combines Q/gate, K and V with matching outputs."""
        config = _tiny_config()
        _, model, reference = self._converted_state(config)
        torch.manual_seed(7)
        hidden = torch.randn(3, 5, config.hidden_size)
        reference = reference.model.layers[1].self_attn
        hp = model.model.layers[1].self_attn

        query, key, value, gate = hp.split_projection(hidden)

        # HF stores Q and gate interleaved per head inside q_proj.
        source = reference.q_proj(hidden).view(3, 5, -1, 2 * config.head_dim)
        source_query, source_gate = source.chunk(2, dim=-1)
        torch.testing.assert_close(query, source_query, rtol=0, atol=0)
        torch.testing.assert_close(gate, source_gate.reshape(3, 5, -1), rtol=0, atol=0)
        torch.testing.assert_close(
            key.reshape(3, 5, -1), reference.k_proj(hidden), rtol=0, atol=0)
        torch.testing.assert_close(
            value.reshape(3, 5, -1), reference.v_proj(hidden), rtol=0, atol=0)

    def test_attention_bias_conversion_covers_qkv_biases(self) -> None:
        """attention_bias=True must convert the fused bias alongside the weights."""
        config = _tiny_config()
        config.attention_bias = True
        _, model, reference = self._converted_state(config)
        hidden = torch.randn(2, 3, config.hidden_size)
        reference = reference.model.layers[1].self_attn
        hp = model.model.layers[1].self_attn

        self.assertIsNotNone(hp.linear_qkv.bias)
        source = reference.q_proj.bias.view(-1, 2 * config.head_dim)
        source_query, source_gate = source.chunk(2, dim=-1)
        query, key, value, gate = hp.split_projection(torch.zeros_like(hidden))
        del query, key, value, gate  # bias check only needs the fused parameter
        fused = hp.linear_qkv.bias.view(config.num_key_value_heads, -1)
        width = config.head_dim
        query_width = (config.num_attention_heads // config.num_key_value_heads) * width
        torch.testing.assert_close(
            fused[:, :query_width].reshape(-1), source_query.reshape(-1), rtol=0, atol=0)
        torch.testing.assert_close(
            fused[:, -query_width:].reshape(-1), source_gate.reshape(-1), rtol=0, atol=0)

    def test_expert_packing_matches_the_hf_packed_layout(self) -> None:
        """Per-expert checkpoint rows pack into the [E, 2I, H] family layout."""
        config = _tiny_config()
        source, model, _ = self._converted_state(config)
        layer = 0
        gate_rows = torch.stack([
            source[f"model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight"]
            for expert in range(config.num_experts)
        ])
        up_rows = torch.stack([
            source[f"model.layers.{layer}.mlp.experts.{expert}.up_proj.weight"]
            for expert in range(config.num_experts)
        ])
        expected = torch.stack(
            [torch.cat([gate_rows[e], up_rows[e]], dim=0) for e in range(config.num_experts)], dim=0)
        hp_gate_up = model.model.layers[layer].mlp.experts.gate_up_proj
        torch.testing.assert_close(hp_gate_up, expected, rtol=0, atol=0)



class TestQwen35MoeSpecification(unittest.TestCase):
    """Registered identities and the custom-class routing."""

    def test_registry_resolves_text_vlm_and_custom_class(self) -> None:
        """The spec file registers both identities and the text model class."""
        # pylint: disable=import-outside-toplevel,unused-import
        import hyper_parallel.models.qwen3_5_moe.qwen3_5_moe_spec  # noqa: F401  # ensure registration
        from hyper_parallel.models.registry import (
            _resolve_custom_model_cls,
            get_model_adapter,
        )

        # Other suites may shrink the process registries; the spec file is the
        # authoritative registration entry, so re-run it for these assertions.
        _resolve_custom_model_cls.cache_clear()
        text = get_model_adapter("qwen3_5_moe_text")
        vlm = get_model_adapter("qwen3_5_moe")
        self.assertEqual(text.model_type, "qwen3_5_moe_text")
        self.assertEqual(vlm.model_type, "qwen3_5_moe")
        self.assertIsNotNone(text.sharding_rules)
        self.assertIsNotNone(text.loss)
        self.assertEqual(vlm.architecture, "Qwen3_5MoeForConditionalGeneration")
        self.assertIsNotNone(vlm.validation)
        self.assertIs(_resolve_custom_model_cls("Qwen3_5MoeForCausalLM"), Qwen3_5MoeForCausalLM)

    def test_force_hf_selects_the_transformers_implementation(self) -> None:
        """force_hf bypasses the registered HP class for the native model."""
        # pylint: disable=import-outside-toplevel,unused-import
        import hyper_parallel.models.qwen3_5_moe.qwen3_5_moe_spec  # noqa: F401  # ensure registration
        from hyper_parallel.models._transformers.config_resolver import get_is_hf_model

        config = _tiny_config(architectures=["Qwen3_5MoeForCausalLM"])
        self.assertFalse(get_is_hf_model(config))
        self.assertTrue(get_is_hf_model(config, True))

    def test_recipe_targets_the_hp_loader(self) -> None:
        """The published recipe builds through the model-owned entry point."""
        import yaml  # pylint: disable=import-outside-toplevel

        with open(RECIPE, encoding="utf-8") as recipe:
            model_target = yaml.safe_load(recipe)["model"]["_target_"]
        self.assertEqual(
            model_target, "hyper_parallel.models.qwen3_5_moe.modeling_qwen3_5_moe.load_model")



class TestPackedDocumentBoundaries(unittest.TestCase):
    """A document-isolating mask must not silently reach the GDN layers."""

    @staticmethod
    def _model():
        """Build a model with one linear-attention and one full-attention layer."""
        config = Qwen3_5MoeTextConfig(  # pylint: disable=unexpected-keyword-arg
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            num_experts=4,
            num_experts_per_tok=2,
            layer_types=["linear_attention", "full_attention"],
            use_cache=False,
        )
        # Eager attention consumes the explicit document mask directly.
        config._attn_implementation = "eager"
        return Qwen3_5MoeForCausalLM(config).cpu()

    def test_four_dimensional_mask_without_boundaries_is_rejected(self) -> None:
        model = self._model()
        input_ids = torch.randint(0, 64, (1, 8), device="cpu")
        mask = torch.zeros(1, 1, 8, 8, device="cpu")

        with self.assertRaisesRegex(ValueError, "packed document boundaries"):
            model.model(input_ids=input_ids, attention_mask=mask)

    def test_packed_boundaries_unlock_the_same_mask(self) -> None:
        model = self._model()
        input_ids = torch.randint(0, 64, (1, 8), device="cpu")
        mask = torch.zeros(1, 1, 8, 8, device="cpu")
        boundaries = torch.tensor([0, 8], device="cpu")

        output = model.model(input_ids=input_ids, attention_mask=mask, cu_seq_lens=boundaries)

        self.assertEqual(tuple(output.last_hidden_state.shape), (1, 8, 32))


class TestPackedDocumentIsolation(unittest.TestCase):
    """A document must not see the tokens packed before it."""

    @staticmethod
    def _model():
        """Build a linear-attention-only model for document-reset isolation checks."""
        # Linear-attention only, so the check isolates GDN document resets.
        config = Qwen3_5MoeTextConfig(  # pylint: disable=unexpected-keyword-arg
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            num_experts=4,
            num_experts_per_tok=2,
            layer_types=["linear_attention", "linear_attention"],
            use_cache=False,
        )
        return Qwen3_5MoeForCausalLM(config).cpu()

    def _run(self, model, prefix: list[int], suffix: list[int]):
        ids = torch.tensor([prefix + suffix], device="cpu")
        embeds = model.model.embed_tokens(ids).detach().requires_grad_(True)
        output = model.model(
            inputs_embeds=embeds,
            cu_seq_lens=torch.tensor([0, 4, 8], device="cpu"),
        )
        output.last_hidden_state[:, 4:].sum().backward()
        return output.last_hidden_state[:, 4:].detach(), embeds.grad[:, 4:].detach()

    def test_document_output_and_gradients_ignore_its_prefix(self) -> None:
        torch.manual_seed(0)
        model = self._model()
        suffix = [10, 11, 12, 13]

        first_hidden, first_grad = self._run(model, [1, 2, 3, 4], suffix)
        second_hidden, second_grad = self._run(model, [20, 21, 22, 23], suffix)

        torch.testing.assert_close(first_hidden, second_hidden, rtol=0, atol=0)
        torch.testing.assert_close(first_grad, second_grad, rtol=0, atol=0)


class TestMultimodalConfigRejection(unittest.TestCase):
    """The text factory must reject the multimodal wrapper with a clear error."""

    def test_outer_multimodal_config_is_rejected(self) -> None:
        text_config = _tiny_config()
        wrapper = SimpleNamespace(text_config=text_config, model_type="qwen3_5_moe")

        with self.assertRaisesRegex(ValueError, "needs a text checkpoint"):
            Qwen3_5MoeForCausalLM(wrapper)


class TestWeightMappingPriority(unittest.TestCase):
    """Qwen3.5-MoE selects model-owned conversions instead of HF defaults."""

    def test_declared_conversions_take_priority_without_config_class(self) -> None:
        declared = [object()]
        model = SimpleNamespace(_weight_conversions=declared, config_class=None)

        self.assertEqual(model_weight_mapping(model), declared)

    def test_native_model_disables_config_class_mapping(self) -> None:
        model = Qwen3_5MoeForCausalLM(_tiny_config())

        self.assertIsNone(model.config_class)
        self.assertEqual(model_weight_mapping(model), model._weight_conversions)

    def test_plain_module_without_conversions_maps_to_nothing(self) -> None:
        self.assertEqual(model_weight_mapping(SimpleNamespace()), [])


class TestPackedBoundaryRouting(unittest.TestCase):
    """Document boundaries belong to the GDN layers only."""

    @staticmethod
    def _model():
        config = _tiny_config()
        return Qwen3_5MoeForCausalLM(config).cpu()

    def test_full_attention_never_receives_boundaries(self) -> None:
        """Full-attention layers must not receive packed boundary kwargs."""
        model = self._model()
        seen = {}

        layer = model.model.layers[1]
        original = layer.self_attn.forward

        def record(*args, **kwargs):
            seen.update(kwargs)
            return original(*args, **kwargs)

        layer.self_attn.forward = record
        input_ids = torch.randint(0, 64, (1, 8), device="cpu")
        model.model(
            input_ids=input_ids,
            attention_mask={"full_attention": None, "linear_attention": None},
            cu_seq_lens=torch.tensor([0, 8], device="cpu"),
        )

        for field in ("cu_seq_lens", "cu_seqlens", "cu_seq_lens_q", "cu_seq_lens_k",
                      "packed_sequence_info"):
            self.assertNotIn(field, seen)

    def test_rows_are_independent_with_at_most_one_interior_offset(self) -> None:
        self.assertTrue(_rows_are_independent(torch.tensor([0, 4, 8]), 2))
        self.assertTrue(_rows_are_independent(torch.tensor([0, 3, 8]), 2))
        self.assertTrue(_rows_are_independent(torch.tensor([0, 1920, 2048, 3968, 4096]), 2))
        self.assertFalse(_rows_are_independent(torch.tensor([0, 1, 3, 8]), 2))
        self.assertFalse(_rows_are_independent(torch.tensor([0, 4, 7]), 2))

    def test_two_whole_document_rows_match_separate_rows(self) -> None:
        """Two independent document rows must match running each row separately."""
        model = self._model()
        input_ids = torch.randint(0, 64, (2, 8), device="cpu")
        causal = torch.tril(torch.ones(8, 8, dtype=torch.bool, device="cpu"))
        mask = causal[None, None].expand(2, 1, 8, 8)

        batched = model.model(
            input_ids=input_ids, attention_mask=mask, cu_seq_lens=torch.tensor([0, 8, 16], device="cpu"))
        separate = [
            model.model(input_ids=input_ids[index:index + 1], attention_mask=mask[index:index + 1],
                        cu_seq_lens=torch.tensor([0, 8], device="cpu")).last_hidden_state
            for index in range(2)
        ]

        # Batched and single-row kernels differ only at float rounding level.
        torch.testing.assert_close(batched.last_hidden_state, torch.cat(separate), rtol=1e-3, atol=1e-4)

    def test_two_documents_packed_in_one_row_are_rejected(self) -> None:
        model = self._model()
        input_ids = torch.randint(0, 64, (2, 8), device="cpu")

        with self.assertRaisesRegex(ValueError, "batch dimension one"):
            model.model(input_ids=input_ids, cu_seq_lens=torch.tensor([0, 2, 4, 16], device="cpu"))

    def test_router_aux_requires_validity_for_packed_batches(self) -> None:
        model = self._model()
        input_ids = torch.randint(0, 64, (1, 8), device="cpu")
        labels = input_ids.clone()

        with self.assertRaisesRegex(ValueError, "token_valid_mask"):
            model(
                input_ids=input_ids,
                labels=labels,
                attention_mask=torch.zeros(1, 1, 8, 8, device="cpu"),
                cu_seq_lens=torch.tensor([0, 8], device="cpu"),
                output_router_logits=True,
            )

    def test_router_aux_excludes_padding_with_validity_mask(self) -> None:
        """Router auxiliary loss must exclude tokens marked invalid by the validity mask."""
        torch.manual_seed(0)
        model = self._model()
        input_ids = torch.randint(0, 64, (1, 8), device="cpu")
        labels = input_ids.clone()
        document_mask = torch.zeros(1, 1, 8, 8, device="cpu")
        valid = torch.tensor([[True] * 6 + [False, False]], device="cpu")

        output = model(
            input_ids=input_ids,
            labels=labels,
            attention_mask=document_mask,
            token_valid_mask=valid,
            cu_seq_lens=torch.tensor([0, 8], device="cpu"),
            output_router_logits=True,
        )

        expected = load_balancing_loss_func(
            output.router_logits, model.num_experts, model.num_experts_per_tok, valid.float())
        torch.testing.assert_close(output.aux_loss, expected, rtol=0, atol=1e-5)


class TestMixedDocumentIsolation(unittest.TestCase):
    """GDN and full attention must both isolate packed documents."""

    @staticmethod
    def _model():
        config = _tiny_config()
        return Qwen3_5MoeForCausalLM(config).cpu()

    @staticmethod
    def _document_mask():
        mask = torch.full((1, 1, 8, 8), float("-inf"), device="cpu")
        for start in (0, 4):
            for row in range(start, start + 4):
                mask[0, 0, row, start:row + 1] = 0.0
        return mask

    def test_missing_document_mask_is_rejected(self) -> None:
        model = self._model()
        input_ids = torch.randint(0, 64, (1, 8), device="cpu")

        with self.assertRaisesRegex(ValueError, "document-isolating mask"):
            model.model(
                input_ids=input_ids,
                cu_seq_lens=torch.tensor([0, 4, 8], device="cpu"),
            )

    def test_documents_are_isolated_with_mask_and_boundaries(self) -> None:
        """A packed document must neither attend to nor receive gradients from earlier documents."""
        torch.manual_seed(0)
        model = self._model()
        suffix = [10, 11, 12, 13]
        mask = {"full_attention": self._document_mask(), "linear_attention": None}
        boundaries = torch.tensor([0, 4, 8], device="cpu")

        def run(prefix):
            ids = torch.tensor([prefix + suffix], device="cpu")
            embeds = model.model.embed_tokens(ids).detach().requires_grad_(True)
            output = model.model(
                inputs_embeds=embeds, attention_mask=mask, cu_seq_lens=boundaries)
            output.last_hidden_state[:, 4:].sum().backward()
            return output.last_hidden_state[:, 4:].detach(), embeds.grad[:, 4:].detach()

        first_hidden, first_grad = run([1, 2, 3, 4])
        second_hidden, second_grad = run([20, 21, 22, 23])

        # Independent CPU reductions can differ at float-rounding precision.
        torch.testing.assert_close(first_hidden, second_hidden, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(first_grad, second_grad, rtol=1e-5, atol=1e-5)



class TestQwen35MoeContextParallelDefaults(unittest.TestCase):
    """Context-parallel factors default inside the decoder, not in the trainer recipe."""

    def test_full_attention_defaults_to_pure_ulysses_under_cp(self) -> None:
        """An unset config builds GQA as pure Ulysses without touching the source config."""
        config = _tiny_config()
        attention = _full_attention_config(config, 1, {"cp_size": 4})
        self.assertEqual(attention.ulysses_cp_size, 4)
        self.assertFalse(hasattr(config, "ulysses_cp_size"))

    def test_full_attention_keeps_explicit_cp_factors(self) -> None:
        """Factors supplied through config_overrides are left for the GQA family to validate."""
        config = _tiny_config(ulysses_cp_size=2, kv_cp_size=2)
        attention = _full_attention_config(config, 1, {"cp_size": 4})
        self.assertEqual((attention.ulysses_cp_size, attention.kv_cp_size), (2, 2))
        self.assertIsNone(getattr(attention, "ring_cp_size", None))

    def test_full_attention_without_cp_leaves_factors_unset(self) -> None:
        """CP=1 and context-free builds do not gain a CP factor."""
        for context in (None, {"cp_size": 1}):
            attention = _full_attention_config(_tiny_config(), 1, context)
            self.assertIsNone(getattr(attention, "ulysses_cp_size", None))

    def test_gdn_ulysses_degree_defaults_to_state_cp(self) -> None:
        """An unset config keeps degree 1; an explicit null selects pure Ulysses."""
        self.assertEqual(_gdn_ulysses_degree(_tiny_config()), 1)
        self.assertIsNone(_gdn_ulysses_degree(_tiny_config(gdn_ulysses_degree=None)))


if __name__ == "__main__":
    unittest.main()
