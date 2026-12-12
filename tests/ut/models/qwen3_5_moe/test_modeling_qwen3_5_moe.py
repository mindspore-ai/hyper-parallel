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
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForCausalLM as HfQwen3_5MoeForCausalLM,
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
from hyper_parallel.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForCausalLM,
    _family_weight_conversions,
    _rotary_config,
)

RECIPE = Path(__file__).resolve().parents[4] / "hyper_parallel/models/qwen3_5_moe/recipe/qwen3_5_moe.yaml"


def _pattern_matches(pattern: str, key: str) -> bool:
    """Return whether a checkpoint key matches one (possibly wildcard) pattern."""
    if "*" not in pattern:
        return pattern == key
    expression = re.compile("^" + re.escape(pattern).replace(r"\*", "[^.]+") + "$")
    return expression.match(key) is not None


def _tiny_config(**kwargs) -> Qwen3_5MoeTextConfig:
    """Build a compact mixed GDN/full-attention MoE configuration for CPU checks."""
    return Qwen3_5MoeTextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
        shared_expert_intermediate_size=16, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, linear_num_value_heads=4, linear_num_key_heads=2,
        linear_key_head_dim=32, linear_value_head_dim=32, linear_conv_kernel_dim=4,
        num_experts=4, num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
        use_cache=False, **kwargs,
    )


class TestQwen3_5MoeNativeConstruction(unittest.TestCase):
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


class TestQwen3_5MoeCheckpointConversions(unittest.TestCase):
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
        expected = torch.cat(
            [reference.q_proj(hidden), reference.k_proj(hidden), reference.v_proj(hidden)], dim=-1)
        hp = model.model.layers[1].self_attn
        fused = hp.linear_qkv(hidden)
        groups = config.num_key_value_heads
        width = config.head_dim
        per_group = fused.shape[-1] // groups
        query_width = (config.num_attention_heads // groups) * width
        fused = fused.view(3, 5, groups, per_group)
        key = fused[..., query_width:query_width + width].reshape(3, 5, -1)
        value = fused[..., query_width + width:query_width + 2 * width].reshape(3, 5, -1)
        torch.testing.assert_close(key, reference.k_proj(hidden), rtol=0, atol=0)
        torch.testing.assert_close(value, reference.v_proj(hidden), rtol=0, atol=0)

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



class TestQwen3_5MoeSpecification(unittest.TestCase):
    """Registered identities and the custom-class routing."""

    def test_registry_resolves_text_vlm_and_custom_class(self) -> None:
        """The spec file registers both identities and the text model class."""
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
        import hyper_parallel.models.qwen3_5_moe.qwen3_5_moe_spec  # noqa: F401  # ensure registration
        from hyper_parallel.models._transformers.config_resolver import get_is_hf_model

        config = _tiny_config(architectures=["Qwen3_5MoeForCausalLM"])
        self.assertFalse(get_is_hf_model(config))
        self.assertTrue(get_is_hf_model(config, True))

    def test_recipe_targets_the_hp_loader(self) -> None:
        """The published recipe builds through the model-owned entry point."""
        import yaml

        with open(RECIPE, encoding="utf-8") as recipe:
            model_target = yaml.safe_load(recipe)["model"]["_target_"]
        self.assertEqual(
            model_target, "hyper_parallel.models.qwen3_5_moe.modeling_qwen3_5_moe.load_model")


if __name__ == "__main__":
    unittest.main()
