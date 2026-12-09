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
"""Qwen3 native and optimized construction and checkpoint tests."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM as HfQwen3ForCausalLM

from hyper_parallel.codegen.inline import component_source
from hyper_parallel.components.modules.attention.grouped_query_attention.cp_grouped_query_attention import (
    CPGroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    GroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.common.rms_norm import RMSNormModule
from hyper_parallel.components.modules.common.rotary_embedding import RotaryEmbeddingModule
from hyper_parallel.components.modules.mlp.swiglu_mlp import SwiGLUMLPModule
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models.qwen3.qwen3_modeling import Qwen3ForCausalLM
from hyper_parallel.models.qwen3.qwen3_spec import MODEL_SPEC
from hyper_parallel.trainer.config.parser import parse_training_args


RECIPE = Path(__file__).resolve().parents[4] / "hyper_parallel/models/qwen3/recipe/qwen3_single.yaml"


def _tiny_config(**kwargs) -> Qwen3Config:
    """Build a single-layer Qwen3 for the local CPU checks."""
    return Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, use_cache=False, **kwargs,
    )


class TestQwen3ModelingSurface(unittest.TestCase):
    """Both training paths load the released Qwen3 weight layout."""

    def test_from_config_routes_hf_and_custom_builds(self) -> None:
        """Force-HF bypasses the custom class and custom attention overrides use a copy."""
        config = _tiny_config(architectures=["Qwen3ForCausalLM"], attn_implementation="sdpa")
        with patch(
            "hyper_parallel.models._transformers.config_resolver._resolve_custom_model_cls",
            return_value=Qwen3ForCausalLM,
        ), patch.object(HyperAutoModelForCausalLM, "_build_model") as build:
            HyperAutoModelForCausalLM.from_config(config, attn_implementation="eager")
            custom_options = build.call_args.kwargs
            HyperAutoModelForCausalLM.from_config(config, attn_implementation="eager", force_hf=True)
            hf_options = build.call_args.kwargs

        self.assertFalse(custom_options["is_hf_model"])
        self.assertTrue(hf_options["is_hf_model"])
        self.assertIsNot(custom_options["hf_config"], config)
        self.assertEqual(custom_options["hf_config"]._attn_implementation, "eager")  # pylint: disable=protected-access
        self.assertEqual(config._attn_implementation, "sdpa")  # pylint: disable=protected-access

    def test_recipe_loads_the_same_checkpoint_for_native_and_optimized_models(self) -> None:
        """The recipe preserves weight names, values, and sharing in both modes."""
        config = _tiny_config(tie_word_embeddings=True, rms_norm_eps=2e-6)
        with torch.random.fork_rng(devices=[]), TemporaryDirectory() as checkpoint:
            reference = HfQwen3ForCausalLM(config).to(torch.bfloat16)
            reference.save_pretrained(checkpoint)
            recipe = parse_training_args([str(RECIPE)])
            options = dict(pretrained_model_name_or_path=checkpoint, local_files_only=True,
                           model_init_dtype=recipe.model_init_dtype)
            with patch(
                "hyper_parallel.models._transformers.auto_model._current_device",
                return_value=torch.device("cpu"),
            ):
                native = recipe.model.build(force_hf=True, **options)
                model = recipe.model.build(**options)

        self.assertIs(type(native), HfQwen3ForCausalLM)
        self.assertIs(type(model), Qwen3ForCausalLM)
        self.assertEqual(model.config.ulysses_cp_size, 1)
        self.assertIs(native.lm_head.weight, native.model.embed_tokens.weight)
        torch.testing.assert_close(model.state_dict(), native.state_dict(), rtol=0, atol=0)
        layer = model.model.layers[0]
        self.assertIsInstance(model.model.rotary_emb, RotaryEmbeddingModule)
        self.assertIsInstance(layer.self_attn, GroupedQueryAttentionModule)
        self.assertFalse(layer.self_attn.fuse_qkv, "Qwen3 recipe must preserve the separate Q, K and V projections")
        self.assertIsInstance(layer.mlp, SwiGLUMLPModule)
        self.assertIsInstance(layer.input_layernorm, RMSNormModule)
        self.assertIsInstance(layer.post_attention_layernorm, RMSNormModule)
        self.assertIsInstance(model.model.norm, RMSNormModule)
        self.assertEqual(model.model.norm.eps, config.rms_norm_eps)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        torch.testing.assert_close(model.lm_head.weight, reference.lm_head.weight.float(), rtol=0, atol=0)

    def test_same_constructor_selects_context_parallel_attention(self) -> None:
        """The topology selects CP GQA and the recipe sets its Ulysses degree."""
        config = _tiny_config(attn_implementation="eager")
        recipe = parse_training_args([
            str(RECIPE), "--accelerator.cp_size=2", "--model.config_overrides.ulysses_cp_size=2",
        ])
        context = {"tp_size": 2, "cp_size": recipe.accelerator.cp_size}
        with torch.device("meta"):
            with self.assertRaisesRegex(ValueError, "CP factors must multiply"):
                Qwen3ForCausalLM(config, context=context)
            config.ulysses_cp_size = recipe.model.config_overrides["ulysses_cp_size"]
            model = Qwen3ForCausalLM(config, context=context)
        attention = model.model.layers[0].self_attn
        self.assertIsInstance(attention, CPGroupedQueryAttentionModule)
        self.assertEqual(attention.ulysses_cp_size, 2)


class TestQwen3ModelFamilySpecification(unittest.TestCase):
    """The model spec registers Qwen3; the recipe selects replacements."""

    def test_codegen_uses_generic_component_source_renderer(self) -> None:
        """Resolve the shared renderer outside the model package."""
        self.assertIs(MODEL_SPEC.codegen(), component_source)


if __name__ == "__main__":
    unittest.main()
