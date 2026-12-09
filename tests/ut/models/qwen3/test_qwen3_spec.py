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

from hyper_parallel import init_empty_weights
from hyper_parallel.components.modules.attention.grouped_query_attention.cp_grouped_query_attention import (
    CPGroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    GroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.common.rms_norm import RMSNormModule
from hyper_parallel.components.modules.common.rotary_embedding import RotaryEmbeddingModule
from hyper_parallel.components.modules.mlp.swiglu_mlp import SwiGLUMLPModule
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from hyper_parallel.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
from hyper_parallel.models.qwen3.qwen3_spec import MODEL_SPEC
from hyper_parallel.models.registry import get_model_adapter
from hyper_parallel.trainer.config.parser import parse_training_args


RECIPE = Path(__file__).resolve().parents[4] / "hyper_parallel/models/qwen3/recipe/qwen3.yaml"


def _tiny_config(**kwargs) -> Qwen3Config:
    """Build a single-layer Qwen3 for the local CPU checks."""
    return Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, use_cache=False, **kwargs,
    )


class TestQwen3ModelingSurface(unittest.TestCase):
    """Both training paths load the released Qwen3 weight layout."""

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
        self.assertFalse(hasattr(model.config, "ulysses_cp_size"))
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
            str(RECIPE), "--accelerator.cp_size=2", "--model.config_overrides={ulysses_cp_size: 2}",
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

    def test_meta_construction_preserves_layer_options_and_rebuilds_rope(self) -> None:
        """Offline construction keeps per-layer cache indices and materializes RoPE."""
        config = Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            layer_types=["full_attention", "sliding_attention"],
            use_sliding_window=True, sliding_window=16,
        )
        with init_empty_weights(include_buffers=True):
            model = Qwen3ForCausalLM(config)
        full, sliding = (layer.self_attn for layer in model.model.layers)
        self.assertEqual((full.layer_idx, sliding.layer_idx), (0, 1))
        self.assertIsNone(full.sliding_window)
        self.assertEqual(sliding.sliding_window, config.sliding_window)
        self.assertIsNotNone(full.q_norm)
        self.assertIsNotNone(full.k_norm)

        rotary = model.model.rotary_emb
        self.assertTrue(rotary.inv_freq.is_meta)
        rotary.to_empty(device="cpu")
        rebuild_materialized_state(rotary, MaterializationContext(reason="random_init", device=torch.device("cpu")))
        reference = HfQwen3ForCausalLM(config).model.rotary_emb
        torch.testing.assert_close(rotary.inv_freq, reference.inv_freq, rtol=1e-6, atol=0)

    def test_scaled_rotary_matches_transformers(self) -> None:
        """Direct construction retains the linear and YaRN position tables."""
        cases = (
            {"rope_type": "linear", "factor": 2.0},
            {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 128},
        )
        hidden_states = torch.empty(1, 4, 32)
        positions = torch.tensor([[0, 3, 127, 128]])
        for parameters in cases:
            with self.subTest(rope_type=parameters["rope_type"]):
                config = _tiny_config(rope_parameters=parameters)
                rotary = Qwen3ForCausalLM(config).model.rotary_emb
                reference = HfQwen3ForCausalLM(config).model.rotary_emb
                torch.testing.assert_close(rotary.inv_freq, reference.inv_freq, rtol=1e-6, atol=0)
                torch.testing.assert_close(rotary(hidden_states, positions), reference(hidden_states, positions))


class TestQwen3ModelFamilySpecification(unittest.TestCase):
    """Verify the registered Qwen3 Dense model identity."""

    def test_resolves_dense_model_spec(self) -> None:
        """Resolve the model spec by the checkpoint's model type."""
        self.assertIs(get_model_adapter("qwen3"), MODEL_SPEC)


if __name__ == "__main__":
    unittest.main()
