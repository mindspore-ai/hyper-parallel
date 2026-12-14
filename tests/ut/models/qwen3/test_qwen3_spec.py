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
from importlib.resources import files
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3ForCausalLM as HfQwen3ForCausalLM,
    Qwen3RotaryEmbedding as HfQwen3RotaryEmbedding,
)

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
from hyper_parallel.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM, Qwen3Model
from hyper_parallel.models.qwen3.qwen3_spec import MODEL_SPEC
from hyper_parallel.models.registry import get_model_adapter
from hyper_parallel.trainer.config.parser import parse_training_args


RECIPE = str(files("hyper_parallel.models.qwen3") / "recipe" / "qwen3.yaml")


def _tiny_config(*, num_hidden_layers=1, **kwargs) -> Qwen3Config:
    """Keep the model small enough for CPU tests."""
    return Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=num_hidden_layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, use_cache=False, **kwargs,
    )


class TestQwen3ModelingSurface(unittest.TestCase):
    """Check Qwen3 checkpoint loading, attention selection and positional embeddings."""

    def test_recipe_loads_native_and_optimized_models(self) -> None:
        """Both implementations load the same tied weights and preserve layer options."""
        config = _tiny_config(
            tie_word_embeddings=True, rms_norm_eps=2e-6, num_hidden_layers=2,
            layer_types=["full_attention", "sliding_attention"], use_sliding_window=True, sliding_window=16,
        )
        self.assertIs(get_model_adapter(config.model_type), MODEL_SPEC)
        recipe = parse_training_args([RECIPE])
        with (
            torch.random.fork_rng(devices=[]),
            TemporaryDirectory() as checkpoint,
            patch("hyper_parallel.models._transformers.auto_model._current_device", return_value=torch.device("cpu")),
        ):
            reference = HfQwen3ForCausalLM(config).to(torch.bfloat16)
            reference.save_pretrained(checkpoint)
            options = {
                "pretrained_model_name_or_path": checkpoint,
                "local_files_only": True,
                "model_init_dtype": recipe.model_init_dtype,
            }
            native = recipe.model.build(force_hf=True, **options)
            model = recipe.model.build(**options)

        self.assertIs(type(native), HfQwen3ForCausalLM)
        self.assertIs(type(model), Qwen3ForCausalLM)
        for loaded in (native, model):
            self.assertIs(loaded.lm_head.weight, loaded.model.embed_tokens.weight)
        torch.testing.assert_close(model.state_dict(), native.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(model.lm_head.weight, reference.lm_head.weight.float(), rtol=0, atol=0)

        layer, sliding = model.model.layers
        attention = layer.self_attn
        self.assertFalse(hasattr(model.config, "ulysses_cp_size"))
        self.assertIsInstance(attention, GroupedQueryAttentionModule)
        self.assertFalse(attention.fuse_qkv)
        self.assertIsNotNone(attention.q_norm)
        self.assertIsNotNone(attention.k_norm)
        self.assertEqual((attention.layer_idx, sliding.self_attn.layer_idx), (0, 1))
        self.assertIsNone(attention.sliding_window)
        self.assertEqual(sliding.self_attn.sliding_window, config.sliding_window)
        self.assertIsInstance(layer.mlp, SwiGLUMLPModule)
        for norm in (layer.input_layernorm, layer.post_attention_layernorm, model.model.norm):
            self.assertIsInstance(norm, RMSNormModule)
            self.assertEqual(norm.eps, config.rms_norm_eps)

    def test_context_parallel_attention(self) -> None:
        """The topology selects CP GQA and the recipe sets its Ulysses degree."""
        recipe = parse_training_args([
            RECIPE, "--accelerator.cp_size=2", "--model.config_overrides={ulysses_cp_size: 2}",
        ])
        config = _tiny_config(attn_implementation="eager")
        context = {"tp_size": 2, "cp_size": recipe.accelerator.cp_size}
        with torch.device("meta"):
            with self.assertRaisesRegex(ValueError, "CP factors must multiply"):
                Qwen3ForCausalLM(config, context=context)
            config.ulysses_cp_size = recipe.model.config_overrides["ulysses_cp_size"]
            model = Qwen3ForCausalLM(config, context=context)
        attention = model.model.layers[0].self_attn
        self.assertIsInstance(attention, CPGroupedQueryAttentionModule)
        self.assertEqual(attention.ulysses_cp_size, 2)

    def test_materialized_rope_matches_transformers(self) -> None:
        """Rebuilt frequencies and position tables match Transformers for each supported RoPE variant."""
        cases = (
            {"rope_type": "default"},
            {"rope_type": "linear", "factor": 2.0},
            {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 128},
        )
        hidden_states = torch.empty(1, 4, 32)
        positions = torch.tensor([[0, 3, 127, 128]])
        context = MaterializationContext(reason="random_init", device=torch.device("cpu"))
        for parameters in cases:
            with self.subTest(rope_type=parameters["rope_type"]):
                config = _tiny_config(rope_parameters=parameters)
                with init_empty_weights(include_buffers=True):
                    rotary = Qwen3Model(config).rotary_emb
                self.assertIsInstance(rotary, RotaryEmbeddingModule)
                self.assertTrue(rotary.inv_freq.is_meta)
                rotary.to_empty(device="cpu")
                rebuild_materialized_state(rotary, context)
                reference = HfQwen3RotaryEmbedding(config)
                torch.testing.assert_close(rotary.inv_freq, reference.inv_freq, rtol=1e-6, atol=0)
                torch.testing.assert_close(rotary(hidden_states, positions), reference(hidden_states, positions))


if __name__ == "__main__":
    unittest.main()
