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
from hyper_parallel.components.losses import ChunkedCausalLMLoss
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

    def test_chunked_head_matches_masked_logits(self) -> None:
        """Feature: Qwen3 chunked LM head.
        Description: Compare both tied and untied model gradients with regular masked cross-entropy.
        Expectation: The objective and every trainable gradient agree with the reference.
        """
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            for tied in (False, True):
                with self.subTest(tied=tied):
                    model = Qwen3ForCausalLM(_tiny_config(tie_word_embeddings=tied)).eval()
                    loss = ChunkedCausalLMLoss(chunk_size=3)
                    loss.bind_model(model)
                    tokens = torch.randint(0, 64, (2, 8))
                    inputs, targets = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
                    mask = torch.zeros_like(targets, dtype=torch.bool)
                    mask[0, 2:5] = True
                    mask[1, -2:] = True
                    logits = model(input_ids=inputs).logits
                    ref = torch.nn.functional.cross_entropy(logits[mask], targets[mask], reduction="sum")
                    params = tuple(model.parameters())
                    expected = torch.autograd.grad(ref, params)
                    fields = loss.prepare_model_inputs(
                        {"input_ids": inputs}, {"shift_labels": targets, "loss_mask": mask}
                    )
                    result = model(**fields)
                    self.assertIsNone(result.logits)
                    self.assertEqual(result.valid_token_count.item(), 5)
                    torch.testing.assert_close(result.loss_sum, ref)
                    actual = torch.autograd.grad(result.loss_sum, params)
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
                    torch.testing.assert_close(model(input_ids=inputs, logits_to_keep=1).logits, logits[:, -1:])

    def test_chunked_head_preserves_hidden_states_in_tuple(self) -> None:
        """Feature: Qwen3 chunked LM head.
        Description: Request optional hidden states with dictionary and tuple outputs.
        Expectation: The loss path preserves the requested hidden states.
        """
        model = Qwen3ForCausalLM(_tiny_config()).eval()
        inputs = torch.tensor([[1, 2, 3, 4]])
        fields = {"input_ids": inputs, "chunk_loss_targets": inputs + 1, "output_hidden_states": True}
        result = model(**fields)
        self.assertIs(result["hidden_states"], result.hidden_states)
        self.assertEqual(len(result.hidden_states), 2)
        self.assertNotIn("logits", result)
        expected = (result.loss_sum, result.valid_token_count, result.hidden_states)
        torch.testing.assert_close(model(**fields, return_dict=False), expected)

    def test_chunked_head_rejects_conflicting_options(self) -> None:
        """Feature: Qwen3 chunked LM head.
        Description: Combine pre-shifted targets with conflicting model arguments.
        Expectation: The model rejects incompatible label, cache and logits options.
        """
        model = Qwen3ForCausalLM(_tiny_config())
        tokens = torch.ones(1, 3, dtype=torch.long)
        for name, value in (("labels", tokens), ("shift_labels", tokens), ("use_cache", True),
                            ("logits_to_keep", 1), ("logits_to_keep", tokens[0])):
            with self.subTest(option=name), self.assertRaisesRegex(ValueError, "Chunk Loss"):
                model(input_ids=tokens, chunk_loss_targets=tokens, **{name: value})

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
