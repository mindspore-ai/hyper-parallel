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
"""Native Qwen4-MoE text and vision-language integration."""

import unittest
from importlib.util import find_spec
from tempfile import TemporaryDirectory

import torch
import transformers
from safetensors.torch import save_file

from hyper_parallel.models._transformers import HyperAutoModelForCausalLM, HyperAutoModelForImageTextToText
from hyper_parallel.models.registry import get_model_adapter

if find_spec("transformers.models.qwen4_moe"):
    from hyper_parallel.models.qwen4_moe_exp.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer, build_model
else:
    Qwen4MoeTextDecoderLayer = build_model = None


def _text_config():
    return transformers.AutoConfig.for_model(
        "qwen4_moe_text",
        vocab_size=128, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=24, layer_types=["linear_attention", "indexed_attention"],
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
        hc_count=2, hc_lowrank=8, ple_layer_ids=[1], ple_embed_dim=16, heads_per_ngram=2,
        ngram_vocab_size_base=31, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=4,
        indexer_n_heads=2, indexer_head_dim=8, indexer_budget=4, indexer_compress_ratio=2,
        moe_intermediate_size=16, shared_expert_intermediate_size=16, num_experts=4, num_experts_per_tok=2,
        rope_parameters={"rope_type": "default", "partial_rotary_factor": 0.25, "mrope_section": [1, 1, 1]},
        eos_token_id=127, use_cache=False, architectures=["Qwen4MoeForCausalLM"],
    )


class TestRegistration(unittest.TestCase):
    """Test discovery without loading optional Qwen model classes."""

    def test_model_types(self):
        """
        Feature: Qwen4-MoE integration.
        Description: The text and multimodal configs have distinct model builders.
        Expectation: Each task resolves to its own architecture.
        """
        self.assertEqual(get_model_adapter("Qwen4MoeForCausalLM").model_type, "qwen4_moe_text")
        self.assertEqual(get_model_adapter("Qwen4MoeForConditionalGeneration").model_type, "qwen4_moe")
        self.assertEqual(get_model_adapter("qwen4_moe_text").architecture, "Qwen4MoeForCausalLM")
        self.assertEqual(get_model_adapter("qwen4_moe").architecture, "Qwen4MoeForConditionalGeneration")


@unittest.skipUnless(find_spec("transformers.models.qwen4_moe"), "requires Transformers with Qwen4-MoE")
class TestQwen4Moe(unittest.TestCase):
    """Exercise the real AutoModel entry points with small native weights."""

    def test_causal_lm(self):
        """
        Feature: Qwen4-MoE integration.
        Description: Compare logits, objective and gradients with an identically weighted HF model.
        Expectation: Logits, router outputs, hidden states and gradients match HF.
        """
        config = _text_config()
        config.linear_num_value_heads = 4
        config.output_gate_type = "sigmoid"
        reference = transformers.Qwen4MoeForCausalLM(config).eval()
        reference.set_attn_implementation("eager")
        model = HyperAutoModelForCausalLM.from_config(
            config, attn_implementation="eager", model_factory=build_model,
        )
        self.assertIsInstance(model.model.layers[0], Qwen4MoeTextDecoderLayer)
        model.eval()
        model.load_state_dict(reference.state_dict(), strict=True)
        for module in model.modules():
            self.assertFalse(type(module).__module__.startswith("transformers.models."), type(module))
        # Force equal index scores across complete pools and a masked tail.
        with torch.no_grad():
            for decoder in (reference.model, model.model):
                decoder.layers[1].self_attn.indexer.index_qk_proj.weight.zero_()
        ids = torch.arange(26).reshape(2, 13)
        ids[:, 6] = 127
        options = {"input_ids": ids, "labels": ids, "output_router_logits": True, "output_hidden_states": True}
        expected = reference(**options)
        actual = model(**options)
        self.assertEqual(len(actual.router_logits), 2)
        torch.testing.assert_close(actual.router_logits, expected.router_logits, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual.aux_loss, expected.aux_loss, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual.hidden_states, expected.hidden_states, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual.loss, expected.loss, rtol=1e-5, atol=1e-6)
        expected.loss.backward()
        actual.loss.backward()
        for name, param in model.named_parameters():
            torch.testing.assert_close(param.grad, reference.get_parameter(name).grad, msg=name, rtol=1e-5, atol=1e-6)

    def test_checkpoint(self):
        """
        Feature: Qwen4-MoE integration.
        Description: Load a locally saved text model through the deferred weight loader.
        Expectation: All parameters and buffers match the saved model.
        """
        reference = transformers.Qwen4MoeForCausalLM(_text_config()).eval()
        reference.set_attn_implementation("eager")
        with TemporaryDirectory() as path:
            reference.save_pretrained(path)
            model = HyperAutoModelForCausalLM.from_pretrained(
                path, attn_implementation="eager", model_factory=build_model,
            )
        torch.testing.assert_close(model.state_dict(), reference.state_dict())
        torch.testing.assert_close(model.model.rotary_emb.inv_freq, reference.model.rotary_emb.inv_freq)
        for layer in model.model.layers:
            self.assertEqual(layer.mlp.gate.tokens_per_expert.count_nonzero(), 0)

    def test_vision(self):
        """
        Feature: Qwen4-MoE integration.
        Description: Check that image features influence the language objective.
        Expectation: Image gradients are nonzero and PLE shards reload exactly.
        """
        config = transformers.AutoConfig.for_model(
            "qwen4_moe",
            text_config=_text_config().to_dict(),
            vision_config={
                "depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4,
                "out_hidden_size": 32, "patch_size": 4, "spatial_merge_size": 1,
                "temporal_patch_size": 2, "num_position_embeddings": 16,
            },
            image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123,
            architectures=["Qwen4MoeForConditionalGeneration"],
        )
        model = HyperAutoModelForImageTextToText.from_config(
            config, attn_implementation="eager", model_factory=build_model,
        )
        self.assertIsInstance(model.model.language_model.layers[0], Qwen4MoeTextDecoderLayer)
        ids = torch.tensor([[1, 122, 120, 120, 120, 120, 123, 2]])
        reference = transformers.Qwen4MoeForConditionalGeneration(config)
        reference.set_attn_implementation("eager")
        reference.load_state_dict(model.state_dict(), strict=True)
        inputs = {
            "input_ids": ids, "labels": ids, "pixel_values": torch.randn(4, 96),
            "image_grid_thw": torch.tensor([[1, 2, 2]]), "mm_token_type_ids": (ids == 120).long(),
        }
        output = model(**inputs)
        with torch.no_grad():
            expected = reference(**inputs)
        torch.testing.assert_close(output.logits, expected.logits, rtol=1e-5, atol=1e-6)
        output.loss.backward()
        grad = model.model.visual.patch_embed.proj.weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)

        # Published weights store each PLE table in numbered row shards.
        state = model.state_dict()
        key = next(name for name in state if name.endswith("ngram_embedding.weight"))
        table = state.pop(key)
        for index, shard in enumerate(table.chunk(config.text_config.split_ngram_parts)):
            state[key.replace(".weight", f".shard_{index}.weight")] = shard
        with TemporaryDirectory() as path:
            config.save_pretrained(path)
            save_file(state, f"{path}/model.safetensors")
            loaded = HyperAutoModelForImageTextToText.from_pretrained(
                path, attn_implementation="eager", model_factory=build_model,
            )
        torch.testing.assert_close(loaded.state_dict(), model.state_dict())
        torch.testing.assert_close(dict(loaded.named_buffers()), dict(model.named_buffers()))
