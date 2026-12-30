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
"""CPU coverage for recipe-based model construction and checkpoint loading."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from hyper_parallel.components.checkpoint.quantized_hf_storage import build_quantized_hf_reader
from hyper_parallel.components.modules import Engram
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.components.quantization.functional import linear_strategy_factory, strategy_factory
from hyper_parallel.components.quantization.functional.hifloat8_linear_func import HiFloat8LinearStrategy
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.models._transformers import HyperAutoModelForCausalLM
from hyper_parallel.models.deepseek_v41.engram_assets import _released_engram_assets
from hyper_parallel.models.deepseek_v41.configuration_deepseek_v41 import build_config
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41DecoderLayer,
    _engram_config,
    DeepseekV41ForCausalLM,
    DeepseekV41MoE,
    load_model,
    model_factory,
)
from hyper_parallel.models.module_build import build_module_context, construct_family_model, prepare_model_components
from hyper_parallel.models.registry import get_model_adapter
from hyper_parallel.trainer.config.parallelism import normalize_distributed_setup_overrides
from hyper_parallel.trainer.config.parser import load_training_config


_MXFP8_RECIPE = (Path(__file__).resolve().parents[4] / "hyper_parallel/compile/examples/dsv41_graph"
                 / "train_deepseek_v41_graph_mxfp8.yaml")


def _write_engram_assets(
        directory: str,
        num_hidden_layers: int = 4,
        layer_ids: tuple[int, ...] = (1,),
        head_dim: int = 8,
) -> Path:
    """Write a minimal but internally consistent scaled Engram asset."""
    available_primes = (
        [[17, 19], [23, 29]],
        [[31, 37], [41, 43]],
    )
    if len(layer_ids) > len(available_primes):
        raise ValueError("the test asset helper supports at most two Engram layers")
    primes = list(available_primes[:len(layer_ids)])
    assets = {
        "source_model_type": "deepseek_v41",
        "num_hidden_layers": num_hidden_layers,
        "layer_ids": list(layer_ids),
        "bucket_base": 16,
        "max_ngram_size": 3,
        "num_heads": 2,
        "head_dim": head_dim,
        "primes": primes,
        "num_embeddings": [
            sum(value for row in layer_primes for value in row)
            for layer_primes in primes
        ],
        "multipliers": [[101, 103, 107] for _ in layer_ids],
        "token_map": list(range(64)),
        "pad_token_id": 0,
    }
    path = Path(directory) / "engram.json"
    path.write_text(json.dumps(assets), encoding="utf-8")
    return path


def _layout(**fields) -> dict:
    """Final four-layer dimensions. No source config is needed for from_config."""
    return {
        "vocab_size": 64, "hidden_size": 64, "moe_intermediate_size": 32,
        "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 1,
        "head_dim": 64, "partial_rotary_factor": 0.5, "q_lora_rank": 32, "o_lora_rank": 32,
        "o_groups": 8, "rms_norm_eps": 1.0e-6, "max_position_embeddings": 4096,
        "n_routed_experts": 16, "n_shared_experts": 1, "num_experts_per_tok": 6,
        "sliding_window": 128, "index_n_heads": 8, "index_head_dim": 64, "index_topk": 512,
        "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, "rope_parameters": None,
        "v41_compress_ratios": [0, 0, 2, 2], "v41_kv_source_layer_ids": [2],
        "v41_index_source_layer_ids": [2], "v41_candidate_source_layer_id": -1,
        "v41_candidate_topk_blocks": 0, "v41_candidate_block_size": 8,
        "v41_engram_layer_ids": [1], "v41_engram_head_dim": 8,
        **fields,
    }


def _checkpoint_layout() -> dict:
    """Matching dimensions for the local HF checkpoint fixture."""
    return _layout(hidden_size=256, moe_intermediate_size=128, num_attention_heads=32, q_lora_rank=128,
                   o_lora_rank=128, index_n_heads=32, n_routed_experts=384, num_hidden_layers=40,
                   v41_compress_ratios=[0, 0] + [2] * 18 + [1] * 20, v41_kv_source_layer_ids=[2, 8, 14, 20],
                   v41_index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
                   v41_engram_layer_ids=[1, 14], v41_engram_head_dim=32)


def _write_released_config(directory: str) -> Path:
    """Only the HF loader reads a source config."""
    path = Path(directory) / "config.json"
    text = dict(_checkpoint_layout(), engram_layer_ids=[1, 14], engram_head_dim=32)
    path.write_text(json.dumps({"model_type": "deepseek_v41", "text_config": text}), encoding="utf-8")
    return path


class TestDeepseekV41Configuration(unittest.TestCase):
    """Build declared model layouts with native and optimized decoder members."""

    def test_projection_override_retains_native_cp_options(self) -> None:
        """Conditional and unconditional projection rules preserve the model's CP communication and balancing."""
        options = {
            "main_kv_comm": "all_to_all_v", "index_k_comm": "all_to_all_v",
            "indexer_load_balance": "hybrid", "indexer_balance_block_size": 128,
            "indexer_zigzag_min_length": 512,
        }
        cfg = load_training_config(_MXFP8_RECIPE)
        attention = next(entry for entry in cfg.plan_overrides if entry.match.endswith(".self_attn"))
        policy = cfg.training.low_precision
        policy.dtype_schemes = {"swa_kv": policy.swa_kv}
        with tempfile.TemporaryDirectory() as directory, patch.object(linear_strategy_factory, "validate_npu_runtime"):
            config = build_config(_layout(v41_engram_layer_ids=[]), str(_write_engram_assets(directory)))
            for when in (None, "low_precision"):
                with self.subTest(when=when), torch.device("meta"):
                    setup = SimpleNamespace(low_precision_config=policy, mesh_context=SimpleNamespace(cp_size=2))
                    cfg.plan_overrides = [replace(attention, when=when)]
                    normalize_distributed_setup_overrides(setup, cfg)
                    context = build_module_context(setup, config=config)
                    model = construct_family_model(model_factory(options), config, context=context)
                    prepare_model_components(model, context)
                    for index, layer in enumerate(model.model.layers):
                        attn = layer.self_attn
                        self.assertIsInstance(attn.q_b_proj.strategy, MXFP8LinearStrategy)
                        self.assertEqual(attn.layer_idx, index)
                        for name, value in options.items():
                            self.assertEqual(getattr(attn, name), value)

    def test_projection_formats_without_cache_schemes(self) -> None:
        """Native CSA2 projections select their own format even with a named expert scheme and no caches."""
        with tempfile.TemporaryDirectory() as directory, patch.object(strategy_factory, "validate_npu_gmm_runtime"), \
                patch.object(linear_strategy_factory, "validate_npu_runtime"), \
                patch.object(linear_strategy_factory, "validate_hifloat8_runtime"):
            config = build_config(_layout(v41_engram_layer_ids=[]), str(_write_engram_assets(directory)))
            for fmt, strategy, experts in (("mxfp8", MXFP8LinearStrategy, False),
                                          ("mxfp8", MXFP8LinearStrategy, True),
                                          ("hif8", HiFloat8LinearStrategy, True)):
                cfg = load_training_config(_MXFP8_RECIPE)
                policy = cfg.training.low_precision
                for name in policy.active_direct_formats():
                    del policy.dtype_schemes[name]
                attention = next(entry for entry in cfg.plan_overrides if entry.match.endswith(".self_attn"))
                target = attention.replace.implementation.replace(linear_format=fmt)
                attention.replace = replace(attention.replace, implementation=target)
                if not experts:
                    cfg.plan_overrides = [attention]
                setup = SimpleNamespace(low_precision_config=policy)
                normalize_distributed_setup_overrides(setup, cfg)
                for graph in (False, True):
                    with self.subTest(fmt=fmt, experts=experts, graph=graph), torch.device("meta"):
                        context = build_module_context(setup, config=config, graph_compiler=graph)
                        model = DeepseekV41ForCausalLM(config, context=context)
                        original = dict(model.named_parameters())
                        prepare_model_components(model, context)
                        for layer in model.model.layers:
                            self.assertIsInstance(layer.self_attn.q_b_proj.strategy, strategy)
                            self.assertIsNone(layer.self_attn._main_kv_qat_strategy)
                            self.assertIsNone(layer.self_attn._swa_kv_qat_strategy)
                            self.assertEqual(hasattr(layer.mlp.experts, "quantized_parameter_specs"), experts)
                        for name, parameter in original.items():
                            self.assertIs(model.get_parameter(name), parameter)

    def test_recipe_constructs_csa2_once_with_the_requested_topology(self) -> None:
        """Feature: Direct CSA2 construction.
        Description: Build the recipe model on meta for CP1 and CP2.
        Expectation: Every layer keeps the original parameter shapes and selects the requested CP degree.
        """
        with tempfile.TemporaryDirectory() as directory:
            assets = _write_engram_assets(directory)
            options = {
                "main_kv_comm": "all_to_all_v", "index_k_comm": "all_to_all_v",
                "indexer_load_balance": "hybrid", "indexer_balance_block_size": 128,
                "indexer_zigzag_min_length": 512,
            }
            with patch.object(HyperAutoModelForCausalLM, "from_config") as build:
                load_model(_layout(), str(assets), build_options=options)
            config = build.call_args.args[0]
            factory = build.call_args.kwargs["model_factory"]
            config.v41_engram_layer_ids = []
            spec = get_model_adapter("deepseek_v41")
            with torch.device("meta"):
                reference = DeepseekV41ForCausalLM(config)
                shapes = {name: param.shape for name, param in reference.named_parameters()}
                for degree in (1, 2):
                    with self.subTest(cp_size=degree):
                        context = dict(build_module_context(None, model_spec=spec, config=config))
                        context.update(cp_size=degree, cp=degree > 1)
                        model = construct_family_model(factory, config, context=context)
                        model, _ = prepare_model_components(model, context)
                        self.assertEqual({name: param.shape for name, param in model.named_parameters()}, shapes)
                        for index, layer in enumerate(model.model.layers):
                            attention = layer.self_attn
                            info = get_family_build_info(attention)
                            self.assertEqual(info.origin, "direct")
                            self.assertEqual(info.resolved.axis_sizes["cp"], degree)
                            self.assertEqual(attention.layer_idx, index)
                            if degree > 1:
                                for name, value in options.items():
                                    self.assertEqual(getattr(attention, name), value)

    @patch("hyper_parallel.models._transformers.auto_model._current_device", new=lambda: torch.device("cpu"))
    def test_default_decoder_uses_families(self) -> None:
        """Omitting build_options must still construct family members without replacements."""
        with tempfile.TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
            assets = _write_engram_assets(directory)
            direct = load_model(_layout(), str(assets), torch_dtype="float32")
            for layer in direct.model.layers:
                self.assertIsInstance(layer, DeepseekV41DecoderLayer)
                self.assertIsInstance(layer.mlp, DeepseekV41MoE)
                for member in (layer.self_attn, layer.input_layernorm, layer.post_attention_layernorm,
                               layer.mlp.gate, layer.mlp.shared_experts, layer.mlp.experts,
                               layer.attn_hc, layer.ffn_hc, direct.model.norm):
                    self.assertEqual(get_family_build_info(member).origin, "direct")
            self.assertEqual(get_family_build_info(direct.model.layers[1].engram).origin, "direct")

    def test_pretrained_builder_preserves_config_and_decodes_native_weights(self):
        """Feature: Layer-cropped checkpoint loading.
        Description: Load a small FP8 checkpoint with explicit scales.
        Expectation: The selected weights are decoded and training options are preserved.
        """
        with tempfile.TemporaryDirectory() as directory:
            config_path = _write_released_config(directory)
            assets_path = _write_engram_assets(directory, 40, (1, 14), 32)
            assets = json.loads(assets_path.read_text(encoding="utf-8"))
            source = json.loads(config_path.read_text(encoding="utf-8"))
            source["text_config"].update(engram_num_embeddings=assets["num_embeddings"], engram_vocab_size=16)
            source["quantization_config"] = {"quant_method": "fp8", "weight_block_size": [2, 2]}
            config_path.write_text(json.dumps(source), encoding="utf-8")
            weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float8_e4m3fn)
            tensors = {
                "layers.0.attn.wq_a.weight": weight,
                "layers.0.attn.wq_a.weight_scale_inv": torch.tensor([[2.0]]),
                "hc_head_fn": torch.ones(4),
                "layers.0.ffn.gate.bias_vl": torch.zeros(384),
                "vision.blocks.0.attn.weight": torch.ones(2, 2),
            }
            root = Path(directory)
            save_file(tensors, root / "weights.safetensors")
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": dict.fromkeys(tensors, "weights.safetensors")}), encoding="utf-8")
            setup = SimpleNamespace(mesh_context=SimpleNamespace(ep_size=128))

            def load(view: str, **kwargs: object) -> str:
                """Inspect the finalized config and decode the selected source region."""
                translated = json.loads((Path(view) / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(translated["hidden_size"], 256)
                self.assertEqual(translated["num_hidden_layers"], 40)
                self.assertEqual(translated["v41_candidate_source_layer_id"], -1)
                self.assertEqual(translated["v41_candidate_topk_blocks"], 0)
                self.assertEqual(translated["engram_storage_backend"], "host")
                self.assertEqual(translated["v41_engram_table_pad_multiple"], 16)
                self.assertEqual(translated["v41_engram_num_embeddings"], assets["num_embeddings"])
                self.assertIs(kwargs["distributed_setup"], setup)
                self.assertEqual(kwargs["model_init_dtype"], "bfloat16")
                self.assertEqual(kwargs["activation_checkpoint"], "full")
                self.assertNotIn("local_files_only", kwargs)
                self.assertEqual(kwargs["verify_hf_weights"], str(root / "report"))
                reader = build_quantized_hf_reader(view)
                keys = reader.load_metadata().state_dict_metadata
                self.assertIn("hc_head_fn", keys)
                self.assertNotIn("layers.0.ffn.gate.bias_vl", keys)
                self.assertNotIn("vision.blocks.0.attn.weight", keys)
                self.assertNotIn("layers.0.attn.wq_a.weight_scale_inv", keys)
                decoded = reader.read_region("layers.0.attn.wq_a.weight", (0, 0), (2, 2))
                torch.testing.assert_close(decoded, (weight.float() * 2).bfloat16(), rtol=0, atol=0)
                return "loaded"

            with patch.object(HyperAutoModelForCausalLM, "from_pretrained", side_effect=load):
                result = load_model(
                    {**_checkpoint_layout(), "engram_storage_backend": "host"}, str(assets_path),
                    config_path=directory, load_base_model=True, distributed_setup=setup, model_init_dtype="bfloat16",
                    activation_checkpoint="full",
                    verify_hf_weights=str(root / "report"),
                )
            self.assertEqual(result, "loaded")

    def test_host_table_padding_preserves_released_hash_space(self):
        """Honor explicit table sizes before the configured padding multiple.

        Feature: User-defined Engram padding.
        Description: Use asset sizes not divisible by the padding multiple on both backends.
        Expectation: Explicit sizes take precedence; missing sizes use the configured multiple.
        """
        with tempfile.TemporaryDirectory() as directory:
            config_path = _write_released_config(directory)
            assets_path = _write_engram_assets(directory, 40, (1, 14), 32)
            assets = json.loads(assets_path.read_text(encoding="utf-8"))
            assets["padded_num_embeddings"] = [101, 173]
            assets_path.write_text(json.dumps(assets), encoding="utf-8")
            source = json.loads(config_path.read_text(encoding="utf-8"))
            source["text_config"].update(engram_num_embeddings=assets["num_embeddings"], engram_vocab_size=16)
            validated = _released_engram_assets(source, str(assets_path), allow_padding=True)
            self.assertEqual(validated["primes"], assets["primes"])
            for backend in ("host", "device"):
                with self.subTest(backend=backend):
                    config = build_config(
                        {**_checkpoint_layout(), "engram_storage_backend": backend}, str(assets_path),
                    )
                    self.assertEqual(vars(config)["v41_engram_table_pad_multiple"], 16)
                    for layer_id, logical, physical in zip(
                            assets["layer_ids"], assets["num_embeddings"], assets["padded_num_embeddings"]):
                        table = Engram(_engram_config(config, layer_id, assets), layer_id)
                        self.assertEqual(table.logical_num_embeddings, logical)
                        self.assertEqual(table.embed.weight.shape[0], physical)
                    unpadded_assets = {key: value for key, value in assets.items() if key != "padded_num_embeddings"}
                    table = Engram(_engram_config(config, 1, unpadded_assets), 1)
                    logical = assets["num_embeddings"][0]
                    self.assertEqual(table.logical_num_embeddings, logical)
                    self.assertEqual(table.embed.weight.shape[0], (logical + 15) // 16 * 16)

    def test_pretrained_builder_rejects_incompatible_assets_before_loading(self):
        """Feature: Engram asset validation.
        Description: Supply table dimensions that differ from the source configuration.
        Expectation: Loading stops before reading weight payloads.
        """
        with tempfile.TemporaryDirectory() as directory:
            config_path = _write_released_config(directory)
            assets_path = _write_engram_assets(directory, 40, (1, 14), 32)
            source = json.loads(config_path.read_text(encoding="utf-8"))
            source["text_config"].update(engram_num_embeddings=[1000, 2000], engram_vocab_size=100)
            config_path.write_text(json.dumps(source), encoding="utf-8")
            with patch.object(HyperAutoModelForCausalLM, "from_pretrained") as load:
                with self.assertRaisesRegex(ValueError, "Released Engram assets mismatch for num_embeddings"):
                    load_model(
                        _checkpoint_layout(), str(assets_path), config_path=directory, load_base_model=True,
                    )
                load.assert_not_called()

    def test_model_constructor_supports_optional_engram_layer_override(self):
        """Use asset layers by default while respecting an explicit empty override.

        Feature: DeepSeek-V4.1 optional Engram layer configuration.
        Description: Construct real models with an absent or empty Engram layer override.
        Expectation: Missing overrides retain asset layers; empty overrides install no Engram.
        """
        for override in ("absent", "empty"):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as directory:
                assets_path = _write_engram_assets(directory)
                config = build_config(_layout(), str(assets_path))
                if override == "absent":
                    del config.v41_engram_layer_ids
                    expected_layers = [1]
                else:
                    config.v41_engram_layer_ids = []
                    expected_layers = []
                model = DeepseekV41ForCausalLM(config)

            actual_layers = [
                layer_id for layer_id, layer in enumerate(model.model.layers)
                if hasattr(layer, "engram")
            ]
            self.assertEqual(actual_layers, expected_layers)
