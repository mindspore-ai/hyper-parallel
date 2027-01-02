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
"""Native DeepSeek architecture, checkpoint and training-recipe contracts."""

from contextlib import ExitStack
from copy import deepcopy
from importlib.resources import files
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, DeepseekV3Config
from transformers.models.deepseek_v3.modeling_deepseek_v3 import DeepseekV3ForCausalLM as HFV3

from hyper_parallel.codegen.model_build_overlay import use_codegen_model_build_overlay
from hyper_parallel.codegen.session import CodegenBuildSession
from hyper_parallel.components.checkpoint.huggingface_checkpointer import HuggingFaceCheckpointer
from hyper_parallel.components.modules.attention.multi_latent_attention.multi_latent_attention import (
    MLAInputs, MultiLatentAttentionModule,
)
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.mesh import (
    DistributedSetup, LogicalDeviceMesh, MeshContext, ParallelTopologySpec, resolve_parallel_layout,
)
from hyper_parallel.models import HyperAutoModelForCausalLM
from hyper_parallel.models._transformers import auto_model
from hyper_parallel.models.deepseek_v3 import get_adapter_spec
from hyper_parallel.models.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3ForCausalLM, HPDeepseekV3ForCausalLM as HPV3, load_model,
)
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from hyper_parallel.models.module_build import model_weight_mapping
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.config.parallelism import normalize_distributed_setup_overrides
from tests.common.op_precision_sequence import _dense_attention


def tiny_config(**overrides: object) -> DeepseekV3Config:
    """Cover dense and MoE roles, and grouped routing."""
    values = {
        "vocab_size": 48,
        "hidden_size": 16,
        "intermediate_size": 24,
        "moe_intermediate_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "q_lora_rank": 8,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 4,
        "v_head_dim": 4,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "n_group": 2,
        "topk_group": 1,
        "first_k_dense_replace": 1,
        "max_position_embeddings": 64,
        "use_cache": False,
        "attention_dropout": 0.0,
    }
    values.update(overrides)
    config = DeepseekV3Config.from_dict(values)
    config._attn_implementation = "eager"
    config.architectures = ["DeepseekV3ForCausalLM"]
    return config


def native_weights(weights: dict[str, torch.Tensor], layers: int = 2) -> dict[str, torch.Tensor]:
    """Independently concatenate the released latent matrices for state/gradient comparisons."""
    result = dict(weights)
    for index in range(layers):
        prefix = f"model.layers.{index}.self_attn."
        for suffix in ("weight", "bias"):
            query = prefix + f"q_a_proj.{suffix}"
            if query in result:
                result[prefix + f"linear_qkv.{suffix}"] = torch.cat((
                    result.pop(query), result.pop(prefix + f"kv_a_proj_with_mqa.{suffix}"),
                ))
    return result


class TestNativeDeepseekV3(unittest.TestCase):
    """Use real CPU forwards and real checkpoint conversion; no distributed setup."""

    def setUp(self) -> None:
        """Isolate RNG state and avoid excessive CPU thread overhead on tiny matrices."""
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, threads)
        torch.manual_seed(37)

        # Only substitute device kernels. Keep the production projections, routing and loss graph.
        run_attention = MultiLatentAttentionModule.run_attention

        def cpu_mla(module: MultiLatentAttentionModule, inputs: MLAInputs) -> tuple[torch.Tensor, None]:
            """Keep MLA projection and layout logic while supplying a CPU attention function."""
            inputs.options["attention_interface"] = _dense_attention
            return run_attention(module, inputs)

        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(MultiLatentAttentionModule, "run_attention", cpu_mla))

    def test_forward_and_all_gradients_match_hf(self) -> None:
        """Feature: Native DeepSeek numerical parity
        Description: Compare HF and native models with matched weights across RoPE variants.
        Expectation: Logits, loss and all parameter gradients agree within tolerance.
        """
        ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
        linear = {"rope_type": "linear", "rope_theta": 10000.0, "factor": 4.0}
        yarn = dict(linear, rope_type="yarn", original_max_position_embeddings=32, mscale=1.0, mscale_all_dim=1.0)
        cases = {
            "interleaved": {"attention_bias": True, "rope_interleave": True},
            "linear": {"rope_parameters": linear},
            "yarn": {"rope_parameters": yarn},
        }
        cases["half_split"] = {"attention_bias": True, "rope_interleave": False}
        for layout, options in cases.items():
            with self.subTest(rope=layout):
                config = tiny_config(**options)
                reference = HFV3(deepcopy(config))
                # Nonzero correction state prevents a lost router buffer from going unnoticed.
                reference.model.layers[1].mlp.gate.e_score_correction_bias.copy_(torch.linspace(-0.1, 0.1, 8))
                candidate = HPV3(deepcopy(config))
                candidate.load_state_dict(native_weights(reference.state_dict()), strict=True)
                expected, actual = reference(ids, labels=ids), candidate(ids, labels=ids)
                torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(actual.loss, expected.loss, atol=1e-6, rtol=1e-5)
                actual.loss.backward()
                expected.loss.backward()
                gradients = native_weights({name: value.grad for name, value in reference.named_parameters()
                                            if value.grad is not None})
                for name, parameter in candidate.named_parameters():
                    with self.subTest(parameter=name):
                        if name not in gradients:
                            self.assertIsNone(parameter.grad)
                        else:
                            self.assertIsNotNone(parameter.grad)
                            torch.testing.assert_close(parameter.grad, gradients[name], atol=2e-6, rtol=2e-5)

    def test_official_checkpoint_load_export_and_hf_fallback(self) -> None:
        """Feature: Checkpoint conversion
        Description: Load per-expert weights through both factories and export the native model.
        Expectation: Fused tensors match the source and the HF reload reproduces the logits.
        """
        ids = torch.tensor([[1, 2, 3, 4]])
        with TemporaryDirectory() as source, TemporaryDirectory() as export:
            reference = HFV3(tiny_config())
            reference.save_pretrained(source, save_original_format=True)
            with patch.object(auto_model, "_current_device", return_value=torch.device("cpu")):
                candidate = load_model(
                    source, torch_dtype=torch.float32, attn_implementation="eager",
                )
                baseline = load_model(
                    source, torch_dtype=torch.float32, attn_implementation="eager", force_hf=True,
                )
            self.assertIsInstance(candidate, HPV3)
            self.assertIs(type(baseline), HFV3)
            expected_weights = native_weights(reference.state_dict())
            self.assertEqual(set(candidate.state_dict()), set(expected_weights))
            for name, value in candidate.state_dict().items():
                torch.testing.assert_close(value, expected_weights[name], atol=0, rtol=0)
            candidate.save_pretrained(export, save_original_format=True)
            restored = HFV3.from_pretrained(export, attn_implementation="eager")
            torch.testing.assert_close(restored(ids).logits, baseline(ids).logits, atol=0, rtol=0)
            torch.testing.assert_close(candidate(ids).logits, baseline(ids).logits, atol=1e-6, rtol=1e-5)

    def test_bf16_checkpoint_with_recipe_initialization(self) -> None:
        """Feature: Recipe initialization precision
        Description: Build both factories from a BF16 checkpoint using the full recipe.
        Expectation: The native model initializes in FP32 and agrees with HF on logits and loss.
        """
        ids = torch.tensor([[1, 2, 3, 4]])
        recipe = load_training_config(str(files("hyper_parallel.models.deepseek_v3") / "recipe" / "deepseek_v3.yaml"))
        with TemporaryDirectory() as source, \
                patch.object(auto_model, "_current_device", return_value=torch.device("cpu")):
            reference = HFV3(tiny_config()).bfloat16()
            reference.save_pretrained(source, save_original_format=True)
            options = {
                "pretrained_model_name_or_path": source,
                "local_files_only": True,
                "load_base_model": True,
                "model_init_dtype": recipe.model_init_dtype,
            }
            model = recipe.model.build(**options)
            baseline = recipe.model.build(force_hf=True, **options)
            self.assertIs(type(model), HPV3)
            self.assertIs(type(baseline), HFV3)
            self.assertEqual({param.dtype for param in model.parameters()}, {torch.float32})
            expected = baseline(ids, labels=ids)
            actual = model(ids, labels=ids)
            torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(actual.loss, expected.loss, atol=1e-6, rtol=1e-5)

            loaded = load_model(source, torch_dtype=torch.bfloat16, attn_implementation="eager")
            torch.testing.assert_close(loaded(ids).logits, expected.logits, atol=1e-6, rtol=1e-5)

    def test_top_one_router_keeps_correction_buffer(self) -> None:
        """Feature: Top-1 grouped routing
        Description: Bias the last expert with a non-trainable correction and route zero inputs.
        Expectation: The selected expert receives the full configured routing scale.
        """
        config = tiny_config(num_experts_per_tok=1, norm_topk_prob=True)
        gate = HPV3(config).model.layers[1].mlp.gate
        self.assertIn("e_score_correction_bias", dict(gate.named_buffers()))
        self.assertNotIn("e_score_correction_bias", dict(gate.named_parameters()))
        gate.e_score_correction_bias[-1] = 2.0
        _, weights, indices = gate(torch.zeros(1, 4, config.hidden_size))
        torch.testing.assert_close(indices, torch.full_like(indices, config.n_routed_experts - 1))
        torch.testing.assert_close(weights, torch.full_like(weights, config.routed_scaling_factor))

    def test_attention_uses_builder_dtype(self) -> None:
        """Feature: Attention initialization
        Description: Build directly with BF16 checkpoint metadata and run a CPU forward.
        Expectation: Every parameter follows the constructor dtype and logits span the vocabulary.
        """
        ids = torch.tensor([[1, 2, 3, 4]])
        config = tiny_config(dtype=torch.bfloat16)
        model = HPV3(config)
        self.assertEqual(config.dtype, torch.bfloat16)
        self.assertEqual({param.dtype for param in model.parameters()}, {torch.get_default_dtype()})
        self.assertEqual(model(ids).logits.shape, (1, 4, config.vocab_size))

    def test_meta_rebuilds_rotary_without_checkpoint_owned_state_mutation(self) -> None:
        """Feature: Materialization from meta
        Description: Rebuild buffers after filling the router correction with a known value.
        Expectation: RoPE matches eager initialization and the correction remains unchanged.
        """
        config = tiny_config()
        reference = HPV3(deepcopy(config))
        with torch.device("meta"):
            candidate = HPV3(deepcopy(config))
        candidate.to_empty(device="cpu")
        candidate.model.layers[1].mlp.gate.e_score_correction_bias.fill_(0.75)
        rebuild_materialized_state(candidate, MaterializationContext(
            reason="checkpoint_load", device=torch.device("cpu"),
        ))
        for name, value in reference.model.rotary_emb.named_buffers():
            torch.testing.assert_close(getattr(candidate.model.rotary_emb, name), value, atol=0, rtol=0)
        torch.testing.assert_close(candidate.model.layers[1].mlp.gate.e_score_correction_bias,
                                   torch.full((8,), 0.75), atol=0, rtol=0)
        self.assertFalse(any("inv_freq" in name for name in candidate.state_dict()))

    def test_generic_facade_keeps_hf_default(self) -> None:
        """Feature: Generic HyperAuto construction
        Description: Construct the model without specifying a model factory.
        Expectation: The result uses the original Transformers class.
        """
        with patch.object(auto_model, "_current_device", return_value=torch.device("cpu")):
            baseline = HyperAutoModelForCausalLM.from_config(tiny_config(), torch_dtype=torch.float32)
            self.assertIs(type(baseline), HFV3)

    def test_default_configuration_parameter_catalogs(self) -> None:
        """Feature: Full model dimensions
        Description: Construct full-depth HF and native models on meta and compare state dictionaries.
        Expectation: Every fused parameter name and shape matches its HF counterpart.
        """
        with torch.device("meta"):
            config = DeepseekV3Config()
            config._attn_implementation = "eager"
            reference = HFV3(deepcopy(config))
            candidate = HPV3(deepcopy(config))
            expected = native_weights(reference.state_dict(), layers=config.num_hidden_layers)
            self.assertEqual({name: tuple(value.shape) for name, value in candidate.state_dict().items()},
                             {name: tuple(value.shape) for name, value in expected.items()})

    def test_fsdp_plan_covers_dense_and_sparse_layers(self) -> None:
        """Verify that the HF baseline and HP model retain the same FSDP wrapping order."""
        for model_class in (HPV3, HFV3):
            with self.subTest(model=model_class.__name__):
                units = get_adapter_spec().fsdp_plan(model_class(tiny_config()))
                self.assertEqual([unit.fqn for unit in units], [
                    "model.embed_tokens", "model.layers.0.self_attn", "model.layers.0.mlp",
                    "model.layers.1.self_attn", "model.layers.1.mlp.gate", "model.layers.1.mlp.experts",
                    "model.layers.1.mlp.shared_experts", "lm_head",
                ])

    def test_native_mla_sharding(self) -> None:
        """Feature: MLA tensor parallelism
        Description: Plan an HP decoder layer on a logical TP2 mesh.
        Expectation: Latent inputs replicate, head projections split by output and o_proj by input.
        """
        mesh = LogicalDeviceMesh(("dp", "tp"), (1, 2))
        attention = "model.layers.0.self_attn"
        model = HPV3(tiny_config(num_hidden_layers=1))
        plan = ShardingPlanner().plan(model, mesh, tp_size=2, sequence_parallel=False)
        params = plan.modules[attention].params
        self.assertIn(f"{attention}.linear_qkv.weight", plan.owned_parameter_names)
        self.assertEqual(params["linear_qkv.weight"]["tp"], Replicate())
        self.assertEqual(params["q_b_proj.weight"]["tp"], Shard(0))
        self.assertEqual(params["kv_b_proj.weight"]["tp"], Shard(0))
        self.assertEqual(params["o_proj.weight"]["tp"], Shard(1))

    def test_native_mapping_is_isolated_from_hf(self) -> None:
        """Feature: Class-specific checkpoint conversion
        Description: Resolve both implementations with the same HF configuration.
        Expectation: Only the HP class registers fused latent projections.
        """
        candidate = HPV3(tiny_config())
        reference = HFV3(tiny_config())
        self.assertIs(DeepseekV3ForCausalLM, HPV3)
        self.assertIs(candidate.config_class, reference.config_class)
        hp_targets = {key for rule in model_weight_mapping(candidate) for key in rule.target_patterns}
        hf_targets = {key for rule in model_weight_mapping(reference) for key in rule.target_patterns}
        self.assertIn("self_attn.linear_qkv.weight", hp_targets)
        self.assertIn("self_attn.linear_qkv.bias", hp_targets)
        self.assertNotIn("self_attn.linear_qkv.weight", hf_targets)
        self.assertNotIn("self_attn.linear_qkv.bias", hf_targets)

    def test_native_checkpoint_exports_official_weights_without_changing_history(self) -> None:
        """Feature: Export after loading a checkpoint with native keys
        Description: Save native projections and stacked experts, load them, then export for HF.
        Expectation: Both loaders preserve their empty history and HF recovers every tensor.
        """
        model = HPV3(tiny_config(q_lora_rank=12, attention_bias=True))
        with TemporaryDirectory() as source, \
                patch.object(auto_model, "_current_device", return_value=torch.device("cpu")):
            model.save_pretrained(source, save_original_format=False)
            for loader in ("dcp", "legacy"):
                with self.subTest(loader=loader), TemporaryDirectory() as export, \
                        patch.dict(os.environ, {"HYPER_PARALLEL_HF_LOADER": loader}):
                    loaded = load_model(source, torch_dtype=torch.float32, attn_implementation="eager")
                    self.assertEqual(loaded._weight_conversions, [])
                    loaded.save_pretrained(export, save_original_format=True)
                    self.assertEqual(loaded._weight_conversions, [])
                    targets = {key for rule in model_weight_mapping(loaded) for key in rule.target_patterns}
                    self.assertIn("self_attn.linear_qkv.weight", targets)
                    self.assertIn("mlp.experts.gate_up_proj", targets)
                    with safe_open(str(Path(export) / "model.safetensors"), framework="pt") as weights:
                        self.assertIn("model.layers.0.self_attn.q_a_proj.bias", weights.keys())
                        self.assertIn("model.layers.1.mlp.experts.0.gate_proj.weight", weights.keys())
                    restored = AutoModelForCausalLM.from_pretrained(export, attn_implementation="eager")
                    self.assertIs(type(restored), HFV3)
                    self.assertEqual(restored.config.architectures, ["DeepseekV3ForCausalLM"])
                    self.assertEqual(restored.config.model_type, "deepseek_v3")
                    expected = native_weights(restored.state_dict())
                    torch.testing.assert_close(model.state_dict(), expected, atol=0, rtol=0)

    def test_partial_conversion_history_allows_official_reload(self) -> None:
        """Feature: Reloading a model with different expert layouts
        Description: Load stacked experts first, then individual experts into the same model.
        Expectation: The complete mapping survives a load that only converted Q and KV.
        """
        with TemporaryDirectory() as stacked, TemporaryDirectory() as official:
            HFV3(tiny_config()).save_pretrained(stacked, save_original_format=False)
            reference = HFV3(tiny_config())
            reference.save_pretrained(official, save_original_format=True)
            candidate = HPV3(tiny_config())
            for source in (stacked, official):
                loader = HuggingFaceCheckpointer(weights_mapping=model_weight_mapping(candidate))
                loader.load(source, {"model": candidate}, strict_model=True)
            torch.testing.assert_close(candidate.state_dict(), native_weights(reference.state_dict()), atol=0, rtol=0)

    def test_export_from_scratch_preserves_official_layout(self) -> None:
        """Feature: Export from random initialization
        Description: Construct two native models before exporting either, then reload both through Transformers.
        Expectation: All split projections and expert tensors reproduce the original parameters.
        """
        models = (HPV3(tiny_config(q_lora_rank=12, attention_bias=True)), HPV3(tiny_config(q_lora_rank=6)))
        for model in models:
            with self.subTest(q_lora_rank=model.config.q_lora_rank), TemporaryDirectory() as directory:
                model.save_pretrained(directory, save_original_format=True)
                restored = HFV3.from_pretrained(directory, attn_implementation="eager")
                torch.testing.assert_close(native_weights(restored.state_dict()), model.state_dict(), atol=0, rtol=0)

    def test_registry_discovers_v2_and_v3_lazily(self) -> None:
        """Feature: Lazy family registration
        Description: Look up V2 before V3 in a clean interpreter to exercise provider discovery.
        Expectation: Both register the same FSDP plan without parameter naming rules.
        """
        program = """
import importlib
import sys
from hyper_parallel.models.registry import get_model_adapter

v2 = get_model_adapter("deepseek_v2")
assert v2 is not None and v2.model_type == "deepseek_v2", f"expected a distinct V2 spec, got {v2!r}"
assert get_model_adapter("DeepseekV2ForCausalLM") is v2
assert get_model_adapter("deepseekv2") is v2
family = "deepseek_v3"
spec = get_model_adapter(family)
assert spec is importlib.import_module(f"hyper_parallel.models.{family}.{family}_spec").MODEL_SPEC
assert importlib.import_module("hyper_parallel.models.deepseek_v3").get_adapter_spec() is spec
assert "hyper_parallel.models.deepseek_v3.modeling_deepseek_v3" not in sys.modules
assert spec.model_type == family and spec is not v2
assert spec.sharding_rules is None
assert v2.sharding_rules is None
assert callable(spec.fsdp_plan) and spec.fsdp_plan is v2.fsdp_plan
"""
        result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_packed_documents_do_not_exchange_tokens(self) -> None:
        """Feature: Packed sequence isolation
        Description: Reset positions at a document boundary and compare with separate forwards.
        Expectation: Concatenated and packed logits agree.
        """
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        candidate = HPV3(tiny_config()).eval()
        packed = candidate(
            ids, position_ids=torch.tensor([[0, 1, 0, 1, 2]]), actual_seq_len=[2, 5],
        ).logits
        separate = torch.cat((candidate(ids[:, :2]).logits, candidate(ids[:, 2:]).logits), dim=1)
        torch.testing.assert_close(packed, separate, atol=1e-6, rtol=1e-5)

    def test_online_shift_labels_only_reach_loss(self) -> None:
        """Feature: Pre-shifted Online targets
        Description: Pass aligned labels and observe the decoder arguments and cross-entropy.
        Expectation: Targets bypass the decoder and contribute to loss without a second shift.
        """
        ids = torch.tensor([[1, 2, 3]])
        targets = torch.tensor([[2, 3, 4]])
        candidate = HPV3(tiny_config()).eval()
        with patch.object(candidate.model, "forward", wraps=candidate.model.forward) as decoder:
            result = candidate(ids, shift_labels=targets)
        self.assertNotIn("shift_labels", decoder.call_args.kwargs)
        expected = torch.nn.functional.cross_entropy(result.logits.flatten(0, 1).float(), targets.flatten())
        torch.testing.assert_close(result.loss, expected)

    def test_training_input_contracts(self) -> None:
        """Feature: Training input validation
        Description: Supply ambiguous inputs, caches, invalid positions.
        Expectation: Each invalid request fails before attention runs.
        """
        candidate = HPV3(tiny_config())
        ids = torch.tensor([[1, 2]])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            candidate.model()
        with self.assertRaisesRegex(ValueError, "KV cache"):
            candidate(ids, use_cache=True)
        with self.assertRaisesRegex(ValueError, "attention weights"):
            candidate(ids, output_attentions=True)
        with self.assertRaisesRegex(ValueError, "position_ids must have shape"):
            candidate(ids, position_ids=torch.arange(ids.shape[1]))


class TestDeepseekV3Recipes(unittest.TestCase):
    """Check real Trainer parsing and launcher failure/selection paths without importing devices."""

    @staticmethod
    def _launch_command(*args: str, **environment: str) -> list[str]:
        """Inspect the launcher without starting torchrun or contacting the Hub."""
        env = {**os.environ, "DRY_RUN": "1"}
        for key in ("NPROC_PER_NODE", "DEEPSEEK_SOURCE", "DEEPSEEK_DATA"):
            env.pop(key, None)
        env.update(environment)
        script = files("hyper_parallel.models.deepseek_v3") / "recipe" / "run.sh"
        result = subprocess.run(
            ["bash", str(script), *args], env=env, capture_output=True, text=True, check=True,
        )
        return shlex.split(result.stdout)

    def test_model_and_tokenizer_sources(self) -> None:
        """Feature: Scratch recipe selection
        Description: Resolve both single-device recipes with the launcher in dry-run mode.
        Expectation: Hub revisions match and the crop uses four layers with a three-step limit.
        """
        repo = "deepseek-ai/DeepSeek-V3"
        for full, flags in ((False, ()), (True, ("--full",))):
            with self.subTest(full=full):
                command = self._launch_command("--single", *flags)
                config = load_training_config(command[4], command[5:]).to_dict()
                model = config["model"]
                dataset = config["dataset"]
                tokenizer = dataset["model_assets"]["tokenizer"]
                self.assertEqual(model["pretrained_model_name_or_path"], repo)
                self.assertEqual(tokenizer["pretrained_model_name_or_path"], repo)
                self.assertRegex(model["revision"], r"^[a-f0-9]{40}$")
                self.assertEqual(tokenizer["revision"], model["revision"])
                self.assertFalse(model["load_base_model"])
                overrides = model["config_overrides"]
                self.assertIsNone(overrides["quantization_config"])
                if full:
                    self.assertNotIn("num_hidden_layers", overrides)
                else:
                    self.assertEqual(overrides["num_hidden_layers"], 4)
                self.assertEqual(dataset["data_path"], "Salesforce/wikitext")
                self.assertEqual(dataset["data_config"]["config_name"], "wikitext-103-raw-v1")
                self.assertTrue(dataset["data_config"]["repeat"])
                self.assertEqual(config["training"]["epochs"], 1)
                self.assertEqual(config["training"]["max_steps"], 1000 if full else 3)
                self.assertEqual(config["model_init_dtype"], "float32")
                self.assertTrue(config["optimizer"]["fp32_main_params"])
                self.assertEqual(config["checkpoint"]["save_ckpt"], full)
                self.assertEqual(config["training"]["global_batch_size"], 1)
                self.assertEqual(command[2], "--nproc_per_node=1")

    def test_parallel_recipes_generate_from_the_native_moe_architecture(self) -> None:
        """Feature: Eight-device recipe and Codegen
        Description: Build on a logical mesh using distributed launcher overrides.
        Expectation: CP attention and EP experts retain the native checkpoint rules.
        """
        command = self._launch_command("--distributed")
        self.assertEqual(command[2], "--nproc_per_node=8")
        self.assertEqual(Path(command[4]).name, "deepseek_v3_crop.yaml")
        recipe = load_training_config(command[4], command[5:])
        self.assertFalse(recipe.plan_overrides)
        self.assertEqual(recipe.accelerator.tp_size, 2)
        self.assertEqual(recipe.accelerator.cp_size, 2)
        self.assertEqual(recipe.accelerator.ep_size, 4)
        self.assertEqual(recipe.training.global_batch_size, 4)
        layout = resolve_parallel_layout(ParallelTopologySpec.from_config(recipe), world_size=8)
        self.assertEqual(layout.dp_size, 2)
        self.assertEqual(recipe.training.global_batch_size % (
            layout.dp_size * recipe.training.micro_batch_size), 0)
        mesh = MeshContext.from_layout(layout)
        mesh.device_mesh = LogicalDeviceMesh(("dp", "cp", "tp"), (layout.dp_size, 2, 2))
        mesh.fsdp_moe_mesh = LogicalDeviceMesh(("edp_shard", "ep"), (2, 4))
        setup = DistributedSetup(mesh_context=mesh)
        normalize_distributed_setup_overrides(setup, recipe)
        with TemporaryDirectory() as directory, \
                patch.object(auto_model, "_current_device", return_value=torch.device("cpu")), \
                use_codegen_model_build_overlay(CodegenBuildSession(), directory) as observed:
            model = HyperAutoModelForCausalLM.from_config(
                tiny_config(), distributed_setup=setup, torch_dtype=torch.float32,
                model_factory=HPV3,
            )
            self.assertEqual(observed.snapshot.to_dict()["status"], "generated")
            targets = {key for rule in model_weight_mapping(model) for key in rule.target_patterns}
            self.assertIn("self_attn.linear_qkv.weight", targets)
            self.assertIn("mlp.experts.gate_up_proj", targets)
            self.assertEqual(len(list(Path(directory).rglob("modeling_*_gen_npu.py"))), 1)
            self.assertTrue(type(model.model.layers[0].self_attn).__name__.startswith("CP"))
            self.assertEqual(type(model.model.layers[1].mlp.experts).__name__, "EPGroupedExperts")

    def test_local_assets_and_checkpoint_selection(self) -> None:
        """Feature: Local data and model selection
        Description: Exercise local scratch, positional checkpoint and missing dataset inputs.
        Expectation: Local paths clear the Hub subset, positional paths load weights and missing data fails.
        """
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text('{"vocab_size": 48, "eos_token_id": 1}', encoding="utf-8")
            data = path / "text.jsonl"
            data.write_text('{"text":"one sample"}\n', encoding="utf-8")
            for checkpoint in (False, True):
                with self.subTest(checkpoint=checkpoint):
                    if checkpoint:
                        args = self._launch_command("--single", directory, str(data))
                    else:
                        args = self._launch_command(
                            "--distributed", "--training.global_batch_size=8",
                            DEEPSEEK_SOURCE=directory, DEEPSEEK_DATA=str(data),
                        )
                    config = load_training_config(args[4], args[5:]).to_dict()
                    self.assertEqual(config["model"]["load_base_model"], checkpoint)
                    self.assertEqual(config["training"]["global_batch_size"], 1 if checkpoint else 8)
                    self.assertEqual(config["model"]["pretrained_model_name_or_path"], directory)
                    tokenizer = config["dataset"]["model_assets"]["tokenizer"]
                    self.assertEqual(tokenizer["pretrained_model_name_or_path"], directory)
                    self.assertEqual(config["dataset"]["data_path"], str(data))
                    self.assertIsNone(config["dataset"]["data_config"]["config_name"])
            with self.assertRaises(subprocess.CalledProcessError) as error:
                self._launch_command(directory, str(path / "missing"))
            self.assertIn("Missing Online JSONL dataset", error.exception.stderr)
