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
"""Published V4.1 recipes use family-owned layouts at their declared topology."""

import importlib
import json
import tempfile
import unittest
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4RotaryEmbedding

from hyper_parallel.components.modules import Engram, GroupedExperts, PipelinedMhc
from hyper_parallel.components.modules.config import resolve_optimized_modules
from hyper_parallel.components.modules.module_family import FamilyShardingContext, get_family_build_info
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.family_layout import collect_owned_layouts, validate_owned_layouts
from hyper_parallel.distributed.activation_checkpoint import find_transformer_layer_container_infos
from hyper_parallel.distributed.encoder_parallel.runtime import validate_attention_replacement
from hyper_parallel.models._transformers import HyperAutoModelForCausalLM
from hyper_parallel.models._transformers.model_builder import _initialize_model_weights
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import deepseek_v41_gate
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from hyper_parallel.models.module_build import build_module_context, construct_family_model, prepare_model_components
from hyper_parallel.models.registry import get_model_adapter
from hyper_parallel.trainer.config.parser import parse_training_args
from tests.common.engram_family import small_config


SOURCE_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).with_name("fixtures") / "deepseek_v41_recipes.yaml"
ONLINE_RECIPES = (
    "hyper_parallel/models/deepseek_v41/recipe/train_deepseek_v41_online.yaml",
    "hyper_parallel/models/deepseek_v41/recipe/train_deepseek_v41_vlm_online.yaml",
)
ND_RECIPES = (
    ".agent/skills/sapp-parallel-strategy/templates/deepseek_v41.yaml",
)
GRAPH_RECIPES = (
    "hyper_parallel/compile/examples/dsv41_graph/train_deepseek_v41_graph_fsdp_tp_ep.yaml",
    "hyper_parallel/compile/examples/dsv41_graph/train_demo_graph_muon.yaml",
)


class TestDeepseekV41Recipes(unittest.TestCase):
    """Exercise real recipe targets and final ownership without distributed initialization."""

    def test_rotary_exclusion_belongs_to_the_v41_backbone(self) -> None:
        """Feature: V4.1 checkpoint container selection.

        Description: Discover identical frequency tables with and without the V4.1 adapter.
        Expectation: Only the V4.1 backbone's own rotary container is excluded.
        """
        model = torch.nn.Module()
        model.config = SimpleNamespace(model_type="deepseek_v41")
        model.model = torch.nn.Module()
        model.model.gradient_checkpointing = False
        model.model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
        model.model.rotary_emb = torch.nn.ModuleDict({"main": torch.nn.Module()})
        model.model.auxiliary = torch.nn.ModuleDict({"main": torch.nn.Module()})
        for container in (model.model.rotary_emb, model.model.auxiliary):
            container["main"].register_buffer("inv_freq", torch.ones(4), persistent=False)
        containers = find_transformer_layer_container_infos(model)
        self.assertEqual([info.path for info in containers], ["model.layers", "model.auxiliary"])

        model.config.model_type = "unregistered_test_model"
        containers = find_transformer_layer_container_infos(model)
        self.assertEqual([info.path for info in containers], ["model.layers", "model.rotary_emb", "model.auxiliary"])

    def test_training_recipes_select_direct_families(self) -> None:
        """Feature: Direct attention, expert and mHC construction.
        Description: Parse short-run overrides for the text and VLM recipes.
        Expectation: Each recipe selects TP1 fusion without a duplicate attention replacement.
        """
        for relative in ONLINE_RECIPES:
            with self.subTest(recipe=relative), tempfile.TemporaryDirectory() as directory:
                path = files("hyper_parallel.models.deepseek_v41") / "recipe" / Path(relative).name
                args = parse_training_args([str(path), "--training.max_steps=1", "--checkpoint.restore_from=null"])
                self.assertEqual(args.training.max_steps, 1)
                assets = Path(directory) / "engram.json"
                assets.write_text(json.dumps({
                    "source_model_type": "deepseek_v41", "head_dim": 64, "layer_ids": [1, 14],
                    "num_embeddings": [12, 12], "bucket_base": 16, "table_pad_multiple": args.accelerator.vp_size,
                    "max_ngram_size": 2, "num_heads": 2, "token_map": [0, 1, 2], "pad_token_id": 2,
                    "primes": [[[5, 7]], [[5, 7]]], "multipliers": [[1, 3], [1, 3]],
                }), encoding="utf-8")
                with patch.object(HyperAutoModelForCausalLM, "from_config") as build:
                    args.model.build(config_path=directory, engram_assets_path=str(assets))
                config = build.call_args.args[0]
                self.assertEqual(config.engram_storage_backend, "host")
                self.assertEqual(config.router_aux_loss_coef, 0.0001)
                self.assertEqual(config.router_bias_update_rate, 0.001)
                self.assertEqual(config.hidden_size, 1280)
                self.assertEqual(config.n_routed_experts, 16)
                self.assertEqual(len(config.v41_compress_ratios), 40)
                self.assertEqual(config.v41_vision_enabled, "vlm" in relative)
                self.assertEqual(config.v41_candidate_source_layer_id, -1)
                self.assertEqual(args.accelerator.tp_size, 1)
                recipe = self._load_recipe(relative)
                self.assertFalse(any("replace" in rule for rule in recipe["plan_overrides"]))
                settings = recipe["accelerator"]
                spec = get_model_adapter("deepseek_v41")
                setup = SimpleNamespace(mesh_context=args.accelerator, ep_config=args.accelerator.ep_config)
                context = build_module_context(setup, model_spec=spec, config=config)
                self.assertEqual(context["sequence_parallel"], settings["sequence_parallel"])
                with torch.device("meta"):
                    model = construct_family_model(build.call_args.kwargs["model_factory"], config, context=context)
                    model, _ = prepare_model_components(model, context)
                self.assertFalse(getattr(model, "_hp_replaced_module_fqns", ()))
                containers = find_transformer_layer_container_infos(model)
                expected = [("model.layers", config.num_hidden_layers)]
                if config.v41_vision_enabled:
                    expected.append(("model.vision.blocks", config.v41_vision_num_hidden_layers))
                self.assertEqual([(stack.path, len(stack.blocks)) for stack in containers], expected)
                backbone = find_transformer_layer_container_infos(model.model)
                self.assertEqual([(stack.path, len(stack.blocks)) for stack in backbone],
                                 [(path.removeprefix("model."), depth) for path, depth in expected])
                for layer in model.model.layers:
                    for member in (layer.self_attn, layer.attn_hc, layer.ffn_hc, layer.mlp.gate,
                                   layer.mlp.experts, layer.mlp.shared_experts):
                        self.assertEqual(get_family_build_info(member).origin, "direct")
                    gate = layer.mlp.gate
                    self.assertEqual(get_family_build_info(gate).resolved.variant, "mega")
                    self.assertEqual(gate.tokens_per_expert.shape, (2, config.num_local_experts))
                    self.assertFalse(gate.fix_router)
                    self.assertEqual(gate.bias_vl is not None, config.v41_vision_enabled)
                if config.v41_vision_enabled:
                    matched = validate_attention_replacement(model, spec.encoder_parallel())
                    self.assertEqual(len(matched), config.v41_vision_num_hidden_layers)
                    model.model.vision.blocks[0].attn.module_fqn = "model.vision.blocks.1.attn"
                    with self.assertRaisesRegex(RuntimeError, "blocks.0.attn"):
                        validate_attention_replacement(model, spec.encoder_parallel())
                self._check_online_layouts(model, settings)
                self._check_rotary_embeddings(model.model, config)

                overridden = parse_training_args([
                    str(path),
                    "--model.config.v41_indexer_loss_coeff=0.025",
                    "--model.config.optimized_modules.gate.implementation=local",
                ])
                with patch.object(HyperAutoModelForCausalLM, "from_config") as build:
                    overridden.model.build(config_path=directory, engram_assets_path=str(assets))
                self.assertEqual(build.call_args.args[0].v41_indexer_loss_coeff, 0.025)
                gate = resolve_optimized_modules(build.call_args.args[0])["gate"]
                self.assertEqual(gate["implementation"], "local")

    def _check_rotary_embeddings(self, decoder, config) -> None:
        """Check both RoPE tables after meta initialization, including long-context rounding."""
        tables = decoder.rotary_emb.to_empty(device="cpu")
        rebuild_materialized_state(tables, MaterializationContext(reason="random_init", device=torch.device("cpu")))
        reference = DeepseekV4RotaryEmbedding(config)
        positions = torch.tensor([[0, 4095, 65536, 1048575]])
        for dtype in (torch.float32, torch.bfloat16):
            hidden = torch.zeros(1, positions.size(1), config.head_dim, dtype=dtype)
            _, embeddings, _ = decoder._prepare_decoder_inputs(torch.zeros_like(positions), hidden, positions, {})
            for name in ("main", "compress"):
                self.assertEqual(get_family_build_info(tables[name]).origin, "direct")
                expected = reference(hidden, position_ids=positions, layer_type=name)
                torch.testing.assert_close(embeddings[name], expected, rtol=0, atol=0)

    def _check_online_layouts(self, model, settings) -> None:
        """Check the real Host table and expert owners with the recipe logical topology."""
        context = FamilyShardingContext(
            ("tp", "cp", "ep"), {axis: settings[f"{axis}_size"] for axis in ("tp", "cp", "ep", "vp")},
            {name: tuple(param.shape) for name, param in model.named_parameters()}, settings["sequence_parallel"],
        )
        owned = collect_owned_layouts(model, context)
        validate_owned_layouts(model, SimpleNamespace(modules=owned.specs), owned, context)
        for index in (1, 14):
            member = model.model.layers[index].engram
            info = get_family_build_info(member)
            self.assertEqual((info.origin, info.resolved.variant), ("direct", "host"))
            layout = owned.specs[f"model.layers.{index}.engram"]
            self.assertEqual(set(layout.params), set(dict(member.named_parameters())))
            self.assertEqual(layout.params["embed.weight"]["vp"], Shard(0))
        layer = model.model.layers[0]
        self.assertEqual(layer.mlp.experts.config.routing_weight_mode, "output")
        self.assertEqual(get_family_build_info(layer.mlp.experts).resolved.arguments["dispatch_mode"], "push")
        self._assert_expert_layouts(layer, owned, fused=True)
        self._assert_mhc_layouts(layer, owned, settings, fused=True)

    def test_direct_mega_gate_materializes_native_state(self) -> None:
        """Feature: Direct MegaGate initialization.
        Description: Materialize text and visual gates with the configured scale.
        Expectation: Biases and transient load counters are zero and only projection weights train.
        """
        for vision in (False, True):
            with self.subTest(vision=vision), torch.random.fork_rng(devices=[]):
                torch.manual_seed(41)
                config = SimpleNamespace(
                    hidden_size=128, num_local_experts=16, num_experts_per_tok=6, initializer_range=0.035,
                    scoring_func="sqrtsoftplus", routed_scaling_factor=1.5, v41_vision_enabled=vision,
                )
                with torch.device("meta"):
                    gate = deepseek_v41_gate(config=config, megakernel=True)
                self.assertTrue(all(parameter.is_meta for parameter in gate.parameters()))
                gate.to_empty(device="cpu")
                # Use the native model initialization branch, which resets only opted-in modules.
                with torch.no_grad(), patch.object(gate, "initialize_weights", return_value=None, create=True):
                    for parameter in gate.parameters():
                        parameter.fill_(float("nan"))
                    gate.tokens_per_expert.fill_(7)
                    _initialize_model_weights(gate)
                context = MaterializationContext(reason="random_init", device=torch.device("cpu"))
                rebuild_materialized_state(gate, context)
                self.assertAlmostEqual(gate.weight.std().item(), config.initializer_range, delta=0.0035)
                expected_keys = {"weight", "bias", "bias_vl"} if vision else {"weight", "bias"}
                self.assertEqual(set(gate.state_dict()), expected_keys)
                self.assertEqual([name for name, p in gate.named_parameters() if p.requires_grad], ["weight"])
                self.assertEqual(gate.bias.count_nonzero().item(), 0)
                if vision:
                    self.assertEqual(gate.bias_vl.count_nonzero().item(), 0)
                torch.testing.assert_close(gate.tokens_per_expert, torch.zeros(2, 16, dtype=torch.long))

    def test_direct_gate_preserves_modality_statistics(self) -> None:
        """Feature: Direct V4.1 Gate construction.
        Description: Compare local and fused gates on learned and fixed routes with identical parameters.
        Expectation: Token masks, per-modality bias updates and auxiliary gradients match.
        """
        for fixed in (False, True):
            with self.subTest(fixed=fixed), torch.random.fork_rng(devices=[]):
                torch.manual_seed(41)
                config = SimpleNamespace(
                    hidden_size=4, num_local_experts=6, num_experts_per_tok=2,
                    scoring_func="sqrtsoftplus", routed_scaling_factor=1.5, v41_vision_enabled=True,
                    router_bias_update_rate=0.01, router_aux_loss_coef=0.03, moe_router_force_load_balancing=fixed,
                )
                reference = deepseek_v41_gate(config=config)
                torch.nn.init.normal_(reference.weight, std=0.2)
                reference.bias.copy_(torch.linspace(-0.3, 0.3, 6))
                reference.bias_vl.copy_(-reference.bias)
                context = {"module_configs": (config,)}
                direct = deepseek_v41_gate(config=config, context=context, megakernel=True)
                direct.load_state_dict(reference.state_dict(), strict=True)
                self.assertFalse(direct.bias.requires_grad or direct.bias_vl.requires_grad)
                hidden = torch.randn(1, 4, 4)
                masks = {"image_mask": torch.tensor([[False, True, False, True]]),
                         "token_mask": torch.tensor([[True, True, False, True]])}
                expected = reference(hidden, **masks)
                actual = direct(hidden, **masks)
                torch.testing.assert_close(actual, expected)
                for gate, outputs in ((reference, expected), (direct, actual)):
                    outputs[1].square().sum().backward()
                    torch.testing.assert_close(gate.tokens_per_expert.sum(1), torch.tensor([2, 4]))
                torch.testing.assert_close(direct.weight.grad, reference.weight.grad)
                torch.testing.assert_close(direct.last_aux_loss, reference.last_aux_loss)
                torch.testing.assert_close(direct.tokens_per_expert, reference.tokens_per_expert)
                direct.update_expert_bias()
                reference.update_expert_bias()
                torch.testing.assert_close(direct.state_dict(), reference.state_dict())

    def test_family_layouts_cover_cp_and_ep_without_legacy_injection(self) -> None:
        """Feature: Public V4.1 family ownership across recipe topologies.
        Description: Build actual recipe members and validate complete layouts on meta tensors.
        Expectation: Expert EP ownership and mHC CP/TP boundaries need no legacy injections.
        """
        for relative in ND_RECIPES:
            with self.subTest(recipe=relative):
                recipe = self._load_recipe(relative)
                context = recipe["accelerator"]
                self.assertFalse(recipe["plan_overrides"])
                with torch.device("meta"):
                    layer = torch.nn.Module()
                    layer.engram = Engram(small_config(max(16, context.get("vp_size", 1))), 0, context=context)
                    settings = SimpleNamespace(num_stream=4, hidden_size=4, sinkhorn_iters=20,
                                               hc_eps=1e-6, norm_eps=1e-6, use_gamma=False, init_scale=1.0,
                                               optimized_modules={"pipelined_mhc": {"shifted": True}})
                    layer.attn_hc = PipelinedMhc(config=settings, context=context)
                    layer.ffn_hc = PipelinedMhc(config=settings, context=context)
                    layer.mlp = torch.nn.Module()
                    layer.mlp.experts = GroupedExperts(config=GroupedExpertsConfig(
                        max(16, context["ep_size"]), 4, 4, num_layers=1, top_k=2,
                    ), context=context)
                    model = torch.nn.Module()
                    model.model = torch.nn.Module()
                    model.model.layers = torch.nn.ModuleList([layer])
                sharding_context = FamilyShardingContext(
                    ("tp", "cp", "ep"), {axis: context.get(f"{axis}_size", 1) for axis in ("tp", "cp", "ep", "vp")},
                    {name: tuple(parameter.shape) for name, parameter in model.named_parameters()},
                    context["sequence_parallel"],
                )
                owned = collect_owned_layouts(model, sharding_context)
                validate_owned_layouts(model, SimpleNamespace(modules=owned.specs), owned, sharding_context)
                self.assertEqual(len(owned.specs), 4, f"{relative}: unexpected ownership: {owned.specs.keys()}")
                self.assertIsNotNone(get_family_build_info(layer.engram))
                self._assert_expert_layouts(layer, owned, fused=False)
                self._assert_mhc_layouts(layer, owned, context, fused=False)

    def test_graph_recipes_keep_expert_dispatch_and_local_engram(self) -> None:
        """Feature: Graph compatibility.
        Description: Inspect the auxiliary graph plans at VP size one.
        Expectation: EP keeps its local compute rule and the Engram table is replicated.
        """
        for relative in GRAPH_RECIPES:
            with self.subTest(recipe=relative):
                recipe = self._load_recipe(relative)
                settings = recipe["accelerator"]
                expert = next(
                    rule for rule in recipe["plan_overrides"] if rule["match"] == "model.layers.*.mlp.forward"
                )
                self.assertEqual(expert["when"], "ep")
                self.assertEqual(expert["replace"]["kind"], "method")
                module, _, name = expert["replace"]["implementation"]["_target_"].rpartition(".")
                factories = get_model_adapter("deepseek_v41").expert_parallel()
                self.assertIs(getattr(importlib.import_module(module), name), factories.deepseek_v41_ep_compute_fn)
                self.assertEqual(recipe["plan_overrides"], [expert])
                with torch.device("meta"):
                    member = Engram(small_config(), 0, context=settings)
                context = FamilyShardingContext(
                    ("tp",), {"tp": settings["tp_size"], "cp": 1, "ep": settings["ep_size"], "vp": 1}, {},
                )
                layout = collect_owned_layouts(torch.nn.Sequential(member), context).specs["0"]
                self.assertEqual(layout.params["embed.weight"], {"tp": Replicate()})

    def _load_recipe(self, relative: str) -> dict:
        """Load packaged recipe fields and reject stale snapshots in a source checkout."""
        fixtures = yaml.safe_load(FIXTURES.read_text(encoding="utf-8"))
        self.assertEqual(set(fixtures), set((*ONLINE_RECIPES, *ND_RECIPES, *GRAPH_RECIPES)))
        recipe = fixtures[relative]
        backend = "cann" if relative in ONLINE_RECIPES else "native"
        for family in ("dsa_indexer", "deepseek_sparse_attention", "dsa_indexer_kl"):
            self.assertEqual(recipe["ops"][family], backend)
        source = SOURCE_ROOT / relative
        if source.is_file():
            published = yaml.safe_load(source.read_text(encoding="utf-8"))
            expected = {"accelerator": published["accelerator"], "plan_overrides": published.get("plan_overrides", []),
                        "ops": published["ops"]}
            self.assertEqual(recipe, expected, f"Recipe fixture differs from source: {relative}")
        return recipe

    def _assert_expert_layouts(self, layer, owned, *, fused: bool) -> None:
        """Check that execution selection and complete expert matrices share one EP owner."""
        variant = get_family_build_info(layer.mlp.experts).resolved.variant
        self.assertEqual(variant, "ep_mega" if fused else "ep",
                         f"Expected fused={fused} expert execution, got {variant}")
        experts = owned.specs["model.layers.0.mlp.experts"]
        self.assertEqual(experts.params, {name: {"ep": Shard(0)} for name in ("gate_up_proj", "down_proj")},
                         f"Experts must own complete EP matrices, got {experts.params}")

    def _assert_mhc_layouts(self, layer, owned, context, *, fused: bool) -> None:
        """Check the two independent coefficient boundaries against the recipe topology."""
        for name in ("attn_hc", "ffn_hc"):
            member = getattr(layer, name)
            self.assertEqual(get_family_build_info(member).resolved.variant, "shifted_npu" if fused else "shifted")
            layout = owned.specs[f"model.layers.0.{name}"]
            self.assertEqual(set(layout.params), {"fn", "base", "scale"})
            self.assertTrue(all(value == Replicate() for named in layout.params.values()
                                for value in named.values()))
            self.assertEqual(layout.in_dst["hidden_streams"]["cp"],
                             Shard(1) if context["cp_size"] > 1 else Replicate())
            self.assertEqual(layout.in_dst["hidden_streams"]["tp"],
                             Shard(1) if context["tp_size"] > 1 and context["sequence_parallel"] else Replicate())
