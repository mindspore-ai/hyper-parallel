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
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from hyper_parallel.components.modules.module_family import FamilyShardingContext, get_family_build_info
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.family_layout import collect_owned_layouts, validate_owned_layouts
from tests.common.engram_family import small_config


SOURCE_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).with_name("fixtures") / "deepseek_v41_recipes.yaml"
RECIPES = (
    "examples/training_demo/deepseek_v41/train_deepseek_v41_online.yaml",
    "examples/training_demo/deepseek_v41/train_deepseek_v41_vlm_online.yaml",
    "examples/training_demo/deepseek_v41/train_deepseek_v41_vlm_1M online_128die.yaml",
    "hyper_parallel/models/deepseek_v41/tools/nd_train_deepseek_v41_timing.yaml",
    ".agent/skills/sapp-parallel-strategy/templates/deepseek_v41.yaml",
)
GRAPH_RECIPES = (
    "hyper_parallel/compile/examples/dsv41_graph/train_deepseek_v41_graph_fsdp_tp_ep.yaml",
    "hyper_parallel/compile/examples/dsv41_graph/train_demo_graph_muon.yaml",
)


def _family(rule: dict, config: SimpleNamespace, context: dict) -> torch.nn.Module:
    """Construct the exact public replacement requested by a recipe."""
    arguments = dict(rule["replace"]["implementation"])
    module, _, name = arguments.pop("_target_").rpartition(".")
    factory = getattr(importlib.import_module(module), name)
    return factory(config=config, context=context, **arguments)


class TestDeepseekV41Recipes(unittest.TestCase):
    """Exercise real recipe targets and final ownership without distributed initialization."""

    def test_family_layouts_cover_cp_and_ep_without_legacy_injection(self) -> None:
        """Feature: Public V4.1 family ownership across recipe topologies.
        Description: Build actual recipe members and validate complete layouts on meta tensors.
        Expectation: Expert EP ownership and mHC CP/TP boundaries need no legacy injections.
        """
        for relative in RECIPES:
            with self.subTest(recipe=relative):
                recipe = self._load_recipe(relative)
                context = recipe["accelerator"]
                rules = recipe["plan_overrides"]
                selected = [rule for rule in rules
                            if any(name in str(rule["match"]) for name in ("_hc", "engram", ".mlp.experts"))]
                # Graph recipes own EP via a method to preserve packed IDs and empty splits.
                graph_ep = relative.startswith("hyper_parallel/compile/")
                self.assertEqual(len(selected), 2 if graph_ep else 3, f"{relative}: unexpected rules {selected}")
                engram_rule = next(rule for rule in selected if rule["match"] == "model.layers.*.engram")
                mhc_rule = next(rule for rule in selected if "_hc" in str(rule["match"]))
                if graph_ep:
                    route = next(rule for rule in rules if rule["match"] == "model.layers.*.mlp.forward")
                    self.assertEqual(route["when"], "ep")
                    self.assertEqual(route["replace"]["kind"], "method")
                    target = route["replace"]["implementation"]["_target_"]
                    self.assertTrue(target.endswith(".deepseek_v41_ep_compute_fn"))
                for rule in selected:
                    self.assertEqual(set(rule), {"match", "replace"})
                with torch.device("meta"):
                    layer = torch.nn.Module()
                    layer.engram = _family(engram_rule, small_config(max(16, context.get("vp_size", 1))), context)
                    settings = SimpleNamespace(num_stream=4, hidden_size=4, sinkhorn_iters=20,
                                               hc_eps=1e-6, norm_eps=1e-6, use_gamma=False, init_scale=1.0)
                    layer.attn_hc = _family(mhc_rule, settings, context)
                    layer.ffn_hc = _family(mhc_rule, settings, context)
                    if not graph_ep:
                        experts_rule = next(rule for rule in selected if str(rule["match"]).endswith(".mlp.experts"))
                        layer.mlp = torch.nn.Module()
                        layer.mlp.experts = _family(experts_rule, GroupedExpertsConfig(
                            max(16, context["ep_size"]), 4, 4, num_layers=1, top_k=2,
                        ), context)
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
                self.assertEqual(len(owned.specs), 3 if graph_ep else 4,
                                 f"{relative}: unexpected ownership: {owned.specs.keys()}")
                self.assertIsNotNone(get_family_build_info(layer.engram))
                if not graph_ep:
                    self._assert_expert_layouts(layer, owned, fused=relative in RECIPES[:3])
                self._assert_mhc_layouts(layer, owned, context, fused=relative in RECIPES[:3])

    def test_attention_backends(self) -> None:
        """Online jobs require CANN while graph and timing recipes keep native attention."""
        for relative in RECIPES:
            with self.subTest(recipe=relative):
                recipe = self._load_recipe(relative)
                expected = "cann" if relative in RECIPES[:3] else "native"
                for family in ("dsa_indexer", "deepseek_sparse_attention", "dsa_indexer_kl"):
                    self.assertEqual(recipe["ops"][family], expected)

    def test_training_recipes_preserve_fused_shifted_mhc(self) -> None:
        """Feature: Fused shifted mHC recipe contracts.
        Description: Inspect all fused online recipes, including the 128-rank long-context recipe.
        Expectation: Public native shifted mHC is selected with family-owned layouts.
        """
        for relative in RECIPES[:3]:
            with self.subTest(recipe=relative):
                rules = self._load_recipe(relative)["plan_overrides"]
                mhc = [rule for rule in rules if "_hc" in str(rule["match"])]
                replacement = next(rule for rule in mhc if "replace" in rule)
                implementation = replacement["replace"]["implementation"]
                self.assertEqual(
                    implementation,
                    {"_target_": "hyper_parallel.components.modules.PipelinedMhc",
                     "shifted": True, "megakernel": True},
                    f"{relative}: expected the public fused shifted mHC member, got {implementation}",
                )
                self.assertEqual(len(mhc), 1, f"{relative}: expected one family-owned mHC rule, got {len(mhc)}")
                self.assertEqual(set(replacement), {"match", "replace"},
                                 f"{relative}: expected only match/replace, got {set(replacement)}")

    def test_training_engram_uses_complete_family_layout(self) -> None:
        """Host Engram owns its VP table rows without an obsolete forward injection."""
        for relative in RECIPES[:3]:
            with self.subTest(recipe=relative):
                recipe = self._load_recipe(relative)
                settings = recipe["accelerator"]
                rules = [rule for rule in recipe["plan_overrides"] if "engram" in str(rule["match"])]
                self.assertEqual(len(rules), 1)
                self.assertEqual(set(rules[0]), {"match", "replace"})
                with torch.device("meta"):
                    member = _family(rules[0], small_config(max(16, settings["vp_size"])), settings)
                context = FamilyShardingContext(
                    ("tp", "cp", "ep"), {axis: settings[f"{axis}_size"] for axis in ("tp", "cp", "ep", "vp")},
                    {}, settings["sequence_parallel"],
                )
                owned = collect_owned_layouts(torch.nn.Sequential(member), context)
                layout = owned.specs["0"]
                self.assertEqual(set(layout.params), set(dict(member.named_parameters())))
                self.assertEqual(layout.params["embed.weight"]["vp"], Shard(0))

    def test_graph_recipes_keep_expert_dispatch_and_local_engram(self) -> None:
        """Check graph recipes with their supported size-one VP layout."""
        for relative in GRAPH_RECIPES:
            with self.subTest(recipe=relative):
                recipe = self._load_recipe(relative)
                settings = recipe["accelerator"]
                expert = next(rule for rule in recipe["plan_overrides"] if rule["match"] == "model.layers.*.mlp.forward")
                self.assertEqual(expert["when"], "ep")
                self.assertEqual(expert["replace"]["kind"], "method")
                table = next(rule for rule in recipe["plan_overrides"] if rule["match"] == "model.layers.*.engram")
                with torch.device("meta"):
                    member = _family(table, small_config(), settings)
                context = FamilyShardingContext(
                    ("tp",), {"tp": settings["tp_size"], "cp": 1, "ep": settings["ep_size"], "vp": 1}, {},
                )
                layout = collect_owned_layouts(torch.nn.Sequential(member), context).specs["0"]
                self.assertEqual(layout.params["embed.weight"], {"tp": Replicate()})

    def _load_recipe(self, relative: str) -> dict:
        """Load packaged recipe fields and reject stale snapshots in a source checkout."""
        fixtures = yaml.safe_load(FIXTURES.read_text(encoding="utf-8"))
        self.assertEqual(set(fixtures), set((*RECIPES, *GRAPH_RECIPES)))
        recipe = fixtures[relative]
        source = SOURCE_ROOT / relative
        if source.is_file():
            published = yaml.safe_load(source.read_text(encoding="utf-8"))
            expected = {key: published[key] for key in ("accelerator", "plan_overrides", "ops")}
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
            self.assertEqual(get_family_build_info(member).resolved.variant, "shifted_npu" if fused else "local")
            layout = owned.specs[f"model.layers.0.{name}"]
            self.assertEqual(set(layout.params), {"fn", "base", "scale"})
            self.assertTrue(all(value == Replicate() for named in layout.params.values()
                                for value in named.values()))
            self.assertEqual(layout.in_dst["hidden_streams"]["cp"],
                             Shard(1) if context["cp_size"] > 1 else Replicate())
            self.assertEqual(layout.in_dst["hidden_streams"]["tp"],
                             Shard(1) if context["tp_size"] > 1 and context["sequence_parallel"] else Replicate())
