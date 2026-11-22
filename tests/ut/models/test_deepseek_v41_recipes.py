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
from transformers import Qwen3_5Config, Qwen3_5MoeConfig

from hyper_parallel.components.modules import Engram, PipelinedMhc
from hyper_parallel.components.modules.module_family import FamilyShardingContext, get_family_build_info
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.family_layout import collect_owned_layouts, validate_owned_layouts
from hyper_parallel.models.module_build import resolve_effective_model_spec
from hyper_parallel.trainer.config.resolver import resolve_config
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


def _family(rule: dict, config: SimpleNamespace, context: dict) -> torch.nn.Module:
    """Construct the exact public replacement requested by a recipe."""
    arguments = dict(rule["replace"]["implementation"])
    module, _, name = arguments.pop("_target_").rpartition(".")
    factory = getattr(importlib.import_module(module), name)
    return factory(config=config, context=context, **arguments)


class TestDeepseekV41Recipes(unittest.TestCase):
    """Exercise real recipe targets and final ownership without distributed initialization."""

    def test_family_layouts_cover_cp_and_ep_without_legacy_injection(self) -> None:
        """Shared-family recipes build complete ownership using their declared axis sizes."""
        for relative in RECIPES:
            with self.subTest(recipe=relative):
                recipe = self._load_recipe(relative)
                context = recipe["accelerator"]
                rules = recipe["plan_overrides"]
                fused = relative in RECIPES[:3]
                with torch.device("meta"):
                    layer = torch.nn.Module()
                    settings = SimpleNamespace(num_stream=4, hidden_size=4, sinkhorn_iters=20,
                                               hc_eps=1e-6, norm_eps=1e-6, use_gamma=False, init_scale=1.0)
                    engram_config = small_config(max(16, context["ep_size"]))
                    mhc_rules = [rule for rule in rules if "_hc" in str(rule["match"])]
                    self.assertLessEqual(len(mhc_rules), 1)
                    if fused:
                        self.assertEqual(len(mhc_rules), 1)
                    for rule in mhc_rules:
                        self.assertEqual(set(rule), {"match", "replace"})
                        self.assertEqual(rule["replace"]["implementation"]["_target_"],
                                         "hyper_parallel.components.modules.PipelinedMhc")
                    engram_rule = next((rule for rule in rules if rule["match"] == "model.layers.*.engram"), None)
                    if engram_rule:
                        self.assertEqual(set(engram_rule), {"match", "replace"})
                    layer.engram = (_family(engram_rule, engram_config, context) if engram_rule
                                    else Engram(config=engram_config, context=context))
                    for name in ("attn_hc", "ffn_hc"):
                        member = (_family(mhc_rules[0], settings, context) if mhc_rules
                                  else PipelinedMhc(config=settings, context=context))
                        setattr(layer, name, member)
                    model = torch.nn.Module()
                    model.model = torch.nn.Module()
                    model.model.layers = torch.nn.ModuleList([layer])
                sharding_context = FamilyShardingContext(
                    ("tp", "cp", "ep"), {axis: context[f"{axis}_size"] for axis in ("tp", "cp", "ep")},
                    {name: tuple(parameter.shape) for name, parameter in model.named_parameters()},
                    context["sequence_parallel"],
                )
                owned = collect_owned_layouts(model, sharding_context)
                validate_owned_layouts(model, SimpleNamespace(modules=owned.specs), owned, sharding_context)
                self.assertEqual(len(owned.specs), 3)
                self.assertIsNotNone(get_family_build_info(layer.engram))
                if fused:
                    engram_layout = owned.specs["model.layers.0.engram"]
                    self.assertEqual(set(engram_layout.params), set(dict(layer.engram.named_parameters())))
                    self.assertEqual(engram_layout.params["embed.weight"]["ep"], Shard(0))
                expected = "shifted_npu" if fused else "local"
                self._assert_mhc_layouts(layer, owned, context, expected)

    def _load_recipe(self, relative: str) -> dict:
        """Load packaged recipe fields and reject stale snapshots in a source checkout."""
        fixtures = yaml.safe_load(FIXTURES.read_text(encoding="utf-8"))
        self.assertEqual(set(fixtures), set(RECIPES))
        recipe = fixtures[relative]
        source = SOURCE_ROOT / relative
        if source.is_file():
            published = yaml.safe_load(source.read_text(encoding="utf-8"))
            expected = {"accelerator": published["accelerator"], "plan_overrides": published.get("plan_overrides", [])}
            self.assertEqual(recipe, expected, f"Recipe fixture differs from source: {relative}")
        return recipe

    def _assert_mhc_layouts(self, layer, owned, context, variant: str) -> None:
        """Check the two independent coefficient boundaries against the recipe topology."""
        for name in ("attn_hc", "ffn_hc"):
            member = getattr(layer, name)
            self.assertEqual(get_family_build_info(member).resolved.variant, variant)
            layout = owned.specs[f"model.layers.0.{name}"]
            self.assertEqual(set(layout.params), {"fn", "base", "scale"})
            self.assertTrue(all(value == Replicate() for named in layout.params.values()
                                for value in named.values()))
            self.assertEqual(layout.in_dst["hidden_streams"]["cp"],
                             Shard(1) if context["cp_size"] > 1 else Replicate())


class TestModelRecipes(unittest.TestCase):
    """Validate shipped model recipes and their family selection on CPU."""

    def test_recipe_family_selection_and_training_defaults(self) -> None:
        """Resolve each recipe once and verify Qwen attention choices from the same config."""
        model_root = SOURCE_ROOT / "hyper_parallel" / "models"
        qwen_configs = {"qwen3_8": Qwen3_5Config, "qwen3_6_moe": Qwen3_5MoeConfig}
        for path in sorted(model_root.glob("*/recipes/*.yaml")):
            relative = path.relative_to(model_root)
            with self.subTest(recipe=str(relative)):
                text = path.read_text(encoding="utf-8")
                raw = yaml.safe_load(text)
                self.assertNotIn("plan_overrides", raw)
                self.assertNotIn(".adapter.", text)
                self.assertNotIn("hyper_parallel.components.modules.", text)
                if "_target_" not in raw.get("model", {}) or "dataset" not in raw:
                    continue
                config = resolve_config(raw)
                self.assertEqual(config.model_init_dtype, "float32")
                self.assertEqual(config.plan_overrides, [])
                self.assertTrue(config.optimizer.fp32_main_params)
                model_config_class = qwen_configs.get(relative.parts[0])
                if model_config_class is None:
                    continue
                spec = config.model.model_spec.build()
                full_config = model_config_class()
                self.assertIs(resolve_effective_model_spec(full_config, spec), spec)
                vlm = "vlm" in path.stem
                model = SimpleNamespace(config=full_config if vlm else full_config.text_config)
                selected = {request.target.__name__: request.kwargs
                            for request in spec.replacements(model=model, context={"cp_size": 2})}
                degree = 1 if "p2p" in path.stem else None
                self.assertEqual(selected["GatedDeltaNet"]["backend"], "triton")
                self.assertEqual(selected["GatedDeltaNet"]["conv_backend"], "eager" if degree == 1 else "triton")
                self.assertEqual(selected["GatedDeltaNet"]["ulysses_degree"], degree)
                self.assertEqual(selected["GatedGroupedQueryAttention"]["ulysses_cp_size"], degree or 2)
                self.assertEqual(selected["GatedGroupedQueryAttention"]["kv_cp_size"], 2 // (degree or 2))
                if vlm:
                    self.assertIn("AxialVisionTransformer", selected)
                if model_config_class is Qwen3_5MoeConfig:
                    self.assertEqual(dict(selected["GroupedExperts"]), {})
