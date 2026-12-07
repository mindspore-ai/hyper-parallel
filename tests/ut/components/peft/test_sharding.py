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
"""LoRA EP composes with dense layouts while rejecting expert-owned adapters."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from hyper_parallel.components.peft.injection import prepare_lora, validate_lora_sharding
from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsModule
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import EPGroupedExperts
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed.plan import ShardingPlan
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models._transformers.model_builder import apply_model_infrastructure, _plan_and_apply_sharding


class TestLoraSharding(unittest.TestCase):
    """Check axis guards and plan validation without starting process groups."""

    def test_ep_axis_preserves_frozen_base_and_adapter_gradients(self) -> None:
        """An EP-enabled build permits ordinary dense LoRA without changing its formula."""
        model = nn.Sequential(nn.Linear(8, 8))
        base = model[0].weight
        apply_model_infrastructure(
            model, mesh=SimpleNamespace(ep_size=2, tp_size=1, cp_size=1, pp_size=1),
            peft_config={"target_modules": ["0"], "r": 2}, device=torch.device("cpu"),
        )
        model(torch.randn(3, 8)).square().sum().backward()
        self.assertIs(model[0].base_layer.weight, base)
        self.assertFalse(base.requires_grad)
        self.assertIsNone(base.grad)
        for name in model._hp_lora_state.adapter_parameter_fqns:
            self.assertIsNotNone(model.get_parameter(name).grad)

    def test_existing_expert_family_selects_ep_without_a_parent_forward_patch(self) -> None:
        """Canonical packed experts retain their parameters and probability placement."""
        source = GroupedExperts(config=GroupedExpertsConfig(4, 8, 16, num_layers=1))
        source.requires_grad_(False)
        selected = GroupedExperts(module=source, context={"ep_size": 2, "num_layers": 1})
        self.assertIsInstance(selected, EPGroupedExperts)
        self.assertIs(selected.gate_up_proj, source.gate_up_proj)
        self.assertIs(selected.down_proj, source.down_proj)
        self.assertFalse(selected.gate_up_proj.requires_grad)
        self.assertIs(type(selected).forward, GroupedExpertsModule.forward)
        self.assertEqual(selected.config.routing_weight_mode, source.config.routing_weight_mode)
        self.assertEqual(selected.parallel_module_spec().binding_kind, "ep")

    def test_other_model_parallel_axes_still_fail_before_injection(self) -> None:
        """Opening EP must not silently open unimplemented TP, CP or PP."""
        for axis in ("tp_size", "cp_size", "pp_size"):
            model = nn.Sequential(nn.Linear(8, 8))
            mesh = SimpleNamespace(ep_size=2, tp_size=1, cp_size=1, pp_size=1)
            setattr(mesh, axis, 2)
            with self.subTest(axis=axis), self.assertRaisesRegex(ValueError, "TP=CP=PP=1"):
                apply_model_infrastructure(model, mesh=mesh, peft_config={"target_modules": ["0"], "r": 2},
                                           device=torch.device("cpu"))
            self.assertIsInstance(model[0], nn.Linear)
            self.assertTrue(model[0].weight.requires_grad)

    def test_disabled_feature_does_not_inspect_lora_layouts(self) -> None:
        """Existing full-finetune construction stays independent of adapter validation."""
        validate_lora_sharding(nn.Linear(8, 8), object())

    def test_only_adapter_expert_shards_are_rejected(self) -> None:
        """Frozen expert shards remain legal while dense A/B are replicated on EP."""
        model = nn.Sequential(nn.Linear(8, 8))
        state = prepare_lora(model, {"target_modules": ["0"], "r": 2})
        params = {name.removeprefix("0."): {"ep": Replicate()} for name in state.adapter_parameter_fqns}
        params["unrelated_expert.weight"] = {"ep": Shard(0)}
        plan = ShardingPlan(modules={"0": ModuleShardingSpec(params=params)})
        validate_lora_sharding(model, plan)
        params["lora_A.default.weight"] = {"ep": Shard(0)}
        with self.assertRaisesRegex(ValueError, "LoRA inside EP-sharded experts"):
            validate_lora_sharding(model, plan)

    def test_invalid_layout_is_rejected_before_parameters_are_sharded(self) -> None:
        """Prune retired contracts and reject invalid adapters before applying layouts."""
        model = nn.Sequential(nn.Linear(8, 8))
        prepare_lora(model, {"target_modules": ["0"], "r": 2})
        model._hp_pipeline_removed_parameters = frozenset({"0.retired_embedding"})
        plan = ShardingPlan(modules={"0": ModuleShardingSpec(
            params={"retired_embedding": {"ep": Replicate()}, "lora_A.default.weight": {"ep": Shard(0)}},
        )})
        mesh = SimpleNamespace(ep_size=2, tp_size=1, cp_size=1, device_mesh=object(),
                               sequence_parallel=False, loss_parallel=False)
        planner = Mock()
        planner.plan.return_value = plan
        with patch("hyper_parallel.models._transformers.model_builder.apply_sharding_plan") as apply:
            with self.assertRaisesRegex(ValueError, "LoRA inside EP-sharded experts"):
                _plan_and_apply_sharding(model, mesh, planner, True, False)
        self.assertNotIn("retired_embedding", plan.modules["0"].params)
        apply.assert_not_called()
