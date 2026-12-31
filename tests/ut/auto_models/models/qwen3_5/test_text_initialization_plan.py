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
"""Check the initialization boundary between HP and HF Qwen3.5 text implementations."""

import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM

from hyper_parallel.components.modules import initialization as init_rules
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsModule
from hyper_parallel.models._transformers.model_builder import apply_model_infrastructure
from hyper_parallel.models.module_build import resolve_effective_model_spec
from hyper_parallel.models.registry import _resolve_custom_model_cls
from tests.common.qwen35_initialization import poison_storage, text_config


class TestTextInitializationPlan(unittest.TestCase):
    """Check the actual text models sharing each registered architecture."""

    def test_native_and_hf_owners(self):
        """Feature: Qwen3.5 text initialization.
        Description: Materialize HP dense and MoE and check the HF opt-out for the same configs.
        Expectation: No preliminary reset, every target covered, FC2 unscaled and decay bounded.
        """
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(117)
        for moe, hf in ((False, Qwen3_5ForCausalLM), (True, Qwen3_5MoeForCausalLM)):
            with self.subTest(moe=moe):
                config = text_config(moe)
                spec = resolve_effective_model_spec(config)
                factory = _resolve_custom_model_cls(config.architectures[0])
                with torch.device("meta"):
                    # HF mutates its config while selecting an expert backend.
                    self.assertIsNone(spec.initialization(hf(text_config(moe))))
                    model = factory(config)
                with poison_storage(), patch.object(model, "initialize_weights") as native, \
                        patch.object(GroupedExpertsModule, "reset_parameters") as reset:
                    model = apply_model_infrastructure(model, is_meta_device=True, device=torch.device("cpu"))
                native.assert_not_called()
                reset.assert_not_called()
                rules = {k: r.rule for r in vars(model)["_hp_initialization_report"] for k in r.names}
                self.assertEqual(set(rules), set(model.state_dict()))
                for name, value in model.named_parameters():
                    self.assertTrue(torch.isfinite(value).all(), name)
                decay = init_rules.uniform(a=0.01, b=16, take_log=True)
                self.assertEqual(rules["model.layers.0.linear_attn.A_log"], decay)
                self.assertEqual(rules["model.layers.0.linear_attn.conv1d.weight"], init_rules.normal(std=0.017))
                self.assertEqual(rules["model.norm.weight"], init_rules.zeros())
                # Dense stores the direct scale. MoE stores its offset from one.
                for name in ("q_norm", "k_norm"):
                    path = f"model.layers.1.self_attn.{name}.weight"
                    expected = 0 if moe else 1
                    self.assertEqual(rules[path], init_rules.constant(value=expected))
                    self.assertTrue(model.get_parameter(path).eq(expected).all())
                if moe:
                    for layer in model.model.layers:
                        for value in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj):
                            self.assertAlmostEqual(value.detach().std().item(), 0.017, delta=0.001)
                    self.assertEqual(rules["model.layers.1.mlp.experts.down_proj"], init_rules.normal(std=0.017))
                saved = {name: value.clone() for name, value in model.state_dict().items()}
                rng = torch.get_rng_state()
                model.initialize_weights()
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                torch.testing.assert_close(model.state_dict(), saved, rtol=0, atol=0)
