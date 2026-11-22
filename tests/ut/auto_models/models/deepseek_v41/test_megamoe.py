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
"""CPU contracts for the adapter over the upstream MegaMoe parameter API."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4Experts

from hyper_parallel.components.checkpoint.weight_conversion import revert_weight_conversion
from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_mega_grouped_experts import EPMegaGroupedExperts
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.models.replacement import (
    apply_module_replacements, compile_module_replacements,
)
from hyper_parallel.trainer.config.parser import parse_training_args
from hyper_parallel.trainer.config.trainer import TrainerConfig

from hyper_parallel.models.deepseek_v41.components.modality_moe import (
    deepseek_v41_megamoe_compute_fn, deepseek_v41_ep_compute_fn,
)
from hyper_parallel.models.deepseek_v41.components import modality_moe as ep_adapter
from hyper_parallel.trainer.config import entries_to_module_replacements


# Packaged CPU tests do not include repository-only training examples.
_RECIPE_YAML = """
model:
  _target_: torch.nn.Identity
model_init_dtype: float32
optimizer:
  _target_: hyper_parallel.components.optim.Muon
  fp32_main_params: true
fsdp_config:
  mix_precision:
    param_dtype: bfloat16
    reduce_dtype: float32
    cast_forward_inputs: false
plan_overrides:
  - match: model.layers.*.mlp.experts
    replace:
      kind: module
      source_type: transformers.models.deepseek_v4.modeling_deepseek_v4.DeepseekV4Experts
      implementation:
        _target_: hyper_parallel.models.deepseek_v41.adapter.distributed.megamoe.DeepseekV41MegaMoeExperts
        dispatch_mode: push
  - match: [model.layers.*.attn_hc, model.layers.*.ffn_hc]
    replace:
      kind: module
      source_type: hyper_parallel.components.modules.mhc.PipelinedMhcModule
      implementation:
        _target_: hyper_parallel.models.deepseek_v41.adapter.distributed.mega_mhc.DeepseekV41HyperMegaMhc
  - match: model.layers.*.mlp.gate
    replace:
      kind: module
      source_type: hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.DeepseekV41TopKRouter
      implementation:
        _target_: hyper_parallel.models.deepseek_v41.adapter.distributed.mega_gate.DeepseekV41MegaGate
  - match: model.layers.*.engram
    replace:
      kind: module
      source_type: hyper_parallel.components.modules.engram.EngramModule
      implementation:
        _target_: hyper_parallel.components.modules.engram.engram_family.Engram
  - match: model.layers.*.self_attn
    replace:
      kind: module
      source_type: >-
        hyper_parallel.components.modules.attention.compressed_sparse_attention2.CompressedSparseAttention2Module
      implementation:
        _target_: hyper_parallel.components.modules.CompressedSparseAttention2
  - match: model.layers.*.mlp.forward
    region_dispatch: false
    replace:
      kind: method
      implementation:
        _target_: >-
          hyper_parallel.models.deepseek_v41.adapter.distributed.moe_engram_expert_parallel.deepseek_v41_megamoe_compute_fn
"""
_VISION_OVERRIDE_YAML = """
  - match: model.vision.blocks.*.attn
    replace:
      kind: module
      source_type: hyper_parallel.models.deepseek_v41.vision.DeepseekV41VisionAttention
      implementation:
        _target_: hyper_parallel.models.deepseek_v41.adapter.distributed.encoder_parallel.replace_vision_attention
"""


def _parse_recipe(multimodal: bool) -> TrainerConfig:
    """Resolve the installed package's text/VLM replacement and precision contract."""
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'train.yaml'
        path.write_text(_RECIPE_YAML + (_VISION_OVERRIDE_YAML if multimodal else ''), encoding='utf-8')
        return parse_training_args([str(path)])


class TestDeepseekV41MegaMoe(unittest.TestCase):
    """Exercise target replacement, dynamic token execution and Trainer ownership."""

    # White-box assertions verify executor ownership and parameter lifetimes.
    # pylint: disable=protected-access

    def test_direct_family_and_same_layout_adoption(self) -> None:
        """Use canonical EOI state and the upstream Mega family without another packing implementation."""
        config = GroupedExpertsConfig(4, 8, 16, num_layers=2, top_k=2, routing_weight_mode="output",
                                      activation_dtype="float32", swiglu_limit=10.0)
        source = GroupedExperts(config=config, megakernel=True, context={"ep_size": 2})
        self.assertEqual(source.gate_up_proj.shape, (4, 32, 8))
        self.assertEqual(source.down_proj.shape, (4, 8, 16))
        self.assertEqual(get_family_build_info(source).resolved.family.name, "routed_grouped_experts")
        rng = torch.get_rng_state().clone()
        adopted = GroupedExperts(module=source, megakernel=True, context={"ep_size": 2})
        self.assertIs(adopted.gate_up_proj, source.gate_up_proj)
        self.assertIs(adopted.down_proj, source.down_proj)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        self.assertNotIn("_executor", dict(adopted.named_children()))
        restored = GroupedExperts(config=config, megakernel=True, context={"ep_size": 2})
        restored.load_state_dict(source.state_dict(), strict=True)
        for name, value in source.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
        for mode in ("before_fc2", "output"):
            supported = GroupedExpertsConfig(4, 8, 16, num_layers=2, top_k=2,
                                              routing_weight_mode=mode, swiglu_limit=10.0)
            member = GroupedExperts(config=supported, megakernel=True, context={"ep_size": 2})
            self.assertIsInstance(member, EPMegaGroupedExperts)
            self.assertEqual(member.config.routing_weight_mode, mode)

    def test_declared_replacements_preserve_base_modules_and_precision(self) -> None:
        """Resolve text/VLM YAML fixtures with paired expert and compute targets."""
        for multimodal in (False, True):
            with self.subTest(multimodal=multimodal):
                mega = _parse_recipe(multimodal)
                replacements = entries_to_module_replacements(mega.plan_overrides)
                matches = {match for rule in replacements for match in rule.match}
                expected = {'model.layers.*.mlp.experts', 'model.layers.*.attn_hc', 'model.layers.*.ffn_hc',
                            'model.layers.*.mlp.gate', 'model.layers.*.engram', 'model.layers.*.self_attn'}
                if multimodal:
                    expected.add('model.vision.blocks.*.attn')
                self.assertEqual(matches, expected)
                experts = [entry for entry in mega.plan_overrides
                           if entry.replace is not None and entry.replace.kind == "module"
                           and entry.replace.implementation.callable is GroupedExperts]
                self.assertEqual(len(experts), 1)
                self.assertEqual(experts[0].replace.implementation.dispatch_mode, 'push')
                compute = [entry for entry in mega.plan_overrides
                           if entry.replace is not None and entry.replace.kind == "method"
                           and entry.replace.implementation.callable is deepseek_v41_megamoe_compute_fn]
                self.assertEqual(len(compute), 1)
                self.assertEqual(compute[0].match, 'model.layers.*.mlp.forward')
                self.assertIsNone(compute[0].when)
                self.assertEqual(mega.model_init_dtype, 'float32')
                self.assertEqual(mega.fsdp_config.mix_precision.param_dtype, 'bfloat16')
                self.assertEqual(mega.fsdp_config.mix_precision.reduce_dtype, 'float32')
                self.assertFalse(mega.fsdp_config.mix_precision.cast_forward_inputs)
                self.assertTrue(mega.optimizer.fp32_main_params)

    def test_disabled_ep_retains_native_dispatch_and_router(self) -> None:
        """The original compute target retains the existing EP helpers."""
        experts = SimpleNamespace(_apply_gate=object(), limit=10.0)
        module = SimpleNamespace(is_hash=False, gate=Mock(), experts=experts,
                                 shared_experts=lambda value: value + 1,
                                 forward=lambda hidden_states, input_ids=None: hidden_states)
        mesh = Mock()
        mesh.get_group.return_value = "ep-group"
        mesh.__getitem__ = Mock(return_value=SimpleNamespace(size=lambda: 2))
        values = torch.randn(3, 4)
        with (patch.object(ep_adapter, "bind_local_expert_forward") as bind,
              patch.object(ep_adapter, "ep_routed_forward",
                    return_value=values * 2) as route):
            compute = deepseek_v41_ep_compute_fn(module=module, mesh=None, tp_mesh=None,
                                                 cp_mesh=None, ep_mesh=mesh)
            result = compute(module, values)
            torch.testing.assert_close(result, values * 3 + 1)
            bind.assert_called_once_with(module, 2, use_grouped_gemm=False, apply_gate=experts._apply_gate)
            self.assertEqual(route.call_args.kwargs["ep_group"], "ep-group")

    def test_declarative_config_and_checkpoint_roundtrip(self) -> None:
        """Resolve both fixtures through the actual YAML Target replacement executor."""
        for multimodal in (False, True):
            with self.subTest(multimodal=multimodal):
                config = _parse_recipe(multimodal)
                self.assertNotIn('megamoe', config.to_dict())
                entry = next(entry for entry in config.plan_overrides
                             if entry.replace is not None and entry.replace.kind == "module"
                             and entry.replace.implementation.callable is GroupedExperts)
                rules = entries_to_module_replacements([entry])
                model = nn.Module()
                model.config = DeepseekV4Config.from_dict({
                    'hidden_size': 32, 'moe_intermediate_size': 16,
                    'num_local_experts': 4, 'num_experts_per_tok': 2, 'swiglu_limit': 10.,
                })
                model.model = nn.Module()
                model.model.layers = nn.ModuleList([nn.Module()])
                model.model.layers[0].mlp = nn.Module()
                model.model.layers[0].mlp.experts = DeepseekV4Experts(model.config)
                for parameter in model.parameters():
                    nn.init.normal_(parameter, std=0.02)
                original = {key: value.clone() for key, value in model.state_dict().items()}
                conversions = []
                apply_module_replacements(model, compile_module_replacements(model, rules),
                                          weights_mapping=conversions,
                                          context={"ep_size": 2, "num_layers": model.config.num_hidden_layers})
                self.assertIsInstance(model.model.layers[0].mlp.experts, EPMegaGroupedExperts)
                model._weight_conversions = conversions
                restored = revert_weight_conversion(model, dict(model.state_dict()))
                for name, value in original.items():
                    torch.testing.assert_close(restored[name], value, rtol=0, atol=0)
                with self.assertRaisesRegex(RuntimeError, 'bind_parallel'):
                    EPMegaGroupedExperts.prepare_runtime_group([model.model.layers[0].mlp.experts])
