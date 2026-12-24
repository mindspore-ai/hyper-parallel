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
"""Check random initialization independently of checkpoint conversion and forward parity."""

import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM

from hyper_parallel.components.modules import GatedDeltaNet, GroupedExperts, OffsetRMSNorm
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsModule
from hyper_parallel.models._transformers import model_builder
from hyper_parallel.models.module_build import attach_build_context, resolve_effective_model_spec
from hyper_parallel.models.qwen3_5.components.initialization import hf_initialization_context
from hyper_parallel.models.registry import _resolve_custom_model_cls
from hyper_parallel.models.replacement import ModuleReplacementRequest
from tests.common.qwen35_initialization import poison_storage, text_config


def _replace(model, *, meta=True, cp_size=1, **kwargs):
    requests = [
        ModuleReplacementRequest(match=("*.linear_attn",), target=GatedDeltaNet, kwargs={"ulysses_degree": None}),
        ModuleReplacementRequest(match=("model.norm", "*.input_layernorm"), target=OffsetRMSNorm),
    ]
    if isinstance(model, Qwen3_5MoeForCausalLM):
        requests.append(ModuleReplacementRequest(match=("*.mlp.experts",), target=GroupedExperts))
    attach_build_context(model, {"module_replacement_requests": requests, "config": model.config,
                                 "cp_size": cp_size, "model_spec": resolve_effective_model_spec(model.config)})
    return model_builder.apply_model_infrastructure(
        model, is_meta_device=meta, is_hf_model=True, device=torch.device("cpu"), **kwargs,
    )


class TestQwen35Initialization(unittest.TestCase):
    """Use real model owners and poison only freshly allocated parameters."""

    def setUp(self) -> None:
        """Make draws reproducible and mark newly allocated storage."""
        super().setUp()
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(117)
        sentinel = poison_storage()
        sentinel.start()
        self.addCleanup(sentinel.stop)

    def _check_common(self, model):
        for name, param in model.named_parameters():
            self.assertTrue(torch.isfinite(param).all(), name)
        gdn = model.model.layers[0].linear_attn
        for weight in (model.model.norm.weight, model.model.layers[0].input_layernorm.weight):
            torch.testing.assert_close(weight, torch.zeros_like(weight))
        torch.testing.assert_close(gdn.dt_bias, torch.ones_like(gdn.dt_bias))
        torch.testing.assert_close(gdn.norm.weight, torch.ones_like(gdn.norm.weight))
        self.assertAlmostEqual(gdn.in_proj_qkv.weight.detach().std().item(), 0.017, delta=0.001)
        self.assertAlmostEqual(gdn.conv1d.weight.detach().std().item(), 0.017, delta=0.003)

    def test_native_post_init_and_meta(self) -> None:
        """Feature: Qwen3.5 parameter initialization.
        Description: Check both direct construction and fresh storage, including the two norm representations.
        Expectation: GDN follows the model distribution, offset weights are zero and direct scales are one.
        """
        resolve_effective_model_spec(text_config())
        factory = _resolve_custom_model_cls("Qwen3_5ForCausalLM")
        self.assertIsNotNone(factory)
        for meta in (False, True):
            with self.subTest(meta=meta):
                with torch.device("meta" if meta else "cpu"):
                    model = factory(text_config())
                if meta:
                    model = model_builder.apply_model_infrastructure(model, is_meta_device=True,
                                                                     device=torch.device("cpu"))
                self._check_common(model)
                attention = model.model.layers[1].self_attn
                for norm in (attention.q_norm, attention.k_norm):
                    torch.testing.assert_close(norm.weight, torch.ones_like(norm.weight))
                gdn = model.model.layers[0].linear_attn
                torch.manual_seed(35)
                initialize = model.model._init_weights
                initialize(gdn)
                torch.manual_seed(35)
                expected = torch.empty(4).uniform_(0.01, 16).log_()
                torch.testing.assert_close(gdn.A_log, expected, rtol=0, atol=0)
                # A loaded decay vector must also skip the random draw for its replacement.
                state = torch.get_rng_state()
                with patch.object(gdn.A_log, "_is_hf_initialized", True, create=True):
                    initialize(gdn)
                self.assertTrue(torch.equal(state, torch.get_rng_state()))
                torch.testing.assert_close(gdn.A_log, expected, rtol=0, atol=0)

    def test_replaced_hf_owners(self) -> None:
        """Feature: Qwen3.5 parameter initialization.
        Description: The installed HF policy owns decay, offset, routing and both expert projections.
        Expectation: The decay draw matches stock HF and both MoE projections use the configured deviation.
        """
        for moe in (True, False):
            factory = Qwen3_5MoeForCausalLM if moe else Qwen3_5ForCausalLM
            for cp_size in (1, 2):
                with self.subTest(moe=moe, cp=cp_size):
                    with torch.device("meta"):
                        model = factory(text_config(moe))
                    with patch.object(GroupedExpertsModule, "reset_parameters") as expert_reset:
                        model = _replace(model, cp_size=cp_size)
                    expert_reset.assert_not_called()
                    self._check_common(model)
                    layer = model.model.layers[0]
                    self.assertEqual(type(layer.linear_attn).__name__.startswith("CP"), cp_size == 2)
                    self.assertNotIn("_init_weights", vars(model.model))
                    if moe:
                        for proj in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj):
                            self.assertAlmostEqual(proj.detach().std().item(), 0.017, delta=0.001)
                    reference = factory(text_config(moe))
                    torch.manual_seed(35)
                    reference.model._init_weights(reference.model.layers[0].linear_attn)
                    with hf_initialization_context(model):
                        torch.manual_seed(35)
                        model.model._init_weights(layer.linear_attn)
                    torch.testing.assert_close(layer.linear_attn.A_log, reference.model.layers[0].linear_attn.A_log,
                                               atol=0, rtol=0)

    def test_custom_owner_keeps_expert_defaults(self) -> None:
        """Feature: Expert replacement with a nonstandard text initializer.
        Description: A custom policy handles ordinary leaves but does not recognize HP experts.
        Expectation: Each expert projection still receives the family default.
        """
        with torch.device("meta"):
            model = Qwen3_5MoeForCausalLM(text_config(True))
        owner = model.model
        # A wrapper changes method identity even when it delegates to HF. The
        # adapter cannot assume this custom owner handles a replacement type.
        with patch.object(owner, "_init_weights", wraps=owner._init_weights):
            model = _replace(model)
        for layer in model.model.layers:
            experts = layer.mlp.experts
            for weight in (experts.gate_up_proj, experts.down_proj):
                self.assertTrue(torch.isfinite(weight).all())

    def test_fsdp_preserves_parent_owned_router_and_restores_methods(self) -> None:
        """Feature: Qwen3.5 parameter initialization.
        Description: Simulate the dynamic subclass without requiring distributed setup.
        Expectation: Router weights are finite and the dynamic type keeps its own identity after initialization.
        """
        with torch.device("meta"):
            model = Qwen3_5MoeForCausalLM(text_config(True))

        def _wrap(source: torch.nn.Module, *_args: object) -> torch.nn.Module:
            source.__class__ = type("WrappedQwen", (type(source),), {"__module__": __name__})
            return source

        with patch.object(model_builder, "_apply_fsdp2_with_external", _wrap):
            model = _replace(model, fsdp2_manager=object())
        self.assertTrue(torch.isfinite(model.model.layers[0].mlp.gate.weight).all())
        if hasattr(model, "is_custom_code"):
            self.assertTrue(model.is_custom_code())
        for owner in (model, model.model):
            self.assertNotIn("is_custom_code", vars(owner))
            self.assertNotIn("_init_weights", vars(owner))

    def test_adapters_restore_methods_on_failure(self) -> None:
        """Feature: Qwen3.5 parameter initialization.
        Description: Context teardown restores instance methods even if a model initializer fails.
        Expectation: Original instance and class methods are visible after the exception.
        """
        model = Qwen3_5MoeForCausalLM(text_config(True))
        native = model.model._init_weights
        model.model._init_weights = native
        with self.assertRaisesRegex(RuntimeError, "failed init"):
            with model_builder._preserve_initialization_identity(model), hf_initialization_context(model):
                self.assertIsNot(model.model._init_weights, native)
                raise RuntimeError("failed init")
        self.assertIs(model.model._init_weights, native)
        self.assertNotIn("_init_weights", vars(model))
        self.assertNotIn("is_custom_code", vars(model))

    def test_loaded_parameters_and_guards(self) -> None:
        """Feature: Qwen3.5 parameter initialization.
        Description: Conversion and special initialization both preserve guarded values.
        Expectation: The stored offset, bias and decay values are unchanged.
        """
        model = Qwen3_5ForCausalLM(text_config())
        gdn = model.model.layers[0].linear_attn
        with torch.no_grad():
            for param in (gdn.A_log, gdn.dt_bias, model.model.norm.weight):
                param.fill_(0.43)
                param._is_hf_initialized = True
        model = _replace(model, meta=False)
        block = model.model.layers[0].linear_attn
        with hf_initialization_context(model):
            model.model._init_weights(block)
            model.model._init_weights(model.model.norm)
        for param in (block.A_log, block.dt_bias, model.model.norm.weight):
            torch.testing.assert_close(param, torch.full_like(param, 0.43), atol=0, rtol=0)
