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
"""Avoid Transformers checkpoint reads before the finalized HF loading stage."""
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers import AutoModelForCausalLM, BertConfig, BertForSequenceClassification, Qwen3MoeConfig

from hyper_parallel.components.modules import CausalLMHead
from hyper_parallel.components.modules.module_family import get_family_build_info
from hyper_parallel.models._transformers import auto_model
from hyper_parallel.models._transformers.auto_model import (
    HyperAutoModelForCausalLM, HyperAutoModelForImageTextToText, HyperAutoModelForSequenceClassification
)
from hyper_parallel.models._transformers.model_builder import _init_model
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from hyper_parallel.models.module_build import build_module_context, prepare_model_components
from hyper_parallel.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeForCausalLM
from hyper_parallel.models.replacement import ModuleReplacementRequest

_TARGET = "hyper_parallel.models._transformers.auto_model"


def _make_check_callbacks(test_case, events, model, failed):
    """Create loader and verifier callbacks bound to one test scenario."""
    def build(*_args, **kwargs):
        test_case.assertNotIn("verify_hf_weights", kwargs)
        events.append("loaded")
        return model

    def check(actual, source, output, *, phase):
        test_case.assertIs(actual, model)
        test_case.assertEqual(events, ["loaded"])
        test_case.assertEqual((source, output, phase),
                              ("/weights", "/report", "after_load_before_first_forward"))
        events.append("checked")
        if failed:
            raise RuntimeError("weight mismatch")

    return build, check


class TestDeferredPretrained(unittest.TestCase):
    """Construct unquantized models from config for both finalized HF loaders."""

    def test_from_config_selects_standard_parent_or_registered_subclass(self) -> None:
        """Use the standard parent for HF and the native initializer for registered subclasses."""
        with self.subTest(path="hf"):
            config = object()
            model = object()
            with patch.object(AutoModelForCausalLM, "from_config", return_value=model) as parent:
                result = HyperAutoModelForCausalLM._from_config_parent_class(config, trust_remote_code=True)
            self.assertIs(result, model)
            parent.assert_called_once_with(config, trust_remote_code=True)
        with self.subTest(path="registered"):
            self._check_registered_constructor()

    def test_removed_activation_swap_option_is_rejected(self):
        """The standalone activation-swap option must not pass through generic kwargs."""
        with self.assertRaisesRegex(ValueError, "activation_swap has been removed"):
            HyperAutoModelForImageTextToText._build_model(
                None, is_hf_model=False, hf_config=None, mesh=None, sharding_planner=None,
                fsdp2_manager=None, peft_config=None, torch_dtype=torch.float32,
                attn_implementation="eager", validate_placement=False, load_base_model=False,
                activation_swap="attention",
            )

    def test_loader_selects_initial_construction_and_preserves_final_load(self):
        """Feature: automatic deferred HF loading.

        Description: Exercise HF, custom and generated models with DCP and legacy loaders.
        Expectation: Both loaders construct on meta without a checkpoint path and load after sharding.
        """
        for loader in ("dcp", "legacy"):
            for is_hf_model in (True, False):
                with self.subTest(loader=loader, is_hf_model=is_hf_model):
                    model = torch.nn.Linear(2, 2)
                    with patch.dict(os.environ, {"HYPER_PARALLEL_HF_LOADER": loader}), \
                            patch(_TARGET + "._init_model", return_value=(None, model)) as initialize, \
                            patch(_TARGET + ".apply_model_infrastructure", return_value=model) as infrastructure, \
                            patch(_TARGET + "._current_device", return_value=torch.device("cpu")), \
                            patch("torch.distributed.is_initialized", return_value=False):
                        HyperAutoModelForImageTextToText._build_model(
                            "/weights", is_hf_model=is_hf_model, hf_config=None, mesh=None,
                            sharding_planner=None, fsdp2_manager=None, peft_config=None,
                            torch_dtype=torch.float32, attn_implementation="eager", validate_placement=False,
                            load_base_model=True, local_files_only=True, ignore_mismatched_sizes=True)
                    self.assertEqual(initialize.call_args.args[1], None)
                    self.assertEqual("local_files_only" in initialize.call_args.kwargs, False)
                    self.assertNotIn("ignore_mismatched_sizes", initialize.call_args.kwargs)
                    self.assertEqual(infrastructure.call_args.kwargs["pretrained_path"], "/weights")
                    self.assertEqual(infrastructure.call_args.kwargs["is_meta_device"], True)
                    self.assertTrue(infrastructure.call_args.kwargs["load_base_model"])
                    self.assertNotIn("init_from_config", initialize.call_args.kwargs)

    def test_from_config_does_not_enable_checkpoint_loading(self):
        """Feature: random initialization remains independent of HF loader selection.

        Description: Build without base weights while the DCP loader is selected.
        Expectation: No checkpoint path is passed and final loading stays disabled.
        """
        model = torch.nn.Linear(2, 2)
        with patch.dict(os.environ, {"HYPER_PARALLEL_HF_LOADER": "dcp"}), \
                patch(_TARGET + "._init_model", return_value=(None, model)) as initialize, \
                patch(_TARGET + ".apply_model_infrastructure", return_value=model) as infrastructure, \
                patch(_TARGET + "._current_device", return_value=torch.device("cpu")):
            HyperAutoModelForImageTextToText._build_model(
                None, is_hf_model=False, hf_config=None, mesh=None, sharding_planner=None,
                fsdp2_manager=None, peft_config=None, torch_dtype=torch.float32,
                attn_implementation="eager", validate_placement=False, load_base_model=False)
        self.assertIsNone(initialize.call_args.args[1])
        self.assertFalse(infrastructure.call_args.kwargs["load_base_model"])

    def test_quantized_dcp_fails_before_initial_construction(self):
        """Feature: unsupported quantized DCP initialization.

        Description: Request quantized construction with DCP selected.
        Expectation: Fail explicitly before creating a partially initialized model.
        """
        with patch.dict(os.environ, {"HYPER_PARALLEL_HF_LOADER": "dcp"}), \
                patch(_TARGET + "._init_model") as initialize:
            with self.assertRaisesRegex(ValueError, "quantized initialization"):
                HyperAutoModelForImageTextToText._build_model(
                    "/weights", is_hf_model=True, hf_config=None, mesh=None, sharding_planner=None,
                    fsdp2_manager=None, peft_config=None, torch_dtype=torch.float32,
                    attn_implementation="eager", validate_placement=False, load_base_model=True,
                    quantization_config=object())
        initialize.assert_not_called()

    def test_legacy_quantized_construction_retains_transformers_loading(self):
        """Feature: Transformers-owned quantized initialization.

        Description: Build a quantized HF model using the legacy path.
        Expectation: Transformers receives the checkpoint and non-meta construction is preserved.
        """
        model = torch.nn.Linear(2, 2)
        quantization = object()
        with patch.dict(os.environ, {"HYPER_PARALLEL_HF_LOADER": "legacy"}), \
                patch(_TARGET + "._init_model", return_value=(None, model)) as initialize, \
                patch(_TARGET + ".apply_model_infrastructure", return_value=model) as infrastructure, \
                patch(_TARGET + "._current_device", return_value=torch.device("cpu")):
            HyperAutoModelForImageTextToText._build_model(
                "/weights", is_hf_model=True, hf_config=None, mesh=None, sharding_planner=None,
                fsdp2_manager=None, peft_config=None, torch_dtype=torch.float32,
                attn_implementation="eager", validate_placement=False, load_base_model=True,
                quantization_config=quantization)
        self.assertEqual(initialize.call_args.args[1], "/weights")
        self.assertIs(initialize.call_args.kwargs["quantization_config"], quantization)
        self.assertFalse(infrastructure.call_args.kwargs["is_meta_device"])

    def test_real_single_rank_model_loads_exact_weights_without_transformers_preload(self):
        """Feature: finalized single-rank pretrained loading.

        Description: Load a tiny local BERT through the actual build and checkpoint pipeline.
        Expectation: Both loaders reproduce all source tensors without Transformers weight reads.
        """
        config = BertConfig(vocab_size=16, hidden_size=8, num_hidden_layers=1,
                            num_attention_heads=2, intermediate_size=16)
        source = BertForSequenceClassification(config)
        with tempfile.TemporaryDirectory() as directory:
            source.save_pretrained(directory)
            for loader in ("legacy", "dcp"):
                with self.subTest(loader=loader):
                    with patch.dict(os.environ, {"HYPER_PARALLEL_HF_LOADER": loader}), \
                            patch("transformers.core_model_loading._materialize_copy",
                                  side_effect=AssertionError("Unexpected Transformers weight read")), \
                            patch(_TARGET + "._current_device", return_value=torch.device("cpu")):
                        model = HyperAutoModelForSequenceClassification._build_model(
                            directory, is_hf_model=True, hf_config=config, mesh=None,
                            sharding_planner=None, fsdp2_manager=None, peft_config=None,
                            torch_dtype=torch.float32, attn_implementation="eager", validate_placement=False,
                            load_base_model=True, local_files_only=True, ignore_mismatched_sizes=True)
                    self.assertEqual(model._hp_checkpoint_load_report.missing_keys, ())
                    for name, expected in source.state_dict().items():
                        torch.testing.assert_close(model.state_dict()[name], expected, rtol=0, atol=0)

    def test_public_pretrained_checks_finalized_model_and_propagates_failure(self):
        """Feature: generic weight checking.

        Description: Request verification through the public loader for two model families.
        Expectation: Only the finalized model is checked and failures prevent returning it.
        """
        for auto_class in (HyperAutoModelForImageTextToText, HyperAutoModelForSequenceClassification):
            for enabled, failed in ((False, False), (True, False), (True, True)):
                with self.subTest(auto_class=auto_class, enabled=enabled, failed=failed):
                    events = []
                    model = torch.nn.Linear(2, 2)
                    build_callback, check_callback = _make_check_callbacks(self, events, model, failed)

                    with patch(_TARGET + ".instantiate_infrastructure", return_value=(None, None)), \
                            patch(_TARGET + "._current_device", return_value=torch.device("cpu")), \
                            patch(_TARGET + ".get_hf_config", return_value=BertConfig()), \
                            patch(_TARGET + ".get_is_hf_model", return_value=True), \
                            patch.object(auto_class, "_build_model", side_effect=build_callback), \
                            patch(_TARGET + ".check_hf_weights", side_effect=check_callback) as verifier:
                        options = {"distributed_setup": SimpleNamespace(mesh_context=None),
                                   "verify_hf_weights": "/report" if enabled else None}
                        if failed:
                            with self.assertRaisesRegex(RuntimeError, "weight mismatch"):
                                auto_class.from_pretrained("/weights", **options)
                        else:
                            self.assertIs(auto_class.from_pretrained("/weights", **options), model)
                        self.assertEqual(verifier.call_count, int(enabled))

    def test_public_pretrained_rejects_check_without_loading(self):
        """Feature: weight-check preconditions.

        Description: Disable loading while requesting weight verification.
        Expectation: Fail before constructing model infrastructure.
        """
        with patch(_TARGET + ".instantiate_infrastructure") as infrastructure:
            with self.assertRaisesRegex(ValueError, "load_base_model=True"):
                HyperAutoModelForSequenceClassification.from_pretrained(
                    "/weights", load_base_model=False, verify_hf_weights="/report")
        infrastructure.assert_not_called()

    def _check_registered_constructor(self) -> None:
        """Resolve HF dtype and attention options through the native subclass constructor."""
        config = Qwen3MoeConfig(
            hidden_size=16,
            intermediate_size=32,
            moe_intermediate_size=8,
            num_experts=4,
            num_experts_per_tok=2,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=32,
        )
        config.architectures = ["Qwen3MoeForCausalLM"]
        with patch(
            "hyper_parallel.models._transformers.model_builder._resolve_custom_model_cls",
            return_value=Qwen3MoeForCausalLM,
        ):
            custom, model = _init_model(object, None, config, "eager", torch.float32, False, trust_remote_code=True)
        self.assertTrue(custom)
        self.assertIsInstance(model, Qwen3MoeForCausalLM)
        self.assertTrue(model.lm_head.supports_chunked_cross_entropy)
        self.assertEqual(model.config._attn_implementation, "eager")
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in model.parameters()))
        output = model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=False)
        self.assertEqual(tuple(output.logits.shape), (1, 3, 32))

    def test_dit_facades_preserve_selected_spec_and_provider_only_behavior(self) -> None:
        """Both DiT entry points apply spec families; a provider without a model type keeps its source tree."""
        spec = ModelAdapterSpec("FixtureDiT", "fixture_dit", replacements=_dit_replacements)
        setup = SimpleNamespace(mesh_context=SimpleNamespace())
        for entry in ("from_config", "from_pretrained"):
            for identity in (None, "fixture_dit"):
                with self.subTest(entry=entry, identity=identity), \
                        patch.object(auto_model, "_current_device", return_value=torch.device("cpu")), \
                        patch.object(auto_model, "instantiate_infrastructure", return_value=(None, None)), \
                        patch.object(auto_model, "get_model_adapter", return_value=spec), \
                        patch.object(auto_model, "apply_model_infrastructure", side_effect=_prepare_dit):
                    argument = {} if entry == "from_config" else "unused-local-fixture"
                    model = getattr(auto_model.HyperAutoModelForDiT, entry)(
                        argument, model_provider=_DiTProvider, model_type=identity, distributed_setup=setup,
                    )
                    self.assertEqual(get_family_build_info(model.lm_head) is not None, identity is not None)


class _DiTProvider:
    """Exercise the real generic facade without an optional Diffusers installation."""

    @staticmethod
    def build_model(config: dict) -> nn.Module:
        """Return a source tree whose config has no HF model identity."""
        model = nn.Module()
        model.config = config
        model.lm_head = nn.Linear(8, 16, bias=False)
        return model

    @staticmethod
    def resolve_pretrained(*_args: object, **_kwargs: object) -> tuple[dict, None]:
        """Select the no-checkpoint construction branch without model downloads."""
        return {}, None


def _dit_replacements() -> tuple[ModuleReplacementRequest, ...]:
    """Declare a real public family for a source module in the generic-provider fixture."""
    return (ModuleReplacementRequest(match=("lm_head",), target=CausalLMHead),)


def _prepare_dit(model: nn.Module, **_kwargs: object) -> nn.Module:
    """Execute real family preparation where the facade would apply distributed infrastructure."""
    context = getattr(model, "_hp_module_build_context", build_module_context())
    return prepare_model_components(model, context)[0]
