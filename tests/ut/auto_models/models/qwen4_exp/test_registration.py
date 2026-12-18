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
"""Check discovery without importing the optional Transformers modeling implementation."""

import unittest
from importlib.resources import files
from types import SimpleNamespace

from hyper_parallel.models.module_build import resolve_effective_model_spec
from hyper_parallel.models.qwen4_exp.qwen4_exp_spec import MODEL_SPEC
from hyper_parallel.models.registry import family_dir_for_model_type, get_model_adapter
from hyper_parallel.tools.model_integration.manifest import load_manifest


class TestRegistration(unittest.TestCase):
    """Keep the multimodal and text-only families independently addressable."""

    def test_registration(self) -> None:
        """Feature: Qwen4 Exp aliases.
        Description: Resolve HF names and both configuration types in the same process.
        Expectation: The old text-only family retains its registration and directory.
        """
        text = get_model_adapter("Qwen4ExpForCausalLM")
        self.assertIs(get_model_adapter("qwen4_exp"), MODEL_SPEC)
        self.assertIs(get_model_adapter("Qwen4ExpForConditionalGeneration"), MODEL_SPEC)
        self.assertEqual(family_dir_for_model_type(MODEL_SPEC.model_type), "qwen4_exp")
        self.assertIs(get_model_adapter("qwen4_exp_text"), text)
        self.assertEqual(text.model_type, "qwen4_exp_text")
        self.assertEqual(family_dir_for_model_type(text.model_type), "qwen3_8_flash_next")
        for spec in (text, MODEL_SPEC):
            config = SimpleNamespace(model_type=spec.model_type, architectures=[spec.architecture])
            self.assertIs(resolve_effective_model_spec(config), spec)

    def test_validation_recipe(self) -> None:
        """Feature: Model-local validation.
        Description: Resolve the manifest independently of the repository working directory.
        Expectation: The reference config and Trainer recipe are present next to the manifest.
        """
        model_dir = files("hyper_parallel.models.qwen4_exp")
        validation_dir = model_dir / "validation"
        manifest = load_manifest(validation_dir / "validation.yaml")
        self.assertIs(get_model_adapter(manifest.family), MODEL_SPEC)
        self.assertEqual(manifest.reference_path, validation_dir / "config_precision.json")
        self.assertEqual(manifest.launcher_config_path, model_dir / "recipe" / "qwen4_exp.yaml")
        self.assertTrue(manifest.reference_path.is_file())
        self.assertTrue(manifest.launcher_config_path.is_file())
