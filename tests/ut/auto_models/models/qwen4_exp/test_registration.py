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

import sys
import unittest
from importlib.resources import files
from types import SimpleNamespace
from unittest.mock import patch

from hyper_parallel.models import registry
from hyper_parallel.models.module_build import resolve_effective_model_spec
from hyper_parallel.models.qwen4_exp.qwen4_exp_spec import MODEL_SPEC
from hyper_parallel.models.registry import family_dir_for_model_type, get_model_adapter


class TestRegistration(unittest.TestCase):
    """Resolve both HF heads through one model family."""

    def test_registration(self) -> None:
        """Feature: Qwen4 Exp aliases.
        Description: Resolve HF names and both configuration types in the same process.
        Expectation: Both heads use the same directory and preserve their HF identities.
        """
        text = get_model_adapter("Qwen4ExpForCausalLM")
        self.assertIs(get_model_adapter("qwen4_exp"), MODEL_SPEC)
        self.assertIs(get_model_adapter("Qwen4ExpForConditionalGeneration"), MODEL_SPEC)
        self.assertEqual(family_dir_for_model_type(MODEL_SPEC.model_type), "qwen4_exp")
        self.assertIs(get_model_adapter("qwen4_exp_text"), text)
        self.assertEqual(text.model_type, "qwen4_exp_text")
        self.assertEqual(family_dir_for_model_type(text.model_type), "qwen4_exp")
        for spec in (text, MODEL_SPEC):
            config = SimpleNamespace(model_type=spec.model_type, architectures=[spec.architecture])
            self.assertIs(resolve_effective_model_spec(config), spec)

    def test_lazy_registration_order(self) -> None:
        """Resolve both HF heads from cold registries, regardless of which alias is queried first."""
        cases = {
            "Qwen4ExpForCausalLM": "qwen4_exp_text",
            "Qwen4ExpForConditionalGeneration": "qwen4_exp",
            "qwen4_exp": "qwen4_exp",
            "qwen4_exp_text": "qwen4_exp_text",
        }
        for first, expected in cases.items():
            with self.subTest(first=first), patch.dict(sys.modules), patch.multiple(
                registry, MODEL_ADAPTER_REGISTRY={}, _FAMILY_ALIASES={}, _DISCOVERED_PROVIDERS=None,
            ):
                sys.modules.pop("hyper_parallel.models.qwen4_exp.qwen4_exp_spec", None)
                initial = get_model_adapter(first)
                self.assertEqual(initial.model_type, expected)
                for alias, name in cases.items():
                    self.assertEqual(get_model_adapter(alias).model_type, name)
                self.assertIs(get_model_adapter(first), initial)

    def test_training_recipes(self) -> None:
        """Resolve the packaged recipes independently of the working directory."""
        recipes = files("hyper_parallel.models.qwen4_exp") / "recipe"
        for name in ("qwen4_exp.yaml", "qwen4_exp_cropped.yaml", "qwen4_exp_text_sparse_offline.yaml"):
            with self.subTest(recipe=name):
                self.assertTrue((recipes / name).is_file())
