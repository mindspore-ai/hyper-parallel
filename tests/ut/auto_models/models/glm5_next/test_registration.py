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
"""Registration smoke test for the GLM model adapter."""

from types import SimpleNamespace
import unittest

from hyper_parallel.models.glm5_next.glm5_next_spec import MODEL_SPEC
from hyper_parallel.models.module_build import resolve_effective_model_spec
from hyper_parallel.models.registry import MODEL_ARCH_MAPPING, get_model_adapter


class TestRegistration(unittest.TestCase):
    """Verify model-family lookup through lazy discovery."""

    def test_registration(self) -> None:
        """Feature: GLM registration.
        Description: Resolve the original HF family and architecture without explicit overrides.
        Expectation: Both lookups return the same training adapter.
        """
        config = SimpleNamespace(model_type="glm5_next", architectures=["Glm5NextForConditionalGeneration"])
        self.assertIs(get_model_adapter(config.model_type), MODEL_SPEC)
        self.assertIs(get_model_adapter(config.architectures[0]), MODEL_SPEC)
        self.assertIs(resolve_effective_model_spec(config), MODEL_SPEC)
        self.assertIs(resolve_effective_model_spec(SimpleNamespace(model_type="glm5_next")), MODEL_SPEC)

    def test_custom_model_registration(self) -> None:
        """Verify the lazy loader points to the renamed GLM5 Next implementation."""
        self.assertEqual(
            MODEL_ARCH_MAPPING[MODEL_SPEC.architecture],
            ("hyper_parallel.models.glm5_next.modeling_glm5_next", "Glm5NextForConditionalGeneration"),
        )
