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

from pathlib import Path
from types import SimpleNamespace
import unittest

import pytest

pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")

# The spec is declared with the optional Transformers model.
# pylint: disable=wrong-import-position
from hyper_parallel.models.glm5_next.glm5_next_spec import MODEL_SPEC
from hyper_parallel.models.module_build import resolve_effective_model_spec
from hyper_parallel.models.registry import get_model_adapter
from hyper_parallel.tools.model_integration.cli import _validation_spec
from hyper_parallel.tools.model_integration.integration_validator import resolve_model_validation_spec
from hyper_parallel.tools.model_integration.manifest import load_manifest


class TestRegistration(unittest.TestCase):
    """Verify model-family lookup through lazy discovery."""

    def test_registration(self) -> None:
        """Feature: Single GLM registration.
        Description: Resolve by architecture and family.
        Expectation: Both keys select the same model.
        """
        config = SimpleNamespace(model_type="glm5_next", architectures=[MODEL_SPEC.architecture])
        self.assertIs(resolve_effective_model_spec(config, MODEL_SPEC), MODEL_SPEC)
        self.assertEqual(get_model_adapter("glm5_next").architecture, "Glm5NextForConditionalGeneration")

    def test_cli_and_runtime_select_the_training_validation(self) -> None:
        """Feature: GLM validation discovery.
        Description: Compare the manifest, explicit spec and family defaults.
        Expectation: All paths select the same validation cases.
        """
        example = Path(__file__).resolve().parents[5] / "examples/training_demo/glm5_next"
        cli_spec = _validation_spec(load_manifest(example / "validation.yaml"))
        config = SimpleNamespace(model_type="glm5_next")
        model = SimpleNamespace(config=config, _hp_model_adapter_spec=MODEL_SPEC)
        runtime_spec = resolve_model_validation_spec(model)
        self.assertEqual([case.name for case in cli_spec.module_cases], ["packed_kda", "nope_kpool"])
        self.assertEqual(cli_spec, runtime_spec)
        self.assertEqual(resolve_model_validation_spec(SimpleNamespace(config=config)), cli_spec)
