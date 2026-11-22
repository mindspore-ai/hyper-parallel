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
"""Expert backend selection for reused Hugging Face DeepSeek layers."""

import tempfile
import unittest

import torch
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4ForCausalLM,
    DeepseekV4PreTrainedModel,
)

from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import (
    DeepseekV41ForCausalLM,
    DeepseekV41Model,
)
from tests.common.deepseek_v41_pipeline import make_config
from tests.common.grouped_experts_family import mock_grouped_expert_kernels


class TestDeepseekV41Experts(unittest.TestCase):
    """Keep the LM and backbone backend capabilities independent of probe order."""

    def setUp(self) -> None:
        """Restore class-local caches after testing cold and inherited cache states."""
        cache_name = "_can_set_experts_implementation_cached_value"
        for model_class in (DeepseekV4PreTrainedModel, DeepseekV4ForCausalLM,
                            DeepseekV41Model, DeepseekV41ForCausalLM):
            had_cache = cache_name in vars(model_class)
            cached = vars(model_class).get(cache_name)
            self.addCleanup(self._restore_cache, model_class, cache_name, had_cache, cached)
            if had_cache:
                delattr(model_class, cache_name)

    @staticmethod
    def _restore_cache(model_class: type, cache_name: str, had_cache: bool, cached: object) -> None:
        """Preserve whether the original cache was local or inherited."""
        if had_cache:
            setattr(model_class, cache_name, cached)
        elif cache_name in vars(model_class):
            delattr(model_class, cache_name)

    def test_default_after_native_model_probe(self) -> None:
        """A native HF capability query must not break later V4.1 construction."""
        self.assertTrue(DeepseekV4ForCausalLM._can_set_experts_implementation())
        with tempfile.TemporaryDirectory() as directory, torch.device("cpu"):
            model = DeepseekV41ForCausalLM(make_config(directory))
        self.assertIn(model.config._experts_implementation, ("eager", "grouped_mm"))
        self.assertEqual(model.config._experts_implementation, model.model.config._experts_implementation)

    @mock_grouped_expert_kernels()
    def test_explicit_backends_preserve_logits_and_gradients(self) -> None:
        """Eager and grouped experts retain the same model outputs and gradients."""
        torch.manual_seed(71)
        models = []
        with tempfile.TemporaryDirectory() as directory, torch.device("cpu"):
            for backend in ("eager", "grouped_mm"):
                config = make_config(directory)
                config._experts_implementation = backend
                model = DeepseekV41ForCausalLM(config)
                self.assertEqual(model.config._experts_implementation, backend)
                models.append(model)
        reference, grouped = models[0], models[1]
        grouped.load_state_dict(reference.state_dict())
        tokens = torch.randint(1, 64, (1, 8))
        expected = reference(input_ids=tokens, use_cache=False).logits
        actual = grouped(input_ids=tokens, use_cache=False).logits
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        expected.float().square().mean().backward()
        actual.float().square().mean().backward()
        for (name, parameter), (grouped_name, grouped_parameter) in zip(
                reference.named_parameters(), grouped.named_parameters()):
            self.assertEqual(grouped_name, name)
            self.assertEqual(grouped_parameter.grad is None, parameter.grad is None)
            if parameter.grad is not None:
                torch.testing.assert_close(grouped_parameter.grad, parameter.grad, rtol=1e-5, atol=1e-6)
