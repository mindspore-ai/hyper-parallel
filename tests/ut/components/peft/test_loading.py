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
"""Meta initialization and checkpoint loading preserve base values."""

import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from safetensors.torch import save_file

from hyper_parallel.components.checkpoint.conversion_ops import AddScalar
from hyper_parallel.components.checkpoint.weight_conversion import WeightConverter
from hyper_parallel.components.peft.injection import get_lora_build_state, prepare_lora
from hyper_parallel.components.peft.loading import make_lora_initializers
from hyper_parallel.models._transformers.model_builder import apply_model_infrastructure, _materialize_and_load_model
from hyper_parallel.models._transformers.checkpoint_loader import _finalize_model_loading
from hyper_parallel.components.checkpoint.load_groups import LoadReport


class TestLoraLoading(unittest.TestCase):
    """Exercise the actual generic builder on CPU without process groups."""

    def test_materialization_reads_owned_metadata_without_extra_argument(self):
        """The original materialization signature can initialize a selected adapter."""
        model = nn.Sequential(nn.Linear(4, 3))
        self.assertIsNone(get_lora_build_state(model))
        state = prepare_lora(model, {"target_modules": ["0"], "r": 2})
        self.assertIs(get_lora_build_state(model), state)
        base = model.get_parameter("0.base_layer.weight").detach().clone()
        parameter = model[0].lora_B.default.weight
        with torch.no_grad():
            parameter.fill_(0.25)
        _materialize_and_load_model(model, is_meta_device=False, device=torch.device("cpu"),
                                    load_base_model=False, pretrained_path=None, weights_mapping=None)
        self.assertIs(parameter, model[0].lora_B.default.weight)
        self.assertEqual(int(parameter.count_nonzero()), 0)
        torch.testing.assert_close(model[0].weight, base, rtol=0, atol=0)

    def test_meta_random_build_preserves_zero_b(self):
        """Generic Linear initialization must not leave adapter B random."""
        with torch.device("meta"):
            model = nn.Sequential(nn.Linear(4, 3))
        result = apply_model_infrastructure(model, peft_config={"target_modules": ["0"], "r": 2},
                                            is_meta_device=True, device=torch.device("cpu"))
        self.assertIs(result, model)
        self.assertEqual(int(model[0].lora_B.default.weight.count_nonzero()), 0)
        self.assertTrue(torch.isfinite(model(torch.randn(2, 4))).all())

    def test_pretrained_base_loads_under_wrapped_keys(self):
        """Both HF readers retain exact base tensors and initialize only A/B."""
        original = nn.Sequential(nn.Linear(4, 3))
        with tempfile.TemporaryDirectory() as directory:
            save_file(original.state_dict(), directory + "/model.safetensors")
            for loader in ("legacy", "dcp"):
                with self.subTest(loader=loader), patch.dict("os.environ", {"HYPER_PARALLEL_HF_LOADER": loader}):
                    with torch.device("meta"):
                        model = nn.Sequential(nn.Linear(4, 3))
                    apply_model_infrastructure(model, peft_config={"target_modules": ["0"], "r": 2},
                                               is_meta_device=True, device=torch.device("cpu"),
                                               load_base_model=True, pretrained_path=directory)
                    torch.testing.assert_close(model[0].base_layer.weight, original[0].weight, rtol=0, atol=0)
                    torch.testing.assert_close(model[0].base_layer.bias, original[0].bias, rtol=0, atol=0)
                    self.assertEqual(int(model[0].lora_B.default.weight.count_nonzero()), 0)

    def test_declared_initializers_do_not_hide_missing_base(self):
        """Adding valid A/B initializers must not disable strict base checks."""
        model = nn.Sequential(nn.Linear(4, 3))
        state = prepare_lora(model, {"target_modules": ["0"], "r": 2})
        report = LoadReport((), tuple(model.state_dict()), ())
        with self.assertRaisesRegex(RuntimeError, "base_layer"):
            _finalize_model_loading(model, report, strict=True,
                                    parameter_initializers=make_lora_initializers(state))

    def test_dcp_pretrained_base_loads_after_module_replacement_and_lora(self):
        """Two-stage DCP conversion retains base weights outside replaced modules."""
        original = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
        with tempfile.TemporaryDirectory() as directory:
            save_file(original.state_dict(), directory + "/model.safetensors")
            with torch.device("meta"):
                model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
            replacement = WeightConverter("weight", "weight", operations=[AddScalar(0)])
            replacement.scope_prefix = "1"
            model._hp_checkpoint_source_shapes = {name: tuple(value.shape)
                                                  for name, value in model.state_dict().items()}
            model._hp_replacement_weight_conversions = [replacement]
            with patch("hyper_parallel.models._transformers.model_builder._maybe_apply_module_replacements",
                       return_value=(model, [replacement])), \
                    patch.dict("os.environ", {"HYPER_PARALLEL_HF_LOADER": "dcp"}):
                apply_model_infrastructure(model, peft_config={"target_modules": ["0"], "r": 2},
                                           is_meta_device=True, device=torch.device("cpu"),
                                           load_base_model=True, pretrained_path=directory)
            for name, value in original.state_dict().items():
                live_name = name.replace("0.", "0.base_layer.", 1) if name.startswith("0.") else name
                torch.testing.assert_close(model.get_parameter(live_name), value, rtol=0, atol=0)
            self.assertEqual(int(model[0].lora_B.default.weight.count_nonzero()), 0)

    def test_initializers_are_deterministic_and_rng_isolated(self):
        """Global shapes and local generators produce reproducible rank replicas."""
        model = nn.Sequential(nn.Linear(4, 3))
        state = prepare_lora(model, {"target_modules": ["0"], "r": 2})
        rng = torch.get_rng_state().clone()
        for factory in make_lora_initializers(state).values():
            torch.testing.assert_close(factory(), factory(), rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)

    def test_loaded_adapter_is_never_reinitialized(self):
        """An already loaded B stays nonzero even with declared initializers."""
        model = nn.Sequential(nn.Linear(4, 3))
        state = prepare_lora(model, {"target_modules": ["0"], "r": 2})
        weight = model[0].lora_B.default.weight
        with torch.no_grad():
            weight.fill_(0.25)
        report = LoadReport(tuple(model.state_dict()), (), ())
        _finalize_model_loading(model, report, strict=True,
                                parameter_initializers=make_lora_initializers(state))
        self.assertIs(weight, model[0].lora_B.default.weight)
        torch.testing.assert_close(weight, torch.full_like(weight, 0.25), rtol=0, atol=0)

    def test_regular_and_meta_builds_have_identical_adapters(self):
        """The configured adapter seed has the same meaning on both build paths."""
        regular = nn.Sequential(nn.Linear(4, 3))
        with torch.device("meta"):
            empty = nn.Sequential(nn.Linear(4, 3))
        for model in (regular, empty):
            apply_model_infrastructure(model, peft_config={"target_modules": ["0"], "r": 2, "seed": 17},
                                       is_meta_device=model[0].weight.is_meta, device=torch.device("cpu"))
        torch.testing.assert_close(regular[0].lora_A.default.weight, empty[0].lora_A.default.weight, rtol=0, atol=0)
