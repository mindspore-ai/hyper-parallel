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
"""Standard adapter exchange preserves values and parameter identities."""

import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from safetensors.torch import load, save_file
try:
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
except ModuleNotFoundError as error:
    if error.name != "peft":
        raise
    # Feature tests remain optional for installations without the PEFT extra.
    get_peft_model = None

from hyper_parallel.components.checkpoint.config import CheckpointingConfig
from hyper_parallel.trainer.callbacks.checkpoint_callback import CheckpointerCallback
from hyper_parallel.trainer.state import TrainerState

from hyper_parallel.models._transformers.model_builder import apply_model_infrastructure
from hyper_parallel.components.peft.state_dict import export_lora_adapter, load_lora_weights, validate_lora_manifest


def _build(alpha=4):
    model = nn.Sequential(nn.Linear(4, 3))
    return apply_model_infrastructure(model, peft_config={"target_modules": ["0"], "r": 2,
                                                        "lora_alpha": alpha}, device=torch.device("cpu"))


@unittest.skipUnless(get_peft_model is not None, "Optional PEFT dependency is not installed")
class TestLoraStateDict(unittest.TestCase):
    """Adapter round trips and failed-load atomicity on CPU."""

    def test_standard_export_and_reload_in_place(self):
        """Export only A/B and restore without replacing parameter objects."""
        model = _build()
        with torch.no_grad():
            model[0].lora_B.default.weight.fill_(0.125)
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(model, directory)
            saved = load(Path(directory, "adapter_model.safetensors").read_bytes())
            self.assertEqual(set(saved), {"base_model.model.0.lora_A.weight", "base_model.model.0.lora_B.weight"})
            before = model[0].lora_B.default.weight
            with torch.no_grad():
                before.zero_()
            load_lora_weights(model, directory)
            self.assertIs(before, model[0].lora_B.default.weight)
            torch.testing.assert_close(before, torch.full_like(before, 0.125), rtol=0, atol=0)

    def test_alpha_mismatch_fails_before_modification(self):
        """Equal tensor shapes cannot conceal a changed LoRA scaling factor."""
        source, target = _build(4), _build(8)
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(source, directory)
            with self.assertRaisesRegex(ValueError, "configuration"):
                load_lora_weights(target, directory)
            self.assertEqual(int(target[0].lora_B.default.weight.count_nonzero()), 0)

    def test_incomplete_adapter_is_not_randomly_filled(self):
        """Reject missing adapter weights before writing any target storage."""
        model = _build()
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(model, directory)
            saved = load(Path(directory, "adapter_model.safetensors").read_bytes())
            saved.pop("base_model.model.0.lora_B.weight")
            save_file(saved, directory + "/adapter_model.safetensors")
            with self.assertRaisesRegex(ValueError, "missing tensors"):
                load_lora_weights(model, directory)

    def test_dcp_metadata_must_contain_all_adapter_keys(self):
        """Allow omitted frozen base keys while rejecting an omitted adapter."""
        model = _build()
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(model, directory)
            with patch("hyper_parallel.components.peft.state_dict.FileSystemReader") as reader:
                reader.return_value.load_metadata.return_value = SimpleNamespace(state_dict_metadata={})
                with self.assertRaisesRegex(ValueError, "missing adapter"):
                    validate_lora_manifest(model, directory, dcp=True)
                names = model._hp_lora_state.adapter_parameter_fqns
                reader.return_value.load_metadata.return_value = SimpleNamespace(
                    state_dict_metadata={"model." + name: None for name in names})
                validate_lora_manifest(model, directory, dcp=True)

    def test_export_loads_into_standard_peft_wrapper(self):
        """The adapter namespace interoperates with upstream PEFT state loading."""
        source = _build()
        reference = get_peft_model(nn.Sequential(nn.Linear(4, 3)),
                                   LoraConfig(target_modules=["0"], r=2, lora_alpha=4))
        with torch.no_grad():
            source[0].lora_B.default.weight.fill_(0.125)
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(source, directory)
            payload = load(Path(directory, "adapter_model.safetensors").read_bytes())
            result = set_peft_model_state_dict(reference, payload)
            self.assertFalse(result.unexpected_keys)
            self.assertFalse(any("lora_" in name for name in result.missing_keys))
            torch.testing.assert_close(reference.base_model.model[0].lora_B.default.weight,
                                       source[0].lora_B.default.weight, rtol=0, atol=0)

    def test_base_source_mismatch_is_rejected(self):
        """Different declared base sources cannot silently share an adapter."""
        source, target = _build(), _build()
        source._hp_lora_base_source = "base-revision-one"
        target._hp_lora_base_source = "base-revision-two"
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(source, directory)
            with self.assertRaisesRegex(ValueError, "configuration"):
                load_lora_weights(target, directory)

    def test_callback_filters_base_and_exports_adapter(self):
        """The native callback uses trainable-only DCP and publishes the adapter."""
        model = _build()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = CheckpointingConfig(checkpoint_dir=directory, is_peft=True,
                                             save_optimizer=False, save_train_state=False,
                                             save_peft_adapter=True)
            trainer = SimpleNamespace(mesh=None, model=model, optimizer=None,
                                      config=SimpleNamespace(checkpoint=checkpoint, model_init_dtype=None))
            with patch("hyper_parallel.trainer.callbacks.checkpoint_callback.build_checkpointer") as build:
                callback = CheckpointerCallback(trainer)
                callback._save_checkpoint(TrainerState(global_step=1))
                payload = build.return_value.save.call_args.args[1]["model"]
                self.assertEqual(set(payload), set(model._hp_lora_state.adapter_parameter_fqns))
                self.assertTrue(Path(directory, "global_step_1", "lora_manifest.json").is_file())
                self.assertTrue(Path(directory, "global_step_1", "adapter", "adapter_model.safetensors").is_file())
