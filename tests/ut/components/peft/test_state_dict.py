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

import json
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
from torch import nn
from safetensors.torch import load, save_file

from hyper_parallel.components.checkpoint import build_checkpointer
from hyper_parallel.components.checkpoint.config import CheckpointingConfig
from hyper_parallel.trainer.callbacks.checkpoint_callback import CheckpointerCallback
from hyper_parallel.trainer.state import TrainerState

from hyper_parallel.models._transformers.model_builder import apply_model_infrastructure
from hyper_parallel.components.peft.state_dict import (
    export_lora_adapter, get_peft_model_state_dict, load_lora_weights, validate_lora_manifest,
)


def _build(alpha=4):
    model = nn.Sequential(nn.Linear(4, 3))
    return apply_model_infrastructure(model, peft_config={"target_modules": ["0"], "r": 2,
                                                        "lora_alpha": alpha}, device=torch.device("cpu"))


class TestLoraStateDict(unittest.TestCase):
    """Adapter round trips and failed-load atomicity on CPU."""

    def test_accessor_selects_adapter_even_with_other_trainable_weights(self):
        """Adapter ownership comes from its names, independently of requires_grad."""
        model = _build()
        model[0].base_layer.requires_grad_(True)
        weights = get_peft_model_state_dict(model)
        self.assertEqual(set(weights), {"0.lora_A.weight", "0.lora_B.weight"})
        torch.testing.assert_close(weights["0.lora_A.weight"], model[0].lora_A.default.weight, rtol=0, atol=0)

    def test_accessor_uses_supplied_state_without_model_read_or_gather(self):
        """An explicit sharded state is selected without copying or collecting tensors."""
        model = _build()
        first, second = Mock(), Mock()
        values = {"0.lora_A.default.weight": first, "0.lora_B.default.weight": second,
                  "0.base_layer.weight": Mock()}
        with patch("hyper_parallel.components.peft.state_dict.get_model_state_dict") as read:
            weights = get_peft_model_state_dict(model, state_dict=values)
        read.assert_not_called()
        self.assertIs(weights["0.lora_A.weight"], first)
        self.assertIs(weights["0.lora_B.weight"], second)
        first.full_tensor.assert_not_called()
        second.full_tensor.assert_not_called()

    def test_frozen_adapter_can_still_be_extracted_and_exported(self):
        """Inference-mode freezing must not erase the persisted adapter."""
        model = _build()
        model.requires_grad_(False)
        self.assertEqual(len(get_peft_model_state_dict(model)), 2)
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(model, directory)
            self.assertEqual(len(load(Path(directory, "adapter_model.safetensors").read_bytes())), 2)

    def test_accessor_rejects_missing_state_and_unknown_adapter(self):
        """An invalid selection must not silently return an incomplete adapter."""
        with self.assertRaisesRegex(ValueError, "no.*LoRA"):
            get_peft_model_state_dict(nn.Linear(4, 3))
        model = _build()
        with self.assertRaisesRegex(ValueError, "adapter"):
            get_peft_model_state_dict(model, adapter_name="other")
        with self.assertRaisesRegex(ValueError, "missing"):
            get_peft_model_state_dict(model, state_dict={})

    def test_nondefault_adapter_is_normalized_for_export(self):
        """Selecting a named adapter strips only its adapter-name segment."""
        model = apply_model_infrastructure(
            nn.Sequential(nn.Linear(4, 3)), peft_config={"target_modules": ["0"], "r": 2,
                                                       "adapter_name": "custom"}, device=torch.device("cpu"))
        weights = get_peft_model_state_dict(model, adapter_name="custom")
        self.assertEqual(set(weights), {"0.lora_A.weight", "0.lora_B.weight"})
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(model, directory)
            self.assertEqual(set(load(Path(directory, "adapter_model.safetensors").read_bytes())),
                             {"base_model.model.0.lora_A.weight", "base_model.model.0.lora_B.weight"})

    def test_module_names_are_preserved_when_stripping_adapter_suffix(self):
        """A module hierarchy containing an adapter-like name remains intact."""
        model = nn.Module()
        model.container = nn.Module()
        model.container.lora_A = nn.ModuleDict({"default": nn.Sequential(nn.Linear(4, 3))})
        apply_model_infrastructure(model, peft_config={"target_modules": ["container.lora_A.default.0"], "r": 2},
                                   device=torch.device("cpu"))
        expected = {"container.lora_A.default.0.lora_A.weight", "container.lora_A.default.0.lora_B.weight"}
        self.assertEqual(set(get_peft_model_state_dict(model)), expected)
        parameter = model.container.lora_A.default[0].lora_B.default.weight
        self.assertEqual(int(parameter.count_nonzero()), 0)
        with torch.no_grad():
            parameter.fill_(0.125)
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(model, directory)
            with torch.no_grad():
                parameter.zero_()
            load_lora_weights(model, directory)
        torch.testing.assert_close(parameter, torch.full_like(parameter, 0.125), rtol=0, atol=0)

    def test_nonwriting_rank_still_gathers_selected_adapter_tensors(self):
        """Every rank participates in selected gathers while rank zero owns persistence."""
        model = _build()
        first, second = Mock(), Mock()
        first.full_tensor.return_value = torch.ones(2, 4)
        second.full_tensor.return_value = torch.ones(3, 2)
        with tempfile.TemporaryDirectory() as directory, \
                patch("hyper_parallel.components.peft.state_dict.get_peft_model_state_dict",
                      return_value={"0.lora_A.weight": first, "0.lora_B.weight": second}), \
                patch("torch.distributed.is_initialized", return_value=True), \
                patch("torch.distributed.get_rank", return_value=1):
            export_lora_adapter(model, directory)
            self.assertFalse(Path(directory, "adapter_model.safetensors").exists())
        first.full_tensor.assert_called_once_with()
        second.full_tensor.assert_called_once_with()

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

    def test_export_contains_standard_adapter_configuration(self):
        """Wire metadata defines the exported low-rank tensors without a library import."""
        source = _build()
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(source, directory)
            config = json.loads(Path(directory, "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["peft_type"], "LORA")
            self.assertEqual(config["target_modules"], ["0"])
            self.assertEqual((config["r"], config["lora_alpha"], config["bias"]), (2, 4, "none"))
            self.assertNotIn("adapter_path", config)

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

    def test_real_dcp_restores_adapter_and_progress_with_skeleton(self):
        """Exercise Hyper's actual single-process storage and explicit progress schema."""
        model = _build()
        names = model._hp_lora_state.adapter_parameter_fqns
        with tempfile.TemporaryDirectory() as directory, \
                patch("hyper_parallel.components.checkpoint.dcp_checkpointer._empty_cache"):
            path = str(Path(directory, "global_step_2"))
            checkpointer = build_checkpointer(extra_state_per_rank=True)
            source = {"model": {name: model.get_parameter(name).detach().clone() for name in names},
                      "extra_state": {"global_step": 2}}
            dist.init_process_group("gloo", init_method=Path(directory, "pg").as_uri(), rank=0, world_size=1)
            try:
                checkpointer.save(path, source, global_step=2)
                target = {"model": {name: torch.zeros_like(model.get_parameter(name)) for name in names}}
                checkpointer.load(path, target, strict_model=False, extra_state_skeleton={"global_step": 0})
                self.assertEqual(target["extra_state"]["global_step"], 2)
                for name in names:
                    torch.testing.assert_close(target["model"][name], source["model"][name], rtol=0, atol=0)
            finally:
                dist.destroy_process_group()
