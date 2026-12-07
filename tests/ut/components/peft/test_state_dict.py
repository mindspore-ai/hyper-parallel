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
    export_lora_adapter, get_peft_model_state_dict, load_lora_weights, validate_lora_checkpoint,
)


def _build(alpha=4):
    model = nn.Sequential(nn.Linear(4, 3))
    return apply_model_infrastructure(model, peft_config={"target_modules": ["0"], "r": 2,
                                                        "lora_alpha": alpha}, device=torch.device("cpu"))


class TestLoraStateDict(unittest.TestCase):
    """Adapter round trips and failed-load atomicity on CPU."""

    def test_callback_validates_adapter_before_preparing_optimizer_restore(self) -> None:
        """Reject incompatible adapters before eager or deferred restore allocates state."""
        model = _build()
        callback = CheckpointerCallback.__new__(CheckpointerCallback)
        callback.trainer = SimpleNamespace(model=model)
        callback._restore_optimizer = True
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(model, directory)
            config_path = Path(directory, "adapter_config.json")
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["lora_alpha"] = 8
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with patch.object(callback, "_resolve_restore_path", return_value=directory), \
                    patch.object(callback, "_build_restore_skeleton") as skeleton:
                with self.assertRaisesRegex(ValueError, "configuration does not match"):
                    callback._load_checkpoint()
            skeleton.assert_not_called()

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

    def test_accessor_does_not_convert_or_gather_unrelated_expert_layouts(self):
        """Frozen EP weights may use layouts unsupported by Torch checkpoint views."""
        model = _build()
        values = model.state_dict()
        expert = Mock()
        values["frozen_experts.weight"] = expert
        with patch.object(model, "state_dict", return_value=values), \
                patch("hyper_parallel.integration.torch.fsdp.to_torch_view",
                      side_effect=AssertionError("Adapter selection must preserve Hyper layouts")) as convert:
            selected = get_peft_model_state_dict(model)
        self.assertEqual(set(selected), {"0.lora_A.weight", "0.lora_B.weight"})
        convert.assert_not_called()
        expert.full_tensor.assert_not_called()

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
                    validate_lora_checkpoint(model, directory)
                names = model._hp_lora_state.adapter_parameter_fqns
                reader.return_value.load_metadata.return_value = SimpleNamespace(
                    state_dict_metadata={"model." + name: SimpleNamespace(size=model.get_parameter(name).shape)
                                         for name in names})
                validate_lora_checkpoint(model, directory)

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
            self.assertEqual({path.name for path in Path(directory).iterdir()},
                             {"adapter_config.json", "adapter_model.safetensors"})

    def test_relocated_base_source_does_not_block_standard_loading(self):
        """Base path is informational; a relocated copy can use the same adapter."""
        source, target = _build(), _build()
        source._hp_lora_base_source = "base-revision-one"
        target._hp_lora_base_source = "base-revision-two"
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(source, directory)
            load_lora_weights(target, directory)
            for name, value in get_peft_model_state_dict(source).items():
                torch.testing.assert_close(get_peft_model_state_dict(target)[name], value, rtol=0, atol=0)

    def test_standard_adapter_directory_loads_without_extra_metadata(self):
        """A standard config and tensor file are sufficient for the existing builder."""
        source = _build()
        with torch.no_grad():
            source[0].lora_B.default.weight.fill_(0.125)
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "adapter_config.json").write_text(json.dumps({
                "peft_type": "LORA", "r": 2, "lora_alpha": 4, "target_modules": ["0"],
                "bias": "none", "inference_mode": True, "base_model_name_or_path": "/original/base",
                "use_dora": False, "use_rslora": False, "modules_to_save": None,
            }), encoding="utf-8")
            values = {"base_model.model." + key: value.detach().clone()
                      for key, value in get_peft_model_state_dict(source).items()}
            save_file(values, str(Path(directory, "adapter_model.safetensors")))
            target = apply_model_infrastructure(nn.Sequential(nn.Linear(4, 3)),
                                                peft_config={"adapter_path": directory, "adapter_name": "custom"},
                                                device=torch.device("cpu"))
            self.assertEqual({path.name for path in Path(directory).iterdir()},
                             {"adapter_config.json", "adapter_model.safetensors"})
        for key, value in get_peft_model_state_dict(target, adapter_name="custom").items():
            torch.testing.assert_close(value, get_peft_model_state_dict(source)[key], rtol=0, atol=0)

    def test_legacy_bin_adapter_loads_and_safetensors_takes_precedence(self):
        """Read legacy standard weights, preferring safetensors when both exist."""
        model = _build()
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(model, directory)
            path = Path(directory, "adapter_model.safetensors")
            values = load(path.read_bytes())
            expected = values["base_model.model.0.lora_B.weight"].fill_(0.125)
            torch.save(values, Path(directory, "adapter_model.bin"))
            path.unlink()
            load_lora_weights(model, directory)
            torch.testing.assert_close(model[0].lora_B.default.weight, expected, rtol=0, atol=0)
            export_lora_adapter(model, directory)
            torch.save({}, Path(directory, "adapter_model.bin"))
            load_lora_weights(model, directory)

    def test_shape_mismatch_fails_before_any_adapter_copy(self):
        """A valid first tensor must not be copied before a later shape error."""
        model = _build()
        before = model[0].lora_A.default.weight.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(model, directory)
            path = Path(directory, "adapter_model.safetensors")
            values = load(path.read_bytes())
            values["base_model.model.0.lora_A.weight"].fill_(123)
            values["base_model.model.0.lora_B.weight"] = torch.zeros(4, 2)
            save_file(values, str(path))
            with self.assertRaisesRegex(ValueError, "shape"):
                load_lora_weights(model, directory)
        torch.testing.assert_close(model[0].lora_A.default.weight, before, rtol=0, atol=0)

    def test_target_configuration_mismatch_is_rejected(self):
        """An otherwise shape-compatible adapter must target the configured modules."""
        model = _build()
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(model, directory)
            path = Path(directory, "adapter_config.json")
            values = json.loads(path.read_text(encoding="utf-8"))
            values["target_modules"] = ["different_projection"]
            path.write_text(json.dumps(values), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "target"):
                load_lora_weights(model, directory)

    def test_equivalent_regex_target_and_runtime_name_are_accepted(self):
        """Wire selectors need not have the same spelling as the construction config."""
        source = _build()
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(source, directory)
            path = Path(directory, "adapter_config.json")
            values = json.loads(path.read_text(encoding="utf-8"))
            values["target_modules"] = "0"
            path.write_text(json.dumps(values), encoding="utf-8")
            load_lora_weights(source, directory)

    def test_dcp_tensor_shape_is_checked_from_its_own_metadata(self):
        """A DCP payload must match the live A/B shapes without a custom sidecar."""
        model = _build()
        with tempfile.TemporaryDirectory() as directory:
            export_lora_adapter(model, directory)
            names = model._hp_lora_state.adapter_parameter_fqns
            metadata = {"model." + name: SimpleNamespace(size=torch.Size((1, 1))) for name in names}
            with patch("hyper_parallel.components.peft.state_dict.FileSystemReader") as reader:
                reader.return_value.load_metadata.return_value = SimpleNamespace(state_dict_metadata=metadata)
                with self.assertRaisesRegex(ValueError, "shape"):
                    validate_lora_checkpoint(model, directory)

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
                self.assertTrue(Path(directory, "global_step_1", "adapter_config.json").is_file())
                self.assertEqual({path.name for path in Path(directory, "global_step_1").iterdir()},
                                 {"adapter_config.json", "adapter"})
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
