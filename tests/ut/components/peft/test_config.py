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
"""Standard adapter configuration without a third-party adapter dependency."""

import json
from pathlib import Path
import tempfile
import unittest

from hyper_parallel.components.peft.config import LoraConfig, normalize_lora_config


class TestLoraConfig(unittest.TestCase):
    """Read wire configuration independently of runtime names, paths and seeds."""

    def test_standard_configuration_roundtrip(self):
        """Only the standard config file is needed to recover adapter computation."""
        options = LoraConfig(target_modules=["q_proj"], r=4, lora_alpha=12, lora_dropout=0.1,
                             seed=17, adapter_name="custom")
        with tempfile.TemporaryDirectory() as directory:
            options.save_pretrained(directory)
            self.assertEqual({path.name for path in Path(directory).iterdir()}, {"adapter_config.json"})
            saved = json.loads(Path(directory, "adapter_config.json").read_text(encoding="utf-8"))
            self.assertTrue({"seed", "adapter_name", "adapter_path"}.isdisjoint(saved))
            loaded = LoraConfig.from_pretrained(directory)
        self.assertEqual((loaded.r, loaded.lora_alpha, loaded.lora_dropout), (4, 12, 0.1))
        self.assertEqual(loaded.target_modules, ("q_proj",))
        self.assertIsNone(loaded.adapter_path)

    def test_standard_metadata_and_inactive_features_are_accepted(self):
        """Typical standard-library defaults do not become runtime dependencies."""
        values = {"peft_type": "LORA", "target_modules": ["q_proj"], "r": 2,
                  "lora_alpha": 4, "base_model_name_or_path": "/original/base", "task_type": "CAUSAL_LM",
                  "inference_mode": True, "revision": None, "auto_mapping": None,
                  "fan_in_fan_out": False, "use_rslora": False, "use_dora": False,
                  "rank_pattern": {}, "alpha_pattern": {}, "modules_to_save": None,
                  "target_parameters": None, "loftq_config": {}, "megatron_core": "megatron.core"}
        options = LoraConfig.from_dict(values)
        self.assertEqual((options.r, options.lora_alpha), (2, 4))

    def test_unsupported_nondefault_features_are_rejected(self):
        """Do not silently change an imported adapter's numerical definition."""
        for key, value in (("peft_type", "IA3"), ("bias", "all"), ("use_dora", True),
                           ("use_rslora", True), ("rank_pattern", {"q_proj": 4}),
                           ("init_lora_weights", "gaussian"), ("target_parameters", ["experts.weight"])):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                LoraConfig.from_dict({"target_modules": ["q_proj"], key: value})

    def test_adapter_path_reads_configuration_with_explicit_runtime_options(self):
        """Existing Hyper configuration can resume without duplicating rank or targets."""
        with tempfile.TemporaryDirectory() as directory:
            LoraConfig(target_modules=["q_proj"], r=4, lora_alpha=12).save_pretrained(directory)
            options = normalize_lora_config({"adapter_path": directory, "adapter_name": "custom", "seed": 7})
        self.assertEqual((options.r, options.lora_alpha, options.target_modules), (4, 12, ("q_proj",)))
        self.assertEqual((options.adapter_path, options.adapter_name, options.seed), (directory, "custom", 7))

    def test_regex_and_invalid_configuration(self):
        """Regex selectors survive serialization and malformed JSON structures fail clearly."""
        options = LoraConfig.from_dict({"target_modules": r".*\.q_proj", "r": 2})
        self.assertEqual(options.to_dict()["target_modules"], r".*\.q_proj")
        with self.assertRaisesRegex(ValueError, "mapping"):
            LoraConfig.from_dict([])
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            normalize_lora_config({"target_modules": ["q_proj"], "unknown_variant": True})

    def test_vendor_metadata_does_not_block_a_standard_dense_adapter(self):
        """Unknown wire metadata is warned about; supported compute fields remain authoritative."""
        values = {"target_modules": ["q_proj"], "r": 2,
                  "veomni_lora": {"schema_version": 1, "moe_mode": None, "moe_two_lora_gate_up": True}}
        with self.assertLogs("hyper_parallel.components.peft.config", level="WARNING"):
            options = LoraConfig.from_dict(values)
        self.assertEqual(options.r, 2)

    def test_configuration_file_cannot_redirect_adapter_loading(self):
        """A wire config cannot recursively redirect its reader to another path."""
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "adapter_config.json").write_text(json.dumps({"adapter_path": directory}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "runtime option"):
                LoraConfig.from_pretrained(directory)
