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
"""Checkpoint conversion compatibility at explicit loading boundaries."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from safetensors.torch import save_file
import torch
from torch import nn
from transformers.core_model_loading import (
    Transpose as HFTranspose,
    WeightConverter as HFWeightConverter,
    WeightRenaming as HFWeightRenaming,
)

from hyper_parallel.components.checkpoint import weight_conversion as conversion
from hyper_parallel.components.checkpoint.huggingface_checkpointer import HuggingFaceCheckpointer
from hyper_parallel.components.checkpoint.huggingface_load_planner import HFLoadPlanner, load_hf_checkpoint
from hyper_parallel.components.checkpoint.load_groups import build_load_groups
from hyper_parallel.components.checkpoint.weight_verifier import verify_hf_weights


class TestWeightConversion(unittest.TestCase):
    """Accept upstream converters without changing native replacement identities."""

    def test_upstream_transforms_normalize_and_keep_operations_independent(self) -> None:
        """Preserve patterns, conversion values and the upstream operation configuration."""
        original = HFWeightConverter("weight", "weight", operations=[HFTranspose(0, 1)])
        renaming = HFWeightRenaming("old_weight", "weight")
        normalized = conversion.normalize_weight_mapping([renaming, original])
        self.assertIsInstance(normalized[0], conversion.WeightRenaming)
        self.assertIsInstance(normalized[1], conversion.WeightConverter)
        self.assertEqual(normalized[0].source_patterns, renaming.source_patterns)
        self.assertEqual(normalized[1].target_patterns, original.target_patterns)
        value = torch.arange(6).reshape(2, 3)
        result = normalized[1].operations[0].convert(
            {"weight": [value]}, ["weight"], ["weight"],
        )["weight"]
        torch.testing.assert_close(result, value.T, rtol=0, atol=0)
        if original is not normalized[1]:
            self.assertIsNot(normalized[1].operations[0], original.operations[0])

    def test_native_scoped_transforms_keep_identity(self) -> None:
        """Replacement subtraction and converter precedence depend on object identity."""
        original = conversion.WeightConverter("weight", "weight", operations=[conversion.Transpose()])
        original.scope_prefix = "layers.0"
        original.base_model_prefix = "model"
        result = conversion.normalize_weight_mapping([original])
        self.assertIs(result[0], original)
        self.assertEqual(result[0].scope_prefix, "layers.0")
        self.assertEqual(result[0].base_model_prefix, "model")

    def test_native_rules_can_be_described_in_loader_diagnostics(self) -> None:
        """Fallback rules must not use uninitialized upstream dataclass repr fields."""
        rules = [conversion.WeightRenaming("old_weight", "weight"),
                 conversion.WeightConverter("weight", "weight", operations=[conversion.Transpose()])]
        for rule in rules:
            with self.subTest(rule_type=type(rule).__name__):
                self.assertIn(type(rule).__name__, repr(rule))
                self.assertIn("weight", repr(rule))

    def test_unsupported_transforms_are_still_rejected(self) -> None:
        """Normalization does not bypass the loader's unsupported-transform check."""
        mapping = conversion.normalize_weight_mapping([object()])
        with self.assertRaisesRegex(ValueError, "Unsupported Transformers weight transforms"):
            build_load_groups(nn.Module(), (), {}, weights_mapping=mapping, make_loader=lambda key: key)

    def test_upstream_mapping_loads_and_reverses_exactly_through_both_loaders(self) -> None:
        """Load real safetensors with HF objects, then restore the exact checkpoint."""
        source = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        with tempfile.TemporaryDirectory() as directory:
            save_file({"old_weight": source}, Path(directory) / "model.safetensors")
            for loader in ("legacy", "dcp", "direct_planner"):
                with self.subTest(loader=loader):
                    model = nn.Module()
                    model.config = SimpleNamespace()
                    model.weight = nn.Parameter(torch.zeros(3, 2))
                    mapping = [HFWeightRenaming("old_weight", "weight"),
                               HFWeightConverter("weight", "weight", operations=[HFTranspose()])]
                    if loader == "direct_planner":
                        planner = HFLoadPlanner(model, weights_mapping=mapping, strict=True)
                        report = load_hf_checkpoint(model, directory, planner=planner)
                    else:
                        report = HuggingFaceCheckpointer(loader=loader, weights_mapping=mapping).load(
                            directory, {"model": model}, strict_model=True,
                        )["load_report"]
                    self.assertEqual(report.missing_keys, ())
                    self.assertEqual(report.unexpected_keys, ())
                    torch.testing.assert_close(model.weight, source.T, rtol=0, atol=0)
                    result = verify_hf_weights(model, directory, str(Path(directory) / loader))
                    self.assertTrue(result["exact_reference_match"])
                    self.assertEqual(result["incomplete_tensors"], 0)
