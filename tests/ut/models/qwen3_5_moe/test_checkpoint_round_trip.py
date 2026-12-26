# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""HF → HP → HF weight round trip for the native Qwen3.5-MoE decoder."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeForCausalLM as HfQwen3_5MoeForCausalLM,
)

from hyper_parallel.models._transformers.checkpoint_loader import CheckpointManager
from hyper_parallel.models.qwen3_5_moe.modeling_qwen3_5_moe import load_model


def _tiny_config() -> Qwen3_5MoeTextConfig:
    """Return a configuration covering experts, GDN and gated-QKV layers."""
    config = Qwen3_5MoeTextConfig(  # pylint: disable=unexpected-keyword-arg
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
        use_cache=False,
    )
    config._experts_implementation = "eager"
    return config


def _saved_checkpoint(model_dir: str) -> dict[str, torch.Tensor]:
    """Read the tensors exactly as ``save_pretrained`` wrote them."""
    return load_file(str(Path(model_dir) / "model.safetensors"))


class TestCheckpointRoundTrip(unittest.TestCase):
    """Saving an HP-loaded model must reproduce the released HF checkpoint."""

    def _assert_round_trip(self, save) -> None:
        """Assert that saving through ``save`` reproduces the reference checkpoint."""
        torch.manual_seed(0)
        reference_model = HfQwen3_5MoeForCausalLM(_tiny_config())
        with TemporaryDirectory() as source_dir, TemporaryDirectory() as export_dir:
            reference_model.save_pretrained(source_dir)
            reference = load_file(str(Path(source_dir) / "model.safetensors"))

            model = load_model(source_dir)
            save(model, export_dir)
            exported = load_file(str(Path(export_dir) / "model.safetensors"))

        self.assertEqual(sorted(exported), sorted(reference))
        for key, expected in reference.items():
            self.assertEqual(tuple(exported[key].shape), tuple(expected.shape), key)
            torch.testing.assert_close(exported[key].cpu(), expected.cpu(), rtol=0, atol=0, msg=key)

    def test_round_trip_through_model_save_pretrained(self) -> None:
        self._assert_round_trip(lambda model, path: model.save_pretrained(path))

    def test_round_trip_through_checkpoint_manager(self) -> None:
        # The trainer writes HF weights through this manager, which runs the
        # model's export adapter before the Transformers writer.
        self._assert_round_trip(lambda model, path: CheckpointManager(model).save_pretrained(path))

    def test_round_trip_with_explicit_original_format(self) -> None:
        self._assert_round_trip(
            lambda model, path: CheckpointManager(model).save_pretrained(path, save_original_format=True))

    def test_round_trip_with_explicit_native_format(self) -> None:
        self._assert_round_trip(
            lambda model, path: CheckpointManager(model).save_pretrained(path, save_original_format=False))


if __name__ == "__main__":
    unittest.main()
