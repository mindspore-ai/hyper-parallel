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
"""Unit tests for tied parameters in deferred Transformers construction."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safetensors.torch import save_file
import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from hyper_parallel.models._transformers.model_builder import (
    _attach_source_checkpoint_layouts,
    _finalize_materialized_model,
    _materialize_and_load_model,
    _tie_model_weights_before_parallelism,
    _to_empty_preserving_nonpersistent_buffers,
)
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.dtensor.device_mesh import _DEVICE_MESH_MAP, EXISTING_COMM_GROUPS


class _DeferredTiedModel(nn.Module):
    """Mimic a Transformers model before its post-load tying step."""

    def __init__(self, resolve_alias: bool = True) -> None:
        """Create distinct embedding and output parameters."""
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 4)
        self.lm_head = nn.Linear(4, 8, bias=False)
        self.all_tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}
        self.resolve_alias = resolve_alias
        self.tie_calls = 0

    def tie_weights(self, recompute_mapping: bool = True) -> None:
        """Apply the declared alias unless this fixture is configured invalidly."""
        self.tie_calls += 1
        if recompute_mapping:
            raise AssertionError("deferred construction must use the static tied mapping")
        if self.resolve_alias:
            self.lm_head.weight = self.embed_tokens.weight

    def get_parameter_or_buffer(self, target: str) -> nn.Parameter:
        """Resolve one parameter FQN using the Transformers public contract."""
        return self.get_parameter(target)


class TestDeferredTiedWeights(unittest.TestCase):
    """Ensure FSDP receives shared parameter identity, not storage aliases."""

    def test_materialized_source_shards_expose_global_checkpoint_shapes(self) -> None:
        """Feature: Graph pretrained loading understands TP/EP source storage.

        Description: Materialize a tied meta parameter sharded on either dimension.
        Expectation: Both aliases expose the global shape without changing storage.
        """
        _DEVICE_MESH_MAP.clear()
        EXISTING_COMM_GROUPS.clear()
        self.addCleanup(_DEVICE_MESH_MAP.clear)
        self.addCleanup(EXISTING_COMM_GROUPS.clear)
        with patch("hyper_parallel.core.dtensor.device_mesh.dist.get_rank", return_value=0):
            mesh = Layout((2,), ("tp",), init_backend=False).mesh
        for dimension in (0, 1):
            with self.subTest(dimension=dimension):
                with torch.device("meta"):
                    model = _DeferredTiedModel()
                _tie_model_weights_before_parallelism(model)
                model._source_shard_info = {"embed_tokens.weight": ((Shard(dimension),), mesh)}
                _to_empty_preserving_nonpersistent_buffers(model, torch.device("cpu"))
                parameter = model.embed_tokens.weight
                storage = parameter.data_ptr()

                _attach_source_checkpoint_layouts(model)

                shape = list(parameter.shape)
                shape[dimension] *= 2
                self.assertEqual(tuple(parameter._sharding_spec.get_global_shape(tuple(parameter.shape))), tuple(shape))
                self.assertIs(model.lm_head.weight, parameter)
                self.assertEqual(parameter.data_ptr(), storage)
                _finalize_materialized_model(model, "bfloat16", None)
                self.assertEqual(parameter.dtype, torch.bfloat16)
                self.assertEqual(tuple(parameter._sharding_spec.get_global_shape(tuple(parameter.shape))), tuple(shape))
                self.assertIs(model.lm_head.weight, parameter)

    def test_ties_parameters_before_distributed_wrapping(self) -> None:
        """The declared source becomes the exact parameter used by the target."""
        model = _DeferredTiedModel()
        self.assertIsNot(model.lm_head.weight, model.embed_tokens.weight)

        _tie_model_weights_before_parallelism(model)

        self.assertEqual(model.tie_calls, 1)
        self.assertIs(model.lm_head.weight, model.embed_tokens.weight)

    def test_rejects_tie_implementation_that_leaves_distinct_parameters(self) -> None:
        """A broken model tying contract fails before FSDP creates two owners."""
        model = _DeferredTiedModel(resolve_alias=False)

        with self.assertRaisesRegex(ValueError, "did not establish parameter identity"):
            _tie_model_weights_before_parallelism(model)

    def test_meta_tied_model_loads_checkpoint_with_one_embedding_copy(self) -> None:
        """Materialization and both loaders preserve a real Qwen3 shared BF16 embedding."""
        config = Qwen3Config.from_dict({
            "vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 8, "max_position_embeddings": 32, "tie_word_embeddings": True,
        })
        reference = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16)
        weights = {name: tensor for name, tensor in reference.state_dict().items() if name != "lm_head.weight"}
        self.assertIs(reference.lm_head.weight, reference.model.embed_tokens.weight)

        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            save_file(weights, str(Path(directory) / "model.safetensors"))
            for loader in ("dcp", "legacy"):
                with self.subTest(loader=loader):
                    with torch.device("meta"):
                        model = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16)
                    _tie_model_weights_before_parallelism(model)
                    self.assertTrue(model.model.embed_tokens.weight.is_meta)
                    self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)

                    with patch.dict(os.environ, {"HYPER_PARALLEL_HF_LOADER": loader}):
                        _materialize_and_load_model(
                            model, is_meta_device=True, device=torch.device("cpu"),
                            load_base_model=True, pretrained_path=directory, weights_mapping=None,
                        )

                    self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
                    self.assertEqual(model.lm_head.weight.dtype, torch.bfloat16)
                    self.assertEqual(model.lm_head.weight.device.type, "cpu")
                    for name, expected in weights.items():
                        torch.testing.assert_close(model.state_dict()[name], expected, rtol=0, atol=0)
                    torch.testing.assert_close(model.lm_head.weight, weights["model.embed_tokens.weight"],
                                               rtol=0, atol=0)

    def test_materialization_does_not_retie_distinct_parameters(self) -> None:
        """Existing separate parameters stay separate even when the model declares a tie."""
        for device in ("meta", "cpu"):
            with self.subTest(device=device):
                with torch.device(device):
                    model = _DeferredTiedModel()
                model.lm_head.weight = nn.Parameter(model.embed_tokens.weight.detach())
                self.assertIsNot(model.lm_head.weight, model.embed_tokens.weight)
                if device == "cpu":
                    self.assertEqual(model.lm_head.weight.data_ptr(), model.embed_tokens.weight.data_ptr())

                _to_empty_preserving_nonpersistent_buffers(model, torch.device("cpu"))

                self.assertIsNot(model.lm_head.weight, model.embed_tokens.weight)
                self.assertEqual(model.tie_calls, 0)


if __name__ == "__main__":
    unittest.main()
