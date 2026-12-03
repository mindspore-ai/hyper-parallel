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


"""CPU regression coverage for Llama non-persistent rotary materialization."""
import unittest

import torch
from torch import nn
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from hyper_parallel.models.llama.adapter.materialization import register_llama_materialization
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestLlamaRotaryMaterialization(unittest.TestCase):
    """Require exact authoritative buffers without creating checkpoint-owned state."""

    def _check_rope(self, rope_parameters: dict) -> None:
        config = LlamaConfig.from_dict(
            {
                "hidden_size": 960,
                "num_attention_heads": 15,
                "num_key_value_heads": 5,
                "rope_parameters": rope_parameters,
            }
        )
        reference = LlamaRotaryEmbedding(config, device=torch.device("cpu"))
        with torch.device("meta"):
            model = nn.Module()
            model.rotary_emb = LlamaRotaryEmbedding(config)
            model.register_parameter("weight", nn.Parameter(torch.empty(4)))
        register_llama_materialization(model)
        model.to_empty(device=torch.device("cpu"))
        model.weight.data.fill_(2.0)
        parameter = model.weight

        rebuild_materialized_state(model, MaterializationContext("checkpoint_load", torch.device("cpu")))

        self.assertIs(model.weight, parameter)
        self.assertTrue(torch.equal(model.weight, torch.full((4,), 2.0)))
        for name in ("inv_freq", "original_inv_freq"):
            self.assertEqual(model.rotary_emb.get_buffer(name).dtype, torch.float32)
            self.assertTrue(torch.equal(model.rotary_emb.get_buffer(name), reference.get_buffer(name)))
            self.assertNotIn("rotary_emb." + name, model.state_dict())

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_default_rope_matches_authoritative_constructor(self) -> None:
        """Feature: llama materialization.
        Description: Default rope matches authoritative constructor.
        Expectation: Default RoPE is restored exactly after empty materialization."""
        self._check_rope({"rope_type": "default", "rope_theta": 100000.0})

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_scaled_rope_uses_the_authoritative_configuration(self) -> None:
        """Feature: llama materialization.
        Description: Scaled rope uses the authoritative configuration.
        Expectation: A scaling variant must use its native constructor rather than a fixed formula."""
        self._check_rope({"rope_type": "linear", "rope_theta": 100000.0, "factor": 2.0})


if __name__ == "__main__":
    unittest.main()
