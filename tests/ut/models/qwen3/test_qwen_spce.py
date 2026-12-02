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
"""Qwen3 HF import surface and tensor-parallel specification tests."""

import unittest

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config as HfQwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM as HfQwen3ForCausalLM

from hyper_parallel.distributed.tensor_parallel.param_role import ParamRole
from hyper_parallel.models.qwen3 import qwen3_modeling
from hyper_parallel.models.qwen3.qwen_spce import build_parameter_sharding_rules


class TestQwen3ModelingSurface(unittest.TestCase):
    """The local modeling module aliases the supported upstream HF classes."""

    def test_hf_model_alias_and_cpu_forward(self) -> None:
        """Build a tiny HF Qwen3 and check the causal-LM output contract."""
        self.assertIs(qwen3_modeling.Qwen3Config, HfQwen3Config)
        self.assertIs(qwen3_modeling.Qwen3ForCausalLM, HfQwen3ForCausalLM)

        config = qwen3_modeling.Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            use_cache=False,
        )
        model = qwen3_modeling.Qwen3ForCausalLM(config).eval()
        input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        output = model(input_ids=input_ids, labels=input_ids)

        self.assertEqual(
            tuple(output.logits.shape),
            (2, 3, 64),
            f"unexpected logits shape: expected={(2, 3, 64)}, got={tuple(output.logits.shape)}",
        )
        self.assertIsNotNone(output.loss)
        self.assertTrue(torch.isfinite(output.loss).item(), f"non-finite loss: {output.loss}")


class TestQwen3TensorParallelSpecification(unittest.TestCase):
    """The fused SwiGLU parameters retain their intended TP split roles."""

    def test_fused_swiglu_parameter_roles(self) -> None:
        """Declare fused gate/up projection and row-wise down projection roles."""
        rules = build_parameter_sharding_rules()
        expected = [
            ("linear_fc1.weight", ParamRole.FUSED_GATE_UP),
            ("linear_fc2.weight", ParamRole.ROWWISE),
        ]
        self.assertEqual(rules, expected, f"expected TP rules={expected!r}, got={rules!r}")

    def test_adapter_registration_uses_public_spec(self) -> None:
        """Keep the adapter registry on the same Qwen3 TP specification."""
        from hyper_parallel.models.qwen3.adapter.policies.sharding import (
            build_parameter_sharding_rules as adapter_rules,
        )
        from hyper_parallel.models.qwen3.adapter.registration import QWEN3_ADAPTER_SPEC

        self.assertIs(adapter_rules, build_parameter_sharding_rules)
        self.assertIs(QWEN3_ADAPTER_SPEC.sharding_rules, build_parameter_sharding_rules)


if __name__ == "__main__":
    unittest.main()
