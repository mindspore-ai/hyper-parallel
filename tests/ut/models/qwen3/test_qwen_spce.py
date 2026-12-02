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
"""Qwen3 local model implementation and tensor-parallel specification tests."""

import unittest

import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM as HfQwen3ForCausalLM

from hyper_parallel.distributed.tensor_parallel.param_role import ParamRole
from hyper_parallel.models._transformers.config_resolver import get_is_hf_model
from hyper_parallel.models.qwen3 import qwen3_modeling
from hyper_parallel.models.qwen3.adapter.policies.sharding import (
    build_parameter_sharding_rules as adapter_rules,
)
from hyper_parallel.models.qwen3.adapter.registration import QWEN3_ADAPTER_SPEC
from hyper_parallel.models.qwen3.qwen_spce import build_parameter_sharding_rules


class TestQwen3ModelingSurface(unittest.TestCase):
    """The HP model owns Qwen3 classes and preserves upstream numerics."""

    def test_local_model_matches_transformers_cpu_forward(self) -> None:
        """Load identical tiny weights and compare logits/loss with Transformers."""
        config = qwen3_modeling.Qwen3Config.from_dict(
            {
                "architectures": ["Qwen3ForCausalLM"],
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "use_cache": False,
            }
        )
        local_model = qwen3_modeling.Qwen3ForCausalLM(config).eval()
        reference_model = HfQwen3ForCausalLM(config).eval()
        self.assertIsNot(qwen3_modeling.Qwen3ForCausalLM, HfQwen3ForCausalLM)
        self.assertEqual(
            qwen3_modeling.Qwen3ForCausalLM.__module__,
            "hyper_parallel.models.qwen3.qwen3_modeling",
        )
        self.assertFalse(get_is_hf_model(config), "Qwen3 should resolve to the HP model implementation")
        reference_model.load_state_dict(local_model.state_dict())
        input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        output = local_model(input_ids=input_ids, labels=input_ids)
        reference_output = reference_model(input_ids=input_ids, labels=input_ids)

        self.assertEqual(
            tuple(output.logits.shape),
            (2, 3, 64),
            f"unexpected logits shape: expected={(2, 3, 64)}, got={tuple(output.logits.shape)}",
        )
        self.assertIsNotNone(output.loss)
        self.assertTrue(torch.isfinite(output.loss).item(), f"non-finite loss: {output.loss}")
        torch.testing.assert_close(output.logits, reference_output.logits, rtol=0, atol=0)
        torch.testing.assert_close(output.loss, reference_output.loss, rtol=0, atol=0)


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
        self.assertIs(adapter_rules, build_parameter_sharding_rules)
        self.assertIs(QWEN3_ADAPTER_SPEC.sharding_rules, build_parameter_sharding_rules)


if __name__ == "__main__":
    unittest.main()
