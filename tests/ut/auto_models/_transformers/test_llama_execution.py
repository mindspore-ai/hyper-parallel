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


"""CPU contracts for optional Llama execution without changing optimizer matrices."""
import copy
from types import MethodType
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaMLP, LlamaRotaryEmbedding
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as reference_rope

from hyper_parallel.models.llama.adapter.execution import _attention_forward, _mlp_forward
from tests.common.mark_utils import arg_mark


def _cpu_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Provide a CPU test double for the optional NPU kernel interface only."""
    del module, kwargs
    groups = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    result = F.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=dropout, scale=scaling
    )
    return result.transpose(1, 2), None


def _cpu_swiglu(value):
    """Exercise the projection/activation ownership contract without NPU hardware."""
    gate, up = value.chunk(2, dim=-1)
    return F.silu(gate) * up


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
class TestLlamaExecution(unittest.TestCase):
    """Kernel numerics run separately on NPU; CPU tests pin source structure and gradients."""

    def _config(self):
        config = LlamaConfig.from_dict(
            {
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
            }
        )
        config._attn_implementation = "sdpa"
        return config

    def _assert_contract(self, candidate, identities, reference):
        self.assertEqual({name: id(value) for name, value in candidate.named_parameters()}, identities)
        self.assertEqual(list(candidate.state_dict()), list(reference.state_dict()))
        for name, parameter in candidate.named_parameters():
            other = reference.get_parameter(name)
            torch.testing.assert_close(parameter, other, rtol=0, atol=0)
            torch.testing.assert_close(parameter.grad, other.grad, rtol=1e-5, atol=1e-5)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_attention_retains_parameter_identity_and_native_gradient_contract(self):
        """Feature: llama execution.
        Description: Attention retains parameter identity and native gradient contract.
        Expectation: The declared model/data contract and failure checks hold."""
        torch.manual_seed(1203)
        config = self._config()
        reference = LlamaAttention(config, layer_idx=0)
        candidate = copy.deepcopy(reference)
        identities = {name: id(value) for name, value in candidate.named_parameters()}
        candidate.forward = MethodType(_attention_forward, candidate)
        left = torch.randn(2, 16, 64, requires_grad=True)
        right = left.detach().clone().requires_grad_()
        embeddings = LlamaRotaryEmbedding(config)(left, torch.arange(16).unsqueeze(0).expand(2, -1))
        mask = torch.ones(16, 16, dtype=torch.bool).tril()[None, None]
        expected = reference(left, position_embeddings=embeddings, attention_mask=mask)[0]
        with patch("hyper_parallel.models.llama.adapter.execution.apply_rotary_pos_emb", reference_rope), patch(
            "hyper_parallel.models.llama.adapter.execution.npu_fusion_attention_forward", _cpu_attention
        ):
            actual = candidate(right, position_embeddings=embeddings, attention_mask=mask)[0]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        gradient = torch.randn_like(actual)
        expected.backward(gradient)
        actual.backward(gradient)
        torch.testing.assert_close(right.grad, left.grad, rtol=1e-5, atol=1e-5)
        self._assert_contract(candidate, identities, reference)

    @arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="dryrun", essential_mark="essential")
    def test_mlp_retains_separate_gate_and_up_optimizer_parameters(self):
        """Feature: llama execution.
        Description: Mlp retains separate gate and up optimizer parameters.
        Expectation: The declared model/data contract and failure checks hold."""
        torch.manual_seed(1203)
        reference = LlamaMLP(self._config())
        candidate = copy.deepcopy(reference)
        identities = {name: id(value) for name, value in candidate.named_parameters()}
        candidate.forward = MethodType(_mlp_forward, candidate)
        left = torch.randn(2, 16, 64, requires_grad=True)
        right = left.detach().clone().requires_grad_()
        expected = reference(left)
        with patch("hyper_parallel.models.llama.adapter.execution.swiglu", _cpu_swiglu):
            actual = candidate(right)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        gradient = torch.randn_like(actual)
        expected.backward(gradient)
        actual.backward(gradient)
        torch.testing.assert_close(right.grad, left.grad, rtol=1e-5, atol=1e-5)
        self._assert_contract(candidate, identities, reference)


if __name__ == "__main__":
    unittest.main()
