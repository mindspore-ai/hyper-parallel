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
"""Regression coverage for GLM NoPE finite-precision training semantics."""

import unittest
from pathlib import Path

import pytest
import torch

hf = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")

# GLM is optional on releases of Transformers that precede the native model.
# pylint: disable=wrong-import-position

from hyper_parallel.components.ops import ops
from hyper_parallel.models.glm5_next.modeling_glm5_next import load_config
from hyper_parallel.models.glm5_next.components.sparse_attention import GlmNoPEModule


class TestGlmNoPE(unittest.TestCase):
    """Compare actual BF16 outputs and every attention parameter gradient."""

    def test_bfloat16_preserves_hf_rounding(self):
        """Feature: HF BF16 NoPE compatibility.
        Description: Share weights and inputs with HF and differentiate the same output sum.
        Expectation: Outputs, input gradients and all projection/norm gradients agree without widened tolerances.
        """
        config_path = Path(__file__).resolve().parents[5] / "examples/training_demo/glm5_next/config_a5.json"
        config = load_config(str(config_path)).text_config
        reference = hf.Glm5NextTextAttention(config, 3)
        candidate = GlmNoPEModule(config=config, layer_idx=3, query_chunk_size=128)
        generator = torch.Generator().manual_seed(53)
        with torch.no_grad():
            for parameter in reference.parameters():
                parameter.normal_(std=0.05, generator=generator)
        candidate.load_state_dict(reference.state_dict())
        reference.bfloat16()
        candidate.bfloat16()
        inputs = torch.randn(
            1, 67, reference.q_a_proj.in_features, generator=torch.Generator().manual_seed(117)).bfloat16()
        left = inputs.clone().requires_grad_()
        right = inputs.clone().requires_grad_()
        ops.set_backends({"pooled_indexer": "native"})
        expected = reference(left, attention_mask=torch.ones(1, 67, dtype=torch.bool))[0]
        actual = candidate(right, cu_seq_lens=(0, 67))[0]
        expected.float().sum().backward()
        actual.float().sum().backward()
        torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.02)
        torch.testing.assert_close(right.grad, left.grad, atol=0.01, rtol=0.02)
        for name, parameter in reference.named_parameters():
            gradient = candidate.get_parameter(name).grad
            with self.subTest(parameter=name):
                self.assertEqual(parameter.grad is None, gradient is None)
                if gradient is not None:
                    torch.testing.assert_close(gradient, parameter.grad, atol=0.01, rtol=0.02)
