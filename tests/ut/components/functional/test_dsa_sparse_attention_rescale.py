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
"""CPU regression coverage for parameter-sink softmax mass derivatives."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch


class TestSparseAttentionRescale(unittest.TestCase):
    """Keep normalization gradients observable when only the sink rotary tail is read."""

    @classmethod
    def setUpClass(cls):
        """Load the adapter with vendor modules stubbed; tests require no NPU."""
        module_spec = importlib.util.find_spec("hyper_parallel.components.ops.impl.dsa._sink_attention")
        path = Path(module_spec.origin)
        spec = importlib.util.spec_from_file_location("hyper_parallel.components.ops.impl.dsa._cpu_rescale", path)
        cls.adapter = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {
            "torch_npu": ModuleType("torch_npu"),
            "omni_training_custom_ops": ModuleType("omni_training_custom_ops"),
        }):
            spec.loader.exec_module(cls.adapter)

    def test_packed_normalizer_gradients_include_the_sink_rotary_tail(self):
        """Compare analytic mass VJPs with autograd on a two-document softmax merge."""
        generator = torch.Generator().manual_seed(29)
        query, key, q_rope, k_rope, sink_key = (
            torch.randn(shape, generator=generator, requires_grad=True)
            for shape in ((1, 4, 2, 3), (1, 4, 1, 3), (1, 4, 2, 2), (1, 4, 1, 2), (1, 2, 2, 5))
        )
        indices = torch.tensor([[[0, -1]], [[0, 1]], [[0, -1]], [[0, 1]]], dtype=torch.int32)
        full_query = torch.cat((query, q_rope), dim=-1)
        sink_logits = torch.einsum("bthd,bshd->bths", full_query, sink_key) * 0.7
        maxima, totals, alpha = [], [], []
        for token in range(4):
            start = token // 2 * 2
            rows = list(range(start, token + 1))
            logits = (query[0, token] @ key[0, rows, 0].T + q_rope[0, token] @ k_rope[0, rows, 0].T) * 0.7
            maxima.append(logits.amax(-1))
            totals.append((logits - maxima[-1][:, None]).exp().sum(-1))
            alpha.append((logits.logsumexp(-1) - sink_logits[0, token].logsumexp(-1)).sigmoid())
        alpha = torch.stack(alpha)[None, ..., None]
        sparse_output = torch.zeros(1, 4, 2, 5)
        sink_output = torch.randn(1, 4, 2, 5, generator=generator)
        gradient = torch.zeros_like(sink_output)
        gradient[..., 3:] = 1
        output = sparse_output * alpha + sink_output * (1 - alpha)
        expected = torch.autograd.grad((output * gradient).sum(), (query, key, q_rope, k_rope, sink_key))
        saved = (
            query, key, q_rope, k_rope, sink_key, torch.empty(0), indices,
            torch.stack(maxima).unsqueeze(0).detach(), torch.stack(totals).unsqueeze(0).detach(),
            torch.empty(0), torch.empty(0), alpha.detach(), (1 - alpha).detach(),
            sparse_output, sink_output,
        )
        context = SimpleNamespace(
            actual_seq_qlen=torch.tensor([2, 4]), actual_seq_kvlen=torch.tensor([2, 4]), scale=0.7, keep_prob=1.0,
        )
        with torch.no_grad():
            actual = self.adapter._normalizer_backward(context, gradient, saved)
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference, atol=1e-6, rtol=1e-4)
        torch.testing.assert_close(actual[5], torch.zeros_like(sink_key), atol=0, rtol=0)

    def test_value_gradients_recover_bf16_branch_rounding(self):
        """One sparse token and two equal sink logits each receive one third of the gradient."""
        query = torch.zeros(1, 1, 1, 2, dtype=torch.bfloat16)
        rope = query[..., :1]
        sinks = torch.zeros(1, 2, 1, 3, dtype=query.dtype)
        indices = torch.zeros(1, 1, 1, dtype=torch.int32)
        alpha = torch.full((1, 1, 1, 1), 1 / 3)
        gradient = torch.tensor([[[[1., -2., 4.]]]], dtype=query.dtype)
        saved = (
            query, query, rope, rope, sinks, sinks, indices, torch.zeros(1, 1, 1), torch.ones(1, 1, 1),
            None, None, alpha, 1 - alpha, torch.zeros_like(gradient), torch.zeros_like(gradient),
        )
        ends = torch.tensor([1])
        ctx = SimpleNamespace(actual_seq_qlen=ends, actual_seq_kvlen=ends, scale=1.0, keep_prob=1.0)
        corrections = self.adapter._normalizer_backward(ctx, gradient, saved)
        sparse = (gradient[..., :2] * alpha).to(query.dtype).float() + corrections[1]
        sink = (gradient * (1 - alpha)).to(query.dtype).float() / 2 + corrections[5]
        torch.testing.assert_close(sparse, gradient[..., :2].float() / 3, atol=1e-6, rtol=0)
        torch.testing.assert_close(sink, gradient.float().expand_as(sinks) / 3, atol=1e-6, rtol=0)

    def test_sparse_teacher_statistics_are_non_differentiable(self):
        """A parameter-sink attention output must not connect teacher max/sum to autograd."""
        query = torch.ones(1, 2, 1, 3, requires_grad=True)
        rope = torch.ones(1, 2, 1, 2, requires_grad=True)
        sink_key = torch.ones(1, 1, 1, 5, requires_grad=True)
        indices = torch.zeros(2, 1, 1, dtype=torch.int32)
        ends = torch.tensor([2], dtype=torch.int32)
        with patch.object(self.adapter, "_sparse_attention_forward", return_value=(
            torch.ones(1, 2, 1, 5), torch.zeros(1, 2, 1), torch.ones(1, 2, 1),
        )), patch.object(self.adapter, "_sink_attention_forward", return_value=(
            torch.ones(2, 1, 5), torch.zeros(1, 1, 2, 8), torch.ones(1, 1, 2, 8),
        )):
            output, maximum, total = self.adapter.dsa_sparse_attention_rescale(
                query, query, rope, rope, sink_key, sink_key, indices, 1, 2, 1, 0.7, 1.0, ends, ends,
            )
        self.assertTrue(output.requires_grad)
        self.assertFalse(maximum.requires_grad)
        self.assertFalse(total.requires_grad)
