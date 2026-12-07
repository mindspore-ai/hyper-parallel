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
"""CPU coverage for the CANN DSA sparse-attention autograd adapter."""

import unittest
import sys
from types import ModuleType
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.functional.dsa_sparse_attention import (
    _cann_sparse_attention, _load_sparse_attention_grad,
)


class TestSparseAttentionAutograd(unittest.TestCase):
    """Check lazy backward loading and the shared K/V gradient contract."""

    def test_torch_npu_gradient_api_does_not_require_the_legacy_extension(self):
        """TorchNPU 2.12 returns five gradients without the legacy pse argument."""
        backend = ModuleType("torch_npu")
        backend.npu_sparse_flash_attention_grad = Mock(return_value=(
            torch.ones(2, 1, 3), torch.ones(2, 1, 3), torch.ones(2, 1, 3), None, None,
        ))
        gradient_op = getattr(backend, "npu_sparse_flash_attention_grad")
        query = torch.randn(2, 1, 3, requires_grad=True)
        key = torch.randn_like(query, requires_grad=True)
        with patch.dict(sys.modules, {"torch_npu": backend, "cann_ops_transformer.ops": None}):
            output, maximum, total = _cann_sparse_attention(
                query, key, torch.zeros(2, 1, 1, dtype=torch.int32), 0.5,
                query_rope=None, key_rope=None, query_lengths=None, key_lengths=None, layout="TND",
                attention_op=lambda q, *_args, **_kwargs: (q.clone(), torch.zeros(1), torch.ones(1)),
                grad_op=_load_sparse_attention_grad,
            )
            output.sum().backward()
        self.assertFalse(maximum.requires_grad)
        self.assertFalse(total.requires_grad)
        self.assertEqual(gradient_op.call_args.args[8:], (0.5, 1))
        torch.testing.assert_close(key.grad, torch.full_like(key, 2))

    def test_legacy_gradient_api_retains_its_pse_argument(self):
        """Older torch-npu builds use the six-result extension without changing callers."""
        legacy = ModuleType("cann_ops_transformer.ops")
        legacy.sparse_flash_attention_grad = Mock(return_value=tuple(range(6)))
        gradient_op = getattr(legacy, "sparse_flash_attention_grad")
        with patch.dict(sys.modules, {"torch_npu": ModuleType("torch_npu"), "cann_ops_transformer.ops": legacy}):
            gradient = _load_sparse_attention_grad()
            self.assertEqual(gradient(*range(10)), tuple(range(6)))
        self.assertEqual(gradient_op.call_args.args, (*range(8), None, 8, 9))

    def test_backward_uses_explicit_shared_kv_and_sums_gradients(self):
        """
        Feature: Sparse-attention autograd adapter.
        Description: Run backward with shared K/V passed explicitly to the gradient operator.
        Expectation: Sum separate key and value gradients for the shared input.
        """
        query = torch.randn(2, 1, 3, requires_grad=True)
        key = torch.randn(2, 1, 3, requires_grad=True)
        indices = torch.zeros(2, 1, 1, dtype=torch.int32)
        query_lengths = torch.tensor([2], dtype=torch.int32)
        key_lengths = torch.tensor([2], dtype=torch.int32)
        attention_op = Mock(side_effect=lambda q, *_args, **_kwargs: (
            q.clone(), torch.zeros(1), torch.ones(1),
        ))
        expected_dq = torch.full_like(query, 2)
        expected_dk = torch.full_like(key, 3)
        expected_dv = torch.full_like(key, 5)
        grad_op = Mock(return_value=(expected_dq, expected_dk, expected_dv, None, None, torch.empty(0)))
        grad_loader = Mock(return_value=grad_op)

        output, _, _ = _cann_sparse_attention(
            query, key, indices, 0.5,
            query_rope=None,
            key_rope=None,
            query_lengths=query_lengths,
            key_lengths=key_lengths,
            layout="TND",
            attention_op=attention_op,
            grad_op=grad_loader,
        )

        self.assertIs(attention_op.call_args.kwargs["actual_seq_lengths_query"], query_lengths)
        grad_loader.assert_not_called()
        output.sum().backward()

        grad_loader.assert_called_once_with()
        self.assertIs(grad_op.call_args.args[1], grad_op.call_args.args[2])
        torch.testing.assert_close(query.grad, expected_dq)
        torch.testing.assert_close(key.grad, expected_dk + expected_dv)
