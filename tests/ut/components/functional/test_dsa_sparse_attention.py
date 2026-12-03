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
from unittest.mock import Mock

import torch

from hyper_parallel.components.functional.dsa_sparse_attention import (
    _cann_sparse_attention,
    _sparse_attention_backward,
)


class TestSparseAttentionAutograd(unittest.TestCase):
    """Check lazy backward loading and the shared K/V gradient contract."""

    def test_backward_uses_native_shared_kv_gradient(self) -> None:
        """
        Feature: Sparse-attention autograd adapter.
        Description: Pass value=None to the gradient operator for shared K/V.
        Expectation: Return the merged key gradient without adding another contribution.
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
        expected_dk = torch.full_like(key, 8)
        grad_op = Mock(return_value=(expected_dq, expected_dk, torch.empty(0), None, None, torch.empty(0)))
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
        self.assertIs(attention_op.call_args.args[1], attention_op.call_args.args[2])
        self.assertIs(grad_op.call_args.args[1], key)
        self.assertIsNone(grad_op.call_args.args[2])
        self.assertEqual(grad_op.call_args.args[9], 0.5)
        self.assertIs(grad_op.call_args.kwargs["actual_seq_qlen"], query_lengths)
        self.assertIs(grad_op.call_args.kwargs["actual_seq_kvlen"], key_lengths)
        self.assertEqual(grad_op.call_args.kwargs["layout"], "TND")
        torch.testing.assert_close(query.grad, expected_dq)
        torch.testing.assert_close(key.grad, expected_dk)

    def test_shared_kv_preserves_rope_gradients(self) -> None:
        """
        Feature: Sparse-attention autograd adapter.
        Description: Run shared-KV backward with separate rotary inputs in BSND layout.
        Expectation: Route query, shared-key and both rotary gradients to their inputs.
        """
        inputs = tuple(torch.randn(1, 2, 1, width, requires_grad=True) for width in (3, 3, 2, 2))
        expected = tuple(torch.full_like(tensor, index + 1) for index, tensor in enumerate(inputs))
        grad_op = Mock(return_value=(expected[0], expected[1], torch.empty(0), *expected[2:], torch.empty(0)))
        attention_op = Mock(side_effect=lambda query, *_args, **_kwargs: (
            query.clone(), torch.zeros(1), torch.ones(1),
        ))

        output, _, _ = _cann_sparse_attention(
            inputs[0], inputs[1], torch.zeros(1, 2, 1, 1, dtype=torch.int32), 0.5,
            query_rope=inputs[2], key_rope=inputs[3],
            query_lengths=None, key_lengths=None, layout="BSND",
            attention_op=attention_op, grad_op=Mock(return_value=grad_op),
        )
        output.sum().backward()

        self.assertIsNone(grad_op.call_args.args[2])
        self.assertEqual(grad_op.call_args.kwargs["layout"], "BSND")
        self.assertIs(grad_op.call_args.kwargs["query_rope"], inputs[2])
        self.assertIs(grad_op.call_args.kwargs["key_rope"], inputs[3])
        for tensor, gradient in zip(inputs, expected):
            torch.testing.assert_close(tensor.grad, gradient)

    def test_shared_kv_rejects_nonempty_value_gradient(self) -> None:
        """
        Feature: Sparse-attention gradient operator contract.
        Description: The operator returns a separate value gradient despite value=None.
        Expectation: Reject the incompatible result without silently adding or discarding dValue.
        """
        query = torch.randn(1, 2, 1, 3)
        grad_op = Mock(return_value=(query, query, query, None, None, torch.empty(0)))

        with self.assertRaisesRegex(RuntimeError, "value=None.*empty dValue"):
            _sparse_attention_backward(
                query, query, torch.zeros(1, 2, 1, 1, dtype=torch.int32),
                query, query, torch.zeros(1), torch.ones(1), 0.5,
                None, None, None, None, "BSND", grad_op,
            )
