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
from inspect import Parameter, Signature
from types import ModuleType
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components.ops.impl.dsa._dsa_sparse_attention import (
    _cann_sparse_attention, _load_sparse_attention_grad, dsa_sparse_attention,
)


class TestSparseAttentionAutograd(unittest.TestCase):
    """Check lazy backward loading and the shared K/V gradient contract."""

    def test_torch_npu_gradient_api_does_not_require_the_legacy_extension(self):
        """An optional-value native API returns the merged dKey without the extension."""
        backend = ModuleType("torch_npu")
        backend.npu_sparse_flash_attention_grad = Mock(return_value=(
            torch.ones(2, 1, 3), torch.full((2, 1, 3), 2.), torch.empty(0), None, None,
        ))
        gradient_op = getattr(backend, "npu_sparse_flash_attention_grad")
        gradient_op.default._schema = torch._C.parse_schema("test(Tensor? value) -> Tensor")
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

    def test_required_value_native_api_without_extension(self):
        """Standalone SFA retains the explicit K/V backward on older TorchNPU builds."""
        backend = ModuleType("torch_npu")
        key = torch.ones(2, 1, 3)
        query = torch.zeros_like(key)
        native = Mock(return_value=(query, key * 2, key * 3, None, None))
        native.default._schema = torch._C.parse_schema("test(Tensor value) -> Tensor")
        backend.npu_sparse_flash_attention_grad = native
        for extension in (None, ModuleType("cann_ops_transformer.ops")):
            with self.subTest(extension=extension), patch.dict(
                sys.modules, {"torch_npu": backend, "cann_ops_transformer.ops": extension},
            ):
                native.reset_mock()
                gradient = _load_sparse_attention_grad()
                result = gradient(query, key, None, 42, layout="TND")
                native.assert_called_once_with(query, key, key, 42, layout="TND")
                torch.testing.assert_close(result[1], key * 5)
                self.assertIsNone(result[2])

    def test_legacy_gradient_api_retains_its_sinks_argument(self):
        """Older torch-npu builds use the six-result extension without changing callers."""
        legacy = ModuleType("cann_ops_transformer.ops")
        legacy.sparse_flash_attention_grad = Mock(return_value=tuple(range(6)))
        gradient_op = getattr(legacy, "sparse_flash_attention_grad")
        gradient_op.__signature__ = Signature([
            Parameter("sinks", Parameter.POSITIONAL_OR_KEYWORD, default=None),
        ])
        with patch.dict(sys.modules, {"torch_npu": ModuleType("torch_npu"), "cann_ops_transformer.ops": legacy}):
            gradient = _load_sparse_attention_grad()
            self.assertEqual(gradient(*range(10)), tuple(range(6)))
        self.assertEqual(gradient_op.call_args.args, (*range(8), None, 8, 9))

    def test_required_value_native_api_uses_current_optional_value_extension(self):
        """TorchNPU 2.10's existing but incompatible API must not win selection."""
        backend = ModuleType("torch_npu")
        backend.npu_sparse_flash_attention_grad = Mock()
        native_grad = getattr(backend, "npu_sparse_flash_attention_grad")
        native_grad.default._schema = torch._C.parse_schema(
            "test(Tensor value) -> Tensor"
        )
        extension = ModuleType("cann_ops_transformer.ops")
        extension.sparse_flash_attention_grad = Mock(return_value=tuple(range(6)))
        extension_grad = getattr(extension, "sparse_flash_attention_grad")
        extension_grad.__signature__ = Signature([
            Parameter("args", Parameter.VAR_POSITIONAL),
            Parameter("sinks", Parameter.KEYWORD_ONLY, default=None),
        ])
        with patch.dict(sys.modules, {"torch_npu": backend, "cann_ops_transformer.ops": extension}):
            gradient = _load_sparse_attention_grad()
            self.assertEqual(gradient(*range(10)), tuple(range(6)))
        self.assertEqual(extension_grad.call_args.args, tuple(range(10)))
        native_grad.assert_not_called()

    def test_backward_requests_native_merged_shared_kv_gradient(self):
        """
        Feature: Sparse-attention autograd adapter.
        Description: Pass value=None to request native shared K/V accumulation.
        Expectation: Return the merged gradient without adding a second low-precision output.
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
        self.assertIsNone(grad_op.call_args.args[2])
        self.assertEqual(grad_op.call_args.args[8:], (0.5, 1))
        torch.testing.assert_close(query.grad, expected_dq)
        torch.testing.assert_close(key.grad, expected_dk)


    def test_unpadded_output_matches_historical_output_and_gradients(self):
        """The DSA consumer needs no synthetic rotary-width tail in its value output."""
        results = []
        for padded in (True, False):
            query = torch.randn(1, 2, 1, 3, requires_grad=True)
            key = torch.randn_like(query, requires_grad=True)
            qr = torch.zeros(1, 2, 1, 2)
            ends = torch.tensor([2], dtype=torch.int32)
            backend = ModuleType("torch_npu")
            backend.npu_sparse_flash_attention = Mock(side_effect=lambda q, *_args, **_kwargs: (
                q.clone(), torch.zeros(1), torch.ones(1)))
            backend.npu_sparse_flash_attention_grad = Mock(return_value=(
                torch.ones(2, 1, 3), torch.full((2, 1, 3), 2.), torch.empty(0), None, None))
            gradient_op = getattr(backend, "npu_sparse_flash_attention_grad")
            gradient_op.default._schema = torch._C.parse_schema(
                "test(Tensor? value) -> Tensor"
            )
            with patch.dict(sys.modules, {"torch_npu": backend}):
                output, _, _ = dsa_sparse_attention(
                    query, key, qr, qr, torch.zeros(2, 1, 1, dtype=torch.int32), 0.5,
                    ends, ends, pad_output=padded)
                self.assertEqual(output.shape[-1], 5 if padded else 3)
                torch.testing.assert_close(output[..., :3], query, rtol=0, atol=0)
                output[..., :3].sum().backward()
            results.append((query.grad, key.grad))
        for padded_grad, compact_grad in zip(*results):
            torch.testing.assert_close(padded_grad, compact_grad, rtol=0, atol=0)
