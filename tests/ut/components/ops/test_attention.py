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

"""Native attention forward and gradient precision contracts."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.components import ops as operators
from hyper_parallel.components.ops.impl import _fusion_attention, attention
from hyper_parallel.components.ops.registry import builtin_registry
from tests.common.op_precision import check_case
from tests.common.op_precision_suite import precision_cases


class TestAttentionPrecision(unittest.TestCase):
    """Verify every variant against independent formulas in all training dtypes."""

    def test_native_forward_and_gradients(self) -> None:
        """Check outputs, all differentiable arguments, discrete metadata and input immutability."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("attention", dtype):
                with self.subTest(dtype=dtype, variant=case.variant, case=case.name):
                    check_case(case)

    def test_cpu_sdpa_matches_native(self) -> None:
        """Exercise a real alternative backend on CPU, including packed teacher statistics."""
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for case in precision_cases("attention", dtype):
                with self.subTest(dtype=dtype, variant=case.variant, case=case.name):
                    check_case(case, backend="sdpa")


class TestMlaFusionDtype(unittest.TestCase):
    """Check the operands reaching FA, including paths that cast the result back to the input dtype."""

    @staticmethod
    def _fusion(query, key, value, heads, layout, **kwargs):
        del kwargs
        output = (query + key)[..., :value.size(-1)] + value
        shape = (query.size(0), heads, 8) if layout == "TND" else (*query.shape[:-1], 8)
        return output, torch.zeros(shape), torch.ones(shape)

    def test_npu_mla_preserves_input_precision(self) -> None:
        """Feature: Ascend MLA.
        Description: Inspect actual FA inputs for dense, sliding and packed attention, including teacher statistics.
        Expectation: The kernel receives the original dtype and backward reaches all three inputs.
        """
        kernel = Mock(side_effect=self._fusion)
        with patch.dict("sys.modules", torch_npu=SimpleNamespace(npu_fusion_attention=kernel)):
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                for mode in ("dense", "window", "packed", "stats", "no_stats"):
                    with self.subTest(dtype=dtype, mode=mode):
                        self._check_mla_call(kernel, dtype, mode)

    def _check_mla_call(self, kernel, dtype, mode):
        inputs = tuple(torch.ones(1, 2, 4, width, dtype=dtype, requires_grad=True) for width in (8, 8, 4))
        ends = (2, 4)
        stats_path = mode in ("stats", "no_stats")
        spec = attention.MULTI_LATENT_ATTENTION_WITH_STATS if stats_path else attention.MULTI_LATENT_ATTENTION
        backend, operation = builtin_registry.resolve(spec, "auto", torch.device("npu"))
        self.assertEqual(backend, "torch_npu")
        kernel.reset_mock()
        if stats_path:
            output, maximum, total = operation(
                *(tensor.transpose(1, 2) for tensor in inputs), ends, ends, scale=0.25, need_stats=mode == "stats",
            )
            if mode == "stats":
                for statistic in (maximum, total):
                    self.assertEqual(statistic.dtype, torch.float32)
                    self.assertEqual(statistic.shape, (2, 4, 1))
                    self.assertFalse(statistic.requires_grad)
            else:
                self.assertIsNone(maximum)
                self.assertIsNone(total)
        else:
            output = operation(
                *inputs, None, causal=True, scale=0.25, dropout=0.0, query_offset=None,
                window=2 if mode == "window" else None, lengths=(ends, ends) if mode == "packed" else None,
            )
        kernel.assert_called_once()
        self.assertEqual(tuple(t.dtype for t in kernel.call_args.args[:3]), (dtype,) * 3)
        self.assertEqual(output.dtype, dtype)
        self.assertEqual(output.shape, (1, 4, 2, 4))
        gradients = torch.autograd.grad(output.sum(), inputs)
        for gradient in gradients:
            self.assertEqual(gradient.dtype, dtype)
            torch.testing.assert_close(gradient[..., :4], torch.ones_like(gradient[..., :4]))


class TestAttentionMasks(unittest.TestCase):
    """Public mask normalization must preserve global and packed document coordinates."""

    def test_right_aligned_causal_mask_with_longer_keys(self) -> None:
        """Feature: Rectangular causal attention on Ascend.
        Description: Prepare a two-query suffix with four keys and an explicit padding mask.
        Expectation: The mask encodes the offset once and the kernel cannot apply a second local cutoff.
        """
        query = torch.zeros(1, 2, 2, 8)
        key = torch.zeros(1, 2, 4, 8)
        mask = torch.tensor([[False, True, True, True]])
        prepare = _fusion_attention._prepare_fusion_attention_context
        context = prepare(SimpleNamespace(), query, key, key, mask, {})
        expected = torch.tensor([[True, False, False, True], [True, False, False, False]])
        torch.testing.assert_close(context.attention_mask[0, 0], expected)
        self.assertEqual(context.next_tokens, 2147483647)
        self.assertEqual(prepare(SimpleNamespace(), query, key, key, mask, {"next_tokens": 3}).next_tokens, 3)
        self.assertEqual(prepare(SimpleNamespace(), query, query, query, None, {}).next_tokens, 0)
        self.assertEqual(prepare(SimpleNamespace(), key, query, query, None, {}).next_tokens, 0)

    def setUp(self) -> None:
        """Restore process selections after each mask regression."""
        self.addCleanup(operators.ops.set_backends, operators.ops.get_backends())
        operators.ops.set_backends({"attention": "native", "rope": "native"})

    def test_context_parallel_pairwise_mask_encodes_global_offset(self) -> None:
        """A rectangular pairwise mask overrides implicit causal alignment and trims padding."""
        query = torch.zeros(1, 1, 2, 2, requires_grad=True)
        key = torch.zeros(1, 1, 4, 2, requires_grad=True)
        value = torch.arange(8.0).reshape(1, 1, 4, 2).requires_grad_()
        mask = torch.zeros(1, 2, 6, dtype=torch.bool)
        mask[0, 0, 3] = True
        mask[0, 1, 0] = True
        actual, statistics = operators.grouped_query_attention(SimpleNamespace(is_causal=True), query, key, value, mask)
        torch.testing.assert_close(actual, value[:, :, [3, 0]].transpose(1, 2))
        self.assertIsNone(statistics)
        actual.sum().backward()
        torch.testing.assert_close(value.grad, torch.tensor([[[[1., 1.], [0., 0.], [0., 0.], [1., 1.]]]]))

    def test_explicit_query_offset_intersects_pairwise_mask(self) -> None:
        """A supplied global position constrains visibility even with a rectangular mask."""
        query = torch.zeros(1, 1, 2, 2)
        key = torch.zeros(1, 1, 4, 2)
        value = torch.arange(4.).reshape(1, 1, 4, 1)
        mask = torch.tensor([[[True, True, True, True], [False, True, True, True]]])
        for backend in ("native", "sdpa"):
            with self.subTest(backend=backend):
                operators.ops.set_backends({"attention": backend})
                actual, _ = operators.multi_latent_attention(SimpleNamespace(), query, key, value, mask, query_offset=1)
                torch.testing.assert_close(actual.flatten(), torch.tensor([.5, 1.5]))

    def test_module_window_limits_attention_to_previous_token_and_self(self) -> None:
        """The legacy pre_tockens module option defines the causal window width."""
        query = key = torch.zeros(1, 1, 4, 2)
        value = torch.arange(8.0).reshape(1, 1, 4, 2)
        actual, _ = operators.grouped_query_attention(SimpleNamespace(pre_tockens=1), query, key, value, None)
        expected = torch.stack((value[0, 0, 0], *[(value[0, 0, i - 1] + value[0, 0, i]) / 2 for i in range(1, 4)]))
        torch.testing.assert_close(actual, expected[None, :, None])

    def test_sparse_indices_and_mismatched_packed_segments_are_rejected(self) -> None:
        """Dense contracts reject sparse IDs and ambiguous packed query/key pairings."""
        query = torch.zeros(1, 1, 4, 2)
        options = (({"indices": torch.zeros(1, dtype=torch.int32)}, "sparse attention indices"),
                   ({"actual_seq_qlen": [2, 4], "actual_seq_kvlen": [4]}, "same number of segments"))
        for kwargs, message in options:
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                operators.multi_latent_attention(SimpleNamespace(), query, query, query, None, **kwargs)

    def test_packed_padding_masks_output_and_gradient_rows(self) -> None:
        """Padding must neither contribute keys nor produce outputs for padded queries."""
        query = key = torch.zeros(2, 1, 2, 2)
        value = torch.arange(8.0).reshape(2, 1, 2, 2).requires_grad_()
        mask = torch.tensor([[True, False], [True, True]])
        actual, _ = operators.grouped_query_attention(
            SimpleNamespace(), query, key, value, mask, actual_seq_len=[2, 4],
        )
        expected = torch.tensor([[[[0., 1.]], [[0., 0.]]], [[[4., 5.]], [[5., 6.]]]])
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        expected_grad = torch.tensor([[[[1., 1.], [0., 0.]]], [[[1.5, 1.5], [0.5, 0.5]]]])
        torch.testing.assert_close(value.grad, expected_grad)

    def test_packed_pair_masks_support_global_and_batch_local_coordinates(self) -> None:
        """Global masks permit documents crossing batches; local masks select their own batch."""
        query = key = torch.zeros(2, 1, 2, 2)
        value = torch.arange(8.0).reshape(2, 1, 2, 2)
        cases = (([1, 4], torch.ones(1, 1, 4, 4, dtype=torch.bool), [[0., 1.], [4., 5.], [4., 5.], [4., 5.]]),
                 ([2, 4], torch.zeros(2, 1, 2, 2), [[1., 2.], [1., 2.], [5., 6.], [5., 6.]]))
        for ends, mask, expected in cases:
            with self.subTest(ends=ends, mask_shape=mask.shape):
                actual, _ = operators.multi_latent_attention(
                    SimpleNamespace(is_causal=False), query, key, value, mask, actual_seq_len=ends,
                )
                torch.testing.assert_close(actual, torch.tensor(expected).reshape(2, 2, 1, 2))
        with self.assertRaisesRegex(ValueError, "flattened token indices"):
            operators.multi_latent_attention(
                SimpleNamespace(is_causal=False), query, key, value, torch.ones(2, 1, 2, 2, dtype=torch.bool),
                actual_seq_len=[1, 4],
            )
