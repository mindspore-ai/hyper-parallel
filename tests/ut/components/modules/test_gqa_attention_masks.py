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
"""CPU regressions for padding and Q/K visibility mask ownership."""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.components.functional.npu_fusion_attention import (
    _prepare_fusion_attention_context,
    npu_fusion_attention_forward,
    prepare_packed_token_selection,
)
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    GroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.attention.grouped_query_attention.cp_grouped_query_attention import (
    CPGroupedQueryAttentionModule,
)


def _config():
    return SimpleNamespace(hidden_size=8, num_attention_heads=2, num_key_value_heads=1,
                           head_dim=4, attention_bias=False, o_proj_bias=False, qk_norm=False,
                           dtype=torch.float32, is_causal=True, attention_dropout=0.0)


def _cpu_attention(module, query, key, value, mask, **kwargs):
    del module, kwargs
    groups = query.shape[1] // key.shape[1]
    key = key.repeat_interleave(groups, dim=1)
    value = value.repeat_interleave(groups, dim=1)
    scores = torch.matmul(query, key.transpose(-2, -1)) * query.shape[-1] ** -0.5
    scores = scores.masked_fill(~mask, float('-inf')) if mask.dtype == torch.bool else scores + mask
    output = torch.matmul(scores.softmax(dim=-1), value)
    return output.transpose(1, 2), None


def _cpu_fusion_attention(query, key, value, head_num, input_layout, **kwargs):
    """Emulate only the dense/TND kernel; production code owns mask and output layouts."""
    del head_num
    if input_layout == 'TND':
        outputs, start = [], 0
        for end in kwargs['actual_seq_qlen']:
            parts = (tensor[start:end].transpose(0, 1).unsqueeze(0) for tensor in (query, key, value))
            mask = torch.ones(end - start, end - start, dtype=torch.bool).tril()
            output, _ = _cpu_attention(None, *parts, mask)
            outputs.append(output.squeeze(0))
            start = end
        return (torch.cat(outputs),)
    output, _ = _cpu_attention(None, query, key, value, ~kwargs['atten_mask'])
    return (output.transpose(1, 2),)


class TestGQAAttentionMasks(unittest.TestCase):
    """Preserve visibility numerics and legacy padding calls."""

    def test_visibility_matches_four_dimensional_output_and_gradients(self) -> None:
        """Regression case.

        Feature: Q/K masks.
        Description: Compare 2D and 4D masks.
        Expectation: Equal outputs and gradients.
        """
        for batch in (2, 4):
            for additive in (False, True):
                with self.subTest(batch=batch, additive=additive):
                    module = GroupedQueryAttentionModule(config=_config())
                    module.attention_interface = _cpu_attention
                    reference = copy.deepcopy(module)
                    inputs = torch.randn(batch, 4, 8, requires_grad=True)
                    reference_inputs = inputs.detach().clone().requires_grad_()
                    mask = torch.ones(4, 4, dtype=torch.bool).tril()
                    if additive:
                        mask = torch.zeros(4, 4).masked_fill(~mask, float('-inf'))
                    options = {'attention_mask_kind': 'qk'} if batch == 4 else {}
                    actual, _ = module(inputs, attention_mask=mask, **options)
                    expected, _ = reference(reference_inputs, attention_mask=mask[None, None])
                    actual.square().sum().backward()
                    expected.square().sum().backward()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(inputs.grad, reference_inputs.grad, rtol=0, atol=0)
                    for parameter, expected_parameter in zip(module.parameters(), reference.parameters()):
                        torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=0, atol=0)
                    prepared = module.prepare_attention_inputs(inputs.detach(), None, mask, **options)
                    context = _prepare_fusion_attention_context(
                        module, prepared.query, prepared.key, prepared.value, prepared.attention_mask, prepared.options)
                    self.assertEqual(context.input_layout, 'BNSD')
                    self.assertIsNone(context.indices)

    def test_default_padding_preserves_output_and_gradients(self) -> None:
        """Legacy padding calls match a dense masked reference, including B == Q."""
        for batch in (2, 4):
            for dtype in (torch.bool, torch.int64, torch.float32):
                with self.subTest(batch=batch, dtype=dtype):
                    module = GroupedQueryAttentionModule(config=_config())
                    reference = copy.deepcopy(module)
                    reference.attention_interface = _cpu_attention
                    inputs = torch.randn(batch, 4, 8, requires_grad=True)
                    reference_inputs = inputs.detach().clone().requires_grad_()
                    valid = torch.arange(4)[None, :] < torch.arange(1, batch + 1)[:, None]
                    mask = valid.to(dtype=dtype)
                    kernel = SimpleNamespace(npu_fusion_attention=_cpu_fusion_attention)
                    with patch.dict('sys.modules', {'torch_npu': kernel}):
                        actual, _ = module(inputs, attention_mask=mask)
                    visibility = valid[:, None, None, :] & torch.ones(4, 4, dtype=torch.bool).tril()
                    expected, _ = reference(reference_inputs, attention_mask=visibility)
                    expected = expected.masked_fill(~valid[..., None], 0)
                    actual.square().sum().backward()
                    expected.square().sum().backward()
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                    torch.testing.assert_close(inputs.grad, reference_inputs.grad, rtol=1e-5, atol=1e-6)
                    for parameter, expected_parameter in zip(module.parameters(), reference.parameters()):
                        torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=1e-5, atol=1e-6)
                    torch.testing.assert_close(actual[~valid], torch.zeros_like(actual[~valid]), rtol=0, atol=0)

    def test_packed_padding_reuses_indices_and_preserves_document_gradients(self) -> None:
        """Feature: Batch-owned packed unpadding.

        Description: Compact multiple documents, an empty segment and an interior hole.
        Expectation: Match independent document attention and restore zero padding gradients.
        """
        torch.manual_seed(21)
        bounds = (0, 4, 6, 10)
        valid = torch.tensor([[1, 0, 1, 1, 0, 0, 1, 1, 0, 0]], dtype=torch.bool)
        selection = prepare_packed_token_selection(valid, bounds)
        tensors = [torch.randn(1, heads, 10, 4, requires_grad=True) for heads in (2, 1, 1)]
        reference_tensors = [tensor.detach().clone().requires_grad_() for tensor in tensors]
        kernel = SimpleNamespace(npu_fusion_attention=_cpu_fusion_attention)
        with patch.dict('sys.modules', {'torch_npu': kernel}):
            actual, _ = npu_fusion_attention_forward(SimpleNamespace(is_causal=True), *tensors, None,
                                                     cu_seq_lens=bounds, packed_token_selection=selection)
        pieces = []
        for start, end in zip(bounds, bounds[1:]):
            indices = valid[0, start:end].nonzero(as_tuple=True)[0] + start
            parts = [tensor.index_select(2, indices) for tensor in reference_tensors]
            if indices.numel():
                causal = torch.ones(indices.numel(), indices.numel(), dtype=torch.bool).tril()
                output, _ = _cpu_attention(None, *parts, causal)
                pieces.append(output.squeeze(0))
        selected_output = torch.cat(pieces)
        expected = selected_output.new_zeros(10, 2, 4).index_copy(0, selection.indices, selected_output).unsqueeze(0)
        torch.testing.assert_close(actual, expected)
        actual.square().sum().backward()
        expected.square().sum().backward()
        for tensor, reference in zip(tensors, reference_tensors):
            torch.testing.assert_close(tensor.grad, reference.grad)
        context = _prepare_fusion_attention_context(SimpleNamespace(is_causal=True), *tensors, None,
                                                    {"cu_seq_lens": bounds, "packed_token_selection": selection})
        self.assertIs(context.indices, selection.indices)
        self.assertEqual(context.query_lengths, (3, 5))
        self.assertEqual(context.query.shape[0], 5)
        with self.assertRaisesRegex(ValueError, "interior padding holes"):
            _prepare_fusion_attention_context(SimpleNamespace(is_causal=True), *tensors, None,
                                               {"cu_seq_lens": bounds, "packed_token_selection": selection,
                                                "sliding_window": 2})

    def test_all_padding_preserves_value_width_and_zero_gradients(self) -> None:
        """Feature: Fully padded attention with unequal Q and V widths.

        Description: Bypass the NPU kernel with no valid tokens.
        Expectation: Return [B, S, QH, DV] and connected zero Q/K/V gradients.
        """
        query = torch.randn(1, 2, 4, 8, requires_grad=True)
        key = torch.randn(1, 1, 4, 8, requires_grad=True)
        value = torch.randn(1, 1, 4, 5, requires_grad=True)
        with patch.dict('sys.modules', {'torch_npu': SimpleNamespace()}):
            output, _ = npu_fusion_attention_forward(SimpleNamespace(is_causal=True), query, key, value,
                                                     torch.zeros(1, 4, dtype=torch.bool))
        self.assertEqual(output.shape, (1, 4, 2, 5), f"unexpected value width: {output.shape}")
        output.sum().backward()
        for tensor in (query, key, value):
            torch.testing.assert_close(tensor.grad, torch.zeros_like(tensor), rtol=0, atol=0)

    def test_square_padding_keeps_token_compaction(self) -> None:
        """Default and explicit padding both retain the original valid-token indices."""
        module = GroupedQueryAttentionModule(config=_config())
        mask = torch.ones(4, 4, dtype=torch.bool).tril()
        for options in ({}, {'attention_mask_kind': 'padding'}):
            with self.subTest(options=options):
                prepared = module.prepare_attention_inputs(torch.randn(4, 4, 8), None, mask, **options)
                self.assertIs(prepared.attention_mask, mask)
                self.assertNotIn('attention_mask_kind', prepared.options)
                context = _prepare_fusion_attention_context(
                    module, prepared.query, prepared.key, prepared.value, prepared.attention_mask, prepared.options)
                self.assertEqual(context.indices.tolist(), mask.flatten().nonzero().flatten().tolist())

    def test_cached_rectangular_mask_and_invalid_kind(self) -> None:
        """Regression case.

        Feature: Cache masks.
        Description: Q and K differ.
        Expectation: Normalize after cache growth.
        """
        module = GroupedQueryAttentionModule(config=_config())
        key, value = torch.randn(1, 1, 6, 4), torch.randn(1, 1, 6, 4)
        cache = SimpleNamespace(update=lambda *args: (key, value))
        prepared = module.prepare_attention_inputs(
            torch.randn(1, 2, 8), None, torch.ones(2, 6, dtype=torch.bool), cache)
        self.assertEqual(prepared.attention_mask.shape, (1, 1, 2, 6))
        for batch, query_length in ((2, 2), (2, 1)):
            with self.subTest(batch=batch, query_length=query_length):
                key, value = torch.randn(batch, 1, 6, 4), torch.randn(batch, 1, 6, 4)
                # A single-row mask is also a valid broadcast padding mask for decode.
                padding = torch.ones(query_length, 6, dtype=torch.bool)
                prepared = module.prepare_attention_inputs(torch.randn(batch, query_length, 8), None, padding, cache)
                self.assertIs(prepared.attention_mask, padding)
        with self.assertRaisesRegex(ValueError, 'attention_mask_kind'):
            module.prepare_attention_inputs(torch.randn(1, 2, 8), None, attention_mask_kind='unknown')

    def test_cp_square_padding_restores_local_query_validity(self) -> None:
        """Regression case.

        Feature: CP padding.
        Description: Global B equals S.
        Expectation: Preserve local query padding.
        """
        module = CPGroupedQueryAttentionModule(config=_config())
        module.kv_cp_size = 2
        module.query_context = SimpleNamespace(rank=1)
        query = torch.randn(4, 2, 2, 4)
        key, value = torch.randn(4, 4, 1, 4), torch.randn(4, 4, 1, 4)
        mask = torch.ones(4, 4, dtype=torch.bool).tril()
        operands = module._attention_operands(
            query, key, value, mask, None, {'attention_mask_kind': 'padding'}, None)
        self.assertEqual(operands.attention_mask.ndim, 2)
        torch.testing.assert_close(operands.output_state.valid_queries, mask[:, 2:4])
        visibility = module._attention_operands(query, key, value, mask, None, {}, None)
        self.assertEqual(visibility.attention_mask.shape, (1, 1, 2, 4))
        self.assertIsNone(visibility.output_state.valid_queries)
