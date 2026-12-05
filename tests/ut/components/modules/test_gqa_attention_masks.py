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

import torch

from hyper_parallel.components.functional.npu_fusion_attention import _prepare_fusion_attention_context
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


class TestGQAAttentionMasks(unittest.TestCase):
    """Preserve visibility numerics and explicitly disambiguated padding."""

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
                    actual, _ = module(inputs, attention_mask=mask)
                    expected, _ = reference(reference_inputs, attention_mask=mask[None, None])
                    actual.square().sum().backward()
                    expected.square().sum().backward()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(inputs.grad, reference_inputs.grad, rtol=0, atol=0)
                    for parameter, expected_parameter in zip(module.parameters(), reference.parameters()):
                        torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=0, atol=0)
                    prepared = module.prepare_attention_inputs(inputs.detach(), None, mask)
                    context = _prepare_fusion_attention_context(
                        module, prepared.query, prepared.key, prepared.value, prepared.attention_mask, prepared.options)
                    self.assertEqual(context.input_layout, 'BNSD')
                    self.assertIsNone(context.indices)

    def test_explicit_square_padding_keeps_token_compaction(self) -> None:
        """Regression case.

        Feature: Padding.
        Description: Batch equals sequence length.
        Expectation: Padding remains padding.
        """
        module = GroupedQueryAttentionModule(config=_config())
        mask = torch.ones(4, 4, dtype=torch.bool).tril()
        prepared = module.prepare_attention_inputs(
            torch.randn(4, 4, 8), None, mask, attention_mask_kind='padding')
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
