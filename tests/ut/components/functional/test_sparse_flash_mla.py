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
"""Unit tests for Sparse Flash MLA head dispatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.components.ops.impl.dsa import _sparse_flash_mla as attention


class TestSparseFlashMlaHeadDispatch(unittest.TestCase):
    """Check the 96-head contract with mocked native kernels."""

    def test_native_96_preserves_all_heads_and_gradients(self) -> None:
        """One dispatch keeps Q, sinks and both shared KV banks intact."""
        query = torch.ones(1, 96, 2, 512, requires_grad=True)
        raw = torch.ones(1, 1, 3, 512, requires_grad=True)
        main = torch.ones(1, 3, 512, requires_grad=True)
        sinks = torch.arange(96, dtype=torch.float32, requires_grad=True)
        args = (query, raw, main, None, sinks, 1.0, 1, 128, 2, ((0, 2, 0, 3, 0),))

        def stub(q, raw_bank, main_bank, _indices, bias, *_options):
            return q.transpose(1, 2) + bias.view(1, 1, -1, 1) + raw_bank.sum() + main_bank.sum()

        with patch.object(attention, "_bsnd_sparse_flash_mla", side_effect=stub) as dispatch:
            actual = attention.sparse_flash_mla(*args, native_96_heads=True)
            dispatch.assert_called_once()
            self.assertIs(dispatch.call_args.args[0], query)
            self.assertIs(dispatch.call_args.args[4], sinks)
            reference = attention.sparse_flash_mla(*args)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        inputs = (query, raw, main, sinks)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs),
                                   torch.autograd.grad(reference.sum(), inputs), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            attention.sparse_flash_mla(*args, native_96_heads=True, pad_96_heads=True)

    def test_bsnd_head_split_preserves_order_and_shared_kv_gradients(self) -> None:
        """Dispatch 64+32 heads, then accumulate both gradients into the original KV banks."""
        contract = SimpleNamespace(
            device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(1, 96, 2, 512),
        )
        self.assertTrue(attention.supports_fused_attention_inputs(contract, 1, 128, 1024))
        self.assertFalse(attention.supports_fused_attention_inputs(contract, 1, 128, 1025))
        query = torch.arange(96, dtype=torch.bfloat16).view(1, 96, 1, 1).expand(1, 96, 2, 512)
        query = query.clone().requires_grad_()
        raw = torch.ones(1, 1, 3, 512, requires_grad=True)
        main = torch.full((1, 3, 512), 2.0, requires_grad=True)
        indices = torch.full((1, 2, 1024), -1, dtype=torch.int32)
        sinks = torch.arange(96, dtype=torch.float32, requires_grad=True)
        segment = (0, 2, 0, 3, 0)
        document_starts = ((0, 1),)

        def stub(part, raw_bank, main_bank, _indices, bias, *_options):
            return part.transpose(1, 2).float() + bias.view(1, 1, -1, 1) + raw_bank.sum() + main_bank.sum()

        with patch.object(attention, "_bsnd_sparse_flash_mla", side_effect=stub) as native:
            output = attention.sparse_flash_mla(
                query, raw, main, indices, sinks, 1.0, 1, 128, 2, (segment,),
                raw_key_offset=1, main_key_offset=0, raw_document_starts=document_starts,
            )
        calls = [call.args for call in native.call_args_list]
        self.assertEqual([call[0].shape[1] for call in calls], [64, 32])
        for call, bias in zip(calls, sinks.split((64, 32))):
            self.assertIs(call[1], raw)
            self.assertIs(call[2], main)
            self.assertIs(call[3], indices)
            torch.testing.assert_close(call[4], bias)
            self.assertEqual(call[5:], (1.0, 1, 128, 2, segment, 1, 0, document_starts))

        expected = query.transpose(1, 2).float() + sinks.view(1, 1, -1, 1) + raw.sum() + main.sum()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        output.sum().backward()
        torch.testing.assert_close(query.grad, torch.ones_like(query))
        torch.testing.assert_close(raw.grad, torch.full_like(raw, output.numel()))
        torch.testing.assert_close(main.grad, torch.full_like(main, output.numel()))
        torch.testing.assert_close(sinks.grad, torch.full_like(sinks, query.shape[2] * query.shape[3]))

    def test_pad96_uses_one_dispatch_and_ignores_dummy_head_gradients(self) -> None:
        """Keep all logical Q, sink, and KV gradients after slicing the physical heads."""
        query = torch.randn(1, 96, 2, 8, requires_grad=True)
        raw = torch.ones(1, 1, 3, 8, requires_grad=True)
        sinks = torch.randn(96, requires_grad=True)

        def stub(part, bank, _main, _indices, bias, *_options):
            return part.transpose(1, 2) + bias.view(1, 1, -1, 1) + bank.sum()

        with patch.object(attention, "_bsnd_sparse_flash_mla", side_effect=stub) as native:
            output = attention.sparse_flash_mla(
                query, raw, None, None, sinks, 1.0, 0, 128, 0, ((0, 2, 0, 0, 0),),
                pad_96_heads=True,
            )
        native.assert_called_once()
        padded_query, _, _, _, padded_sinks, *_ = native.call_args.args
        self.assertEqual(padded_query.shape[1], 128)
        torch.testing.assert_close(padded_query[:, 96:], torch.zeros_like(padded_query[:, 96:]))
        torch.testing.assert_close(padded_sinks[96:], torch.full_like(padded_sinks[96:], 1000.0))
        torch.testing.assert_close(output, stub(query, raw, None, None, sinks))
        output.sum().backward()
        torch.testing.assert_close(query.grad, torch.ones_like(query))
        torch.testing.assert_close(raw.grad, torch.full_like(raw, output.numel()))
        torch.testing.assert_close(sinks.grad, torch.full_like(sinks, query.shape[2] * query.shape[3]))

    def test_tnd_head_split_preserves_packed_rows(self) -> None:
        """Reuse the packed-document entry for both head slices and keep the original output layout."""
        query = torch.arange(96, dtype=torch.bfloat16).view(1, 96, 1, 1).expand(1, 96, 4, 512)
        raw = torch.ones(1, 1, 4, 512)
        main = torch.ones(1, 4, 512)
        indices = torch.arange(4, dtype=torch.int32).view(1, 4, 1)
        sinks = torch.arange(96, dtype=torch.float32)
        segments = ((0, 2, 0, 2, 0), (2, 4, 2, 4, 0))

        def stub(part, _raw, _main, _indices, bias, *_options):
            return part.float() + bias.view(1, -1, 1)

        native_tnd = attention._SparseFlashMlaTND  # pylint: disable=protected-access
        with patch.object(native_tnd, "apply", side_effect=stub) as native:
            output = attention.sparse_flash_mla(query, raw, main, indices, sinks, 1.0, 1, 128, 0, segments)
        calls = [call.args for call in native.call_args_list]
        self.assertEqual([call[0].shape[1] for call in calls], [64, 32])
        for call in calls:
            self.assertEqual(call[-1], ((0, 2), (2, 4)))
        expected = query.transpose(1, 2).float() + sinks.view(1, 1, -1, 1)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
