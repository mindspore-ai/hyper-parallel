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
"""Attention fallback, padding isolation, and exact-map auditing."""

import unittest
from unittest.mock import Mock, patch

import torch

from hyper_parallel.distributed.encoder_parallel.attention import (
    EncoderAttentionContext,
    activate_encoder_attention,
    current_encoder_attention_context,
    encoder_attention_checkpoint_contexts,
)
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderSegment, EncoderWorkItem
from hyper_parallel.distributed.encoder_parallel import vision_exchange
from hyper_parallel.models.deepseek_v41.components.vision_attention import (
    deepseek_v41_vision_attention,
    DeepseekV41VisionAttention,
)


class _OneRankMesh:
    @staticmethod
    def size() -> int:
        """Return the degenerate Encoder-CP degree."""
        return 1


class TestEncoderAttention(unittest.TestCase):
    """Compare fallback and active attention with a one-rank Ulysses oracle."""

    def test_fallback_preserves_forward_and_gradient(self):
        """Feature: inactive DeepSeek vision attention candidate.

        Description: Compare source and candidate on the same hidden input.
        Expectation: Output and input gradients are equal.
        """
        torch.manual_seed(2)
        original = DeepseekV41VisionAttention(8, 2)
        candidate = deepseek_v41_vision_attention(
            hidden_size=8, num_attention_heads=2, module_fqn="vision.attn")
        candidate.load_state_dict(original.state_dict())
        self.assertEqual(original.state_dict().keys(), candidate.state_dict().keys())
        source = torch.randn(4, 8, requires_grad=True)
        target = source.detach().clone().requires_grad_(True)
        cosine = torch.ones(4, 1, 2)
        sine = torch.zeros_like(cosine)
        expected = original(source, cosine, sine)
        actual = candidate(target, cosine, sine)
        self.assertTrue(torch.allclose(expected, actual))
        expected.sum().backward()
        expected_grad = source.grad.clone()
        source.grad = None
        actual.sum().backward()
        self.assertTrue(torch.allclose(expected_grad, target.grad))

    def test_segments_do_not_cross_attend(self):
        """Feature: segmented Encoder-CP attention.

        Description: Attend two packed images through the active candidate.
        Expectation: Each segment matches an independent native attention call.
        """
        torch.manual_seed(3)
        source = DeepseekV41VisionAttention(8, 2)
        candidate = deepseek_v41_vision_attention(
            hidden_size=8, num_attention_heads=2, module_fqn="vision.attn")
        candidate.load_state_dict(source.state_dict())
        items = (EncoderWorkItem(0, 0, 2, 1, 0, 2, 0, 2, {}),
                 EncoderWorkItem(1, 0, 2, 1, 2, 2, 2, 4, {}))
        segments = (EncoderSegment(items[0], 0, 2, 2, 0),
                    EncoderSegment(items[1], 0, 2, 2, 2))
        hidden = torch.randn(4, 8)
        cosine = torch.ones(4, 1, 2)
        sine = torch.zeros_like(cosine)
        expected = torch.cat((source(hidden[:2], cosine[:2], sine[:2]),
                              source(hidden[2:], cosine[2:], sine[2:])), dim=0)
        context = EncoderAttentionContext(
            segments, _OneRankMesh(), {name: 2 for name in ("query", "key", "value")},
            frozenset({"vision.attn"}),
        )
        with activate_encoder_attention(context):
            actual = candidate(hidden, cosine, sine)
        context.assert_exactly_once()
        self.assertIsNone(current_encoder_attention_context())
        self.assertTrue(torch.allclose(expected, actual, atol=1e-6))

    def test_exchange_supports_different_query_and_key_head_counts(self):
        """Grouped queries keep their own head axis instead of padding K and V to match."""
        mesh = Mock()
        mesh.size.return_value = 2
        context = EncoderAttentionContext((), mesh, {}, frozenset())
        inputs = [torch.randn(3, heads, 8) for heads in (4, 2, 2)]
        with patch.object(vision_exchange, "ulysses_seq_to_head", side_effect=lambda x, **_: x) as exchange:
            outputs = vision_exchange.exchange_vision_qkv(*inputs, context)
        self.assertEqual(exchange.call_count, 3)
        for part, original in zip(outputs, inputs):
            self.assertIs(part, original)

    def test_rank_major_exchange_preserves_boundaries_and_gradients(self):
        """Two unequal images share the QKV exchange but never share attention rows."""
        mesh = Mock()
        mesh.size.return_value = 2
        first = EncoderWorkItem(0, 0, 3, 1, 0, 3, 0, 3, {})
        second = EncoderWorkItem(1, 0, 2, 1, 3, 2, 3, 5, {})
        segments = (EncoderSegment(first, 0, 2, 2, 0), EncoderSegment(second, 0, 1, 1, 2))
        context = EncoderAttentionContext(segments, mesh, {}, frozenset())
        inputs = [torch.randn(3, 2, 4, requires_grad=True) for _ in range(3)]
        peer = [torch.randn_like(x, requires_grad=True) for x in inputs]

        def exchange(local, **_):
            return torch.cat((local, torch.stack(peer)), dim=1)[:, :, :1].contiguous()

        def attend(q, k, v, *, key_length):
            return q * k[:key_length].sum(0) + v[:key_length].mean(0)

        expected = []
        for start, stop, valid in ((0, 2, 3), (2, 3, 2)):
            image = [torch.cat((x[start:stop, :1], y[start:stop, :1])) for x, y in zip(inputs, peer)]
            expected.append(attend(*image, key_length=valid))
        reference = torch.cat([x.view(2, -1, 1, 4) for x in expected], dim=1).flatten(0, 1)
        with patch.object(vision_exchange, "ulysses_seq_to_head", side_effect=exchange) as gather, \
                patch.object(vision_exchange, "ulysses_head_to_seq", side_effect=lambda x, **_: x) as scatter:
            output = vision_exchange.segmented_vision_attention(*inputs, context, attend)
        gather.assert_called_once()
        scatter.assert_called_once()
        torch.testing.assert_close(output, reference)
        gradients = torch.autograd.grad(output.square().sum(), inputs + peer)
        expected_gradients = torch.autograd.grad(reference.square().sum(), inputs + peer)
        for actual, expected_grad in zip(gradients, expected_gradients):
            torch.testing.assert_close(actual, expected_grad)

    def test_audit_rejects_duplicate_call(self):
        """Feature: exact visual attention execution audit.

        Description: Call one expected block twice and omit another.
        Expectation: The audit reports an execution mismatch.
        """
        context = EncoderAttentionContext((), _OneRankMesh(), {}, frozenset({"first", "second"}))
        with activate_encoder_attention(context):
            context.record("first")
            context.record("first")
        with self.assertRaisesRegex(RuntimeError, "vision attention execution mismatch"):
            context.assert_exactly_once()

    def test_checkpoint_retains_its_own_packed_context(self):
        """Feature: encoder checkpoint metadata ownership.

        Description: Replay one microbatch while another microbatch is active.
        Expectation: Image lengths come from the saved context.
        """
        first = EncoderAttentionContext((), _OneRankMesh(), {}, frozenset(),
                                        packed_sequence_lengths=(3, 5), overlap=True)
        second = EncoderAttentionContext((), _OneRankMesh(), {}, frozenset(),
                                         packed_sequence_lengths=(7,))
        with activate_encoder_attention(first):
            _, replay = encoder_attention_checkpoint_contexts()
        with activate_encoder_attention(second):
            with replay:
                active = current_encoder_attention_context()
                self.assertEqual(active.packed_sequence_lengths, (3, 5))
                self.assertTrue(active.overlap)
                self.assertIsNot(active.seen, first.seen)
            self.assertIs(current_encoder_attention_context(), second)
        self.assertIsNone(current_encoder_attention_context())
