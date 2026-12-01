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

import copy
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.distributed.encoder_parallel.attention import (
    EncoderAttentionContext,
    activate_encoder_attention,
    current_encoder_attention_context,
    encoder_attention_checkpoint_contexts,
)
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderSegment, EncoderWorkItem
from hyper_parallel.models.deepseek_v41.adapter.distributed import encoder_parallel as vision_parallel
from hyper_parallel.models.deepseek_v41.adapter.distributed.encoder_parallel import DeepseekV41EncoderParallelAttention
from hyper_parallel.models.deepseek_v41.vision import DeepseekV41VisionAttention


class _OneRankMesh:
    @staticmethod
    def size() -> int:
        """Return the degenerate Encoder-CP degree."""
        return 1


class TestEncoderAttention(unittest.TestCase):
    """Compare fallback and active attention with a one-rank Ulysses oracle."""

    def test_fallback_preserves_forward_and_gradient(self):
        """Feature: inactive DeepSeek vision attention replacement.

        Description: Compare source and replacement on the same hidden input.
        Expectation: Output and input gradients are equal.
        """
        torch.manual_seed(2)
        original = DeepseekV41VisionAttention(8, 2)
        replacement = DeepseekV41EncoderParallelAttention.from_source(original, module_fqn="vision.attn")
        source = torch.randn(4, 8, requires_grad=True)
        target = source.detach().clone().requires_grad_(True)
        cosine = torch.ones(4, 1, 2)
        sine = torch.zeros_like(cosine)
        expected = original(source, cosine, sine)
        actual = replacement(target, cosine, sine)
        self.assertTrue(torch.allclose(expected, actual))
        expected.sum().backward()
        expected_grad = source.grad.clone()
        source.grad = None
        actual.sum().backward()
        self.assertTrue(torch.allclose(expected_grad, target.grad))

    @patch("hyper_parallel.models.deepseek_v41.adapter.distributed.encoder_parallel.ulysses_seq_to_head",
           side_effect=lambda tensor, **kwargs: tensor)
    @patch("hyper_parallel.models.deepseek_v41.adapter.distributed.encoder_parallel.ulysses_head_to_seq",
           side_effect=lambda tensor, **kwargs: tensor)
    def test_segments_do_not_cross_attend(self, unused_head_to_seq, unused_seq_to_head):
        """Feature: segmented Encoder-CP attention.

        Description: Attend two packed images through the active replacement.
        Expectation: Each segment matches an independent native attention call.
        """
        torch.manual_seed(3)
        source = DeepseekV41VisionAttention(8, 2)
        replacement = DeepseekV41EncoderParallelAttention.from_source(source, module_fqn="vision.attn")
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
            actual = replacement(hidden, cosine, sine)
        context.assert_exactly_once()
        self.assertIsNone(current_encoder_attention_context())
        self.assertTrue(torch.allclose(expected, actual, atol=1e-6))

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

    def test_packed_npu_images_match_independent_outputs_and_gradients(self) -> None:
        """Pack unequal images and a dummy in one native call without crossing image boundaries."""
        torch.manual_seed(19)
        source = DeepseekV41VisionAttention(8, 2)
        replacement = DeepseekV41EncoderParallelAttention.from_source(copy.deepcopy(source), module_fqn="vision.attn")
        items = (EncoderWorkItem(0, 0, 2, 1, 0, 2, 0, 2, {}),
                 EncoderWorkItem(1, 0, 3, 1, 2, 3, 2, 5, {}))
        segments = (EncoderSegment(items[0], 0, 2, 2, 0),
                    EncoderSegment(items[1], 0, 3, 3, 2), EncoderSegment(None, 0, 1, 1, 5))
        context = EncoderAttentionContext(
            segments, _OneRankMesh(), {name: 2 for name in ("query", "key", "value")},
            frozenset({"vision.attn"}),
        )
        hidden = torch.randn(6, 8, requires_grad=True)
        target = hidden.detach().clone().requires_grad_(True)
        cosine, sine = torch.randn(6, 1, 2), torch.randn(6, 1, 2)
        expected = torch.cat([source(hidden[start:end], cosine[start:end], sine[start:end])
                              for start, end in ((0, 2), (2, 5), (5, 6))])

        def native(query, key, value, heads, layout, **options):
            """Substitute independent dense attention only at the native TND entry."""
            self.assertEqual((heads, layout), (2, "TND"))
            self.assertEqual(options["actual_seq_qlen"], [2, 5, 6])
            self.assertEqual(options["actual_seq_kvlen"], [2, 5, 6])
            self.assertIsNone(options["atten_mask"])
            self.assertEqual(options["sparse_mode"], 0)
            self.assertEqual(options["keep_prob"], 1.0)
            self.assertEqual(tuple(query.shape), (6, 2, 4))
            for tensor in (query, key, value):
                self.assertTrue(tensor.is_contiguous())
            outputs = []
            for start, end in ((0, 2), (2, 5), (5, 6)):
                scores = query[start:end].transpose(0, 1) @ key[start:end].permute(1, 2, 0)
                output = (scores * options["scale"]).softmax(dim=-1) @ value[start:end].transpose(0, 1)
                outputs.append(output.transpose(0, 1))
            return (torch.cat(outputs),)

        kernel = Mock(side_effect=native)
        with (
            patch.dict(sys.modules, {"torch_npu": SimpleNamespace(npu_fusion_attention=kernel)}),
            patch.object(torch.Tensor, "device", property(lambda _tensor: SimpleNamespace(type="npu"))),
            patch.object(vision_parallel, "ulysses_seq_to_head") as seq_to_head,
            patch.object(vision_parallel, "ulysses_head_to_seq") as head_to_seq,
            activate_encoder_attention(context),
        ):
            actual = replacement(target, cosine, sine)
        kernel.assert_called_once()
        seq_to_head.assert_not_called()
        head_to_seq.assert_not_called()
        context.assert_exactly_once()
        torch.testing.assert_close(actual, expected)
        gradient = torch.randn_like(actual)
        actual.backward(gradient)
        expected.backward(gradient)
        torch.testing.assert_close(target.grad, hidden.grad)
        for name, parameter in replacement.named_parameters():
            torch.testing.assert_close(parameter.grad, source.get_parameter(name).grad)

    def test_packed_boundaries_reject_padding_and_shards_and_survive_replay(self) -> None:
        """Keep padding/shards on the old path and retain the right microbatch during replay."""
        item = EncoderWorkItem(0, 0, 3, 1, 0, 3, 0, 3, {})
        padded = EncoderSegment(item, 0, 3, 4, 0)
        sharded = EncoderSegment(item, 0, 2, 2, 0)
        for segment, mesh in ((padded, _OneRankMesh()),
                              (sharded, SimpleNamespace(size=lambda: 2))):
            context = EncoderAttentionContext((segment,), mesh, {}, frozenset())
            self.assertIsNone(context.unpadded_sequence_ends)
        first = EncoderAttentionContext((EncoderSegment(item, 0, 3, 3, 0),), _OneRankMesh(), {}, frozenset())
        self.assertEqual(first.unpadded_sequence_ends, (3,))
        with activate_encoder_attention(first):
            _, replay = encoder_attention_checkpoint_contexts()
        other = EncoderAttentionContext((EncoderSegment(None, 0, 1, 1, 0),), _OneRankMesh(), {}, frozenset())
        with activate_encoder_attention(other):
            self.assertEqual(current_encoder_attention_context().unpadded_sequence_ends, (1,))
            with replay:
                self.assertEqual(current_encoder_attention_context().unpadded_sequence_ends, (3,))
