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
"""Tests for delayed weight gradients of the shared MTP embedding."""

import unittest

import torch
from torch import nn

from hyper_parallel.components.modules import DeferredMTPEmbedding, MTPLayer, MultiTokenPrediction


class TestDeferredMTPEmbedding(unittest.TestCase):
    """Compare paired lookups with native embedding and check the lifetime of each pair."""

    def test_paired_lookup_matches_native(self) -> None:
        """Keep repeated indices, padding, gradient order and precision across microbatches."""
        for dtype in (torch.float32, torch.bfloat16):
            for padding in (None, 0):
                with self.subTest(dtype=dtype, padding=padding):
                    self._compare_gradients(dtype, padding)

    def _compare_gradients(self, dtype: torch.dtype, padding: int | None) -> None:
        model = DeferredMTPEmbedding(12, 5, padding_idx=padding, dtype=dtype)
        native = nn.Embedding(12, 5, padding_idx=padding, dtype=dtype)
        native.load_state_dict(model.state_dict())
        ids = torch.tensor([[0, 2, 2, 4]])
        future = torch.tensor([[4, 0, 2, 4]], dtype=torch.int32)
        for _ in range(2):
            ref, aux = native(ids), native(future)
            left, right = torch.randn_like(ref), torch.randn_like(aux)
            # A training microbatch contributes one combined gradient to the accumulator.
            torch.autograd.backward((ref, aux), (left, right))
            before = None if model.weight.grad is None else model.weight.grad.clone()
            with model.defer_mtp_gradient():
                main, mtp = model(ids), model(future)
                torch.testing.assert_close(main, ref)
                torch.testing.assert_close(mtp, aux)
                mtp.backward(right)
                torch.testing.assert_close(model.weight.grad, before, rtol=0, atol=0)
                # A deferred gradient must not alias reusable upstream buffers.
                right.zero_()
                main.backward(left)
            torch.testing.assert_close(model.weight.grad, native.weight.grad, rtol=0, atol=0)

    def test_shared_mtp_loss(self) -> None:
        """Run one public MTP layer and the trunk through a single backward."""
        embedding = DeferredMTPEmbedding(12, 4)
        mtp = MultiTokenPrediction([MTPLayer(4, nn.Identity())])
        tokens = torch.tensor([[1, 4, 4, 3], [2, 2, 1, 4]])

        def loss() -> torch.Tensor:
            hidden = embedding(tokens).square()
            output = mtp(hidden, tokens, embedding=embedding)
            return hidden.sum() + output.hidden_states[0].sum()

        loss().backward()
        reference = embedding.weight.grad.clone()
        embedding.zero_grad()
        with embedding.defer_mtp_gradient():
            loss().backward()
        torch.testing.assert_close(embedding.weight.grad, reference, rtol=0, atol=0)

    def test_pair_guards_and_recovery(self) -> None:
        """Reject incomplete, reordered, replayed or overlapping lookups and clear pending state."""
        model = DeferredMTPEmbedding(12, 5)
        ids = torch.tensor([1, 1, 2])
        with self.assertRaisesRegex(RuntimeError, "Incomplete"), model.defer_mtp_gradient():
            model(ids)
            model(ids).sum().backward()
        with self.assertRaisesRegex(RuntimeError, "before the main"), model.defer_mtp_gradient():
            main = model(ids)
            model(ids)
            main.sum().backward()
        with self.assertRaisesRegex(RuntimeError, "exactly two"), model.defer_mtp_gradient():
            for _ in range(3):
                model(ids)
        with self.assertRaisesRegex(RuntimeError, "overlap"), model.defer_mtp_gradient(), model.defer_mtp_gradient():
            pass
        model(ids).sum().backward()
        torch.testing.assert_close(model.weight.grad[1], torch.full((5,), 2.0))

    def test_unsupported_options(self) -> None:
        """Only trainable dense lookups with native per-row aggregation can be paired."""
        for options in ({"sparse": True}, {"scale_grad_by_freq": True}, {"max_norm": 1.0}):
            model = DeferredMTPEmbedding(12, 5, **options)
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "dense"), model.defer_mtp_gradient():
                pass
        model = DeferredMTPEmbedding(12, 5)
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "training"), model.defer_mtp_gradient():
            pass
