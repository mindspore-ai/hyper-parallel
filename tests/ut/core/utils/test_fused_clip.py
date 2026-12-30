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
"""Regression tests for token normalization and gradient clipping."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from hyper_parallel.core.utils.clip_grad import GradClipCache, gradient_spans, clip_grad_norm_
from hyper_parallel.trainer.base import BaseTrainer


class TestGradientSpans(unittest.TestCase):
    """Adjacency, gaps, empty shards and mixed dtypes."""

    def test_merges_adjacent_ranges(self):
        x = torch.arange(128).bfloat16()
        a, b, _, c, d = x.split([32, 16, 32, 24, 24])
        compact = list(gradient_spans([c, a, d, b, b[:0]]))
        self.assertEqual(sum(t.numel() == 0 for t in compact), 1)
        merged = [t for t in compact if t.numel()]
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].numel(), 48)
        self.assertEqual(merged[1].numel(), 48)
        self.assertTrue(torch.equal(merged[0], x[:48]))
        self.assertTrue(torch.equal(merged[1], x[80:]))

    def test_non_contiguous_and_gap_fall_back(self):
        x = torch.arange(64, dtype=torch.float32)
        left = x[:16]
        right = x[32:48]
        transposed = x[:16].view(4, 4).t()
        compact = list(gradient_spans([left, right, transposed]))
        self.assertEqual(len(compact), 3)
        self.assertIs(compact[0], transposed)
        self.assertTrue(torch.equal(compact[1], left))
        self.assertTrue(torch.equal(compact[2], right))


class TestFusedClip(unittest.TestCase):
    """Check per-update scaling with clipping on and off."""

    def test_divisor_consumed_once(self):
        model = torch.nn.Linear(1, 1, bias=False)
        trainer = SimpleNamespace(
            config=SimpleNamespace(training=SimpleNamespace(max_grad_norm=1.0)),
            _grad_clip_cache=GradClipCache(), loss_names=("foundation_loss",),
            graph_pipeline_enabled=False, model=model, _optimizer_needs_layouts=False,
            _loss_denominator=lambda: 4.0, pipeline_runtime=None,
            model_integration=Mock(runtime_enabled=False), validate_fsdp_runtime_before_optimizer=Mock(),
        )
        trainer.loss_normalize = BaseTrainer.loss_normalize.__get__(trainer)
        trainer.clip_grad_norm = BaseTrainer.clip_grad_norm.__get__(trainer)
        for limit in (0.0, 0.0, 1.0, 4.0, 0.0):
            trainer.config.training.max_grad_norm = limit
            model.weight.grad = torch.full_like(model.weight, 12.0)
            metrics = {"foundation_loss": 12.0}
            loss, norm = BaseTrainer.prepare_optimizer_step(trainer, 12.0, metrics)
            self.assertEqual(loss, 3.0)
            self.assertEqual(metrics["foundation_loss"], 3.0)
            if limit:
                self.assertAlmostEqual(float(norm), 3.0, places=5)
            expected = 1.0 if limit == 1.0 else 3.0
            torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, expected))

    def test_bf16_rounding_matches_two_separate_operations(self):
        """Do not fold normalization into a single BF16 multiplication."""
        values = torch.arange(1, 129, dtype=torch.bfloat16)
        gradients = list(values.clone().split([21, 107]))
        reference = values.clone()
        for piece in gradient_spans(gradients):
            piece.div_(13.0)
        reference.div_(13.0)
        torch.testing.assert_close(torch.cat(gradients), reference, rtol=0, atol=0)
        coefficient = torch.tensor(0.085, dtype=torch.bfloat16)
        for piece in gradient_spans(gradients):
            piece.mul_(coefficient)
        torch.testing.assert_close(torch.cat(gradients), reference.mul_(coefficient), rtol=0, atol=0)

    def test_cache_instances_are_independent(self):
        first, second = GradClipCache(), GradClipCache()
        first.groups["key"] = (1,)
        first.reductions["key"] = (2,)
        self.assertFalse(second.groups)
        self.assertFalse(second.reductions)
