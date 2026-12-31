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
"""Local dense gradient coverage for Host Engram in level-1 dry run."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.components.modules.engram import host_state
from hyper_parallel.core.utils import clip_grad
from hyper_parallel.tools.dryrun.runtime_patches import dry_run_patches


class TestDryRunNormShardPlan(unittest.TestCase):
    """Check local validation, clipping and isolation from regular training."""

    def test_only_local_dense_gradients_contribute(self):
        """Keep local gradient work on a nonzero rank without gathering absent peers."""
        model = nn.Module()
        model.lm_head = nn.Linear(2, 1, bias=False)
        model.lm_head.weight.grad = torch.tensor([[3., 4.]])
        model.external = nn.Parameter(torch.ones(1))
        model.frozen = nn.Parameter(torch.ones(1), requires_grad=False)
        original = host_state.build_norm_shard_plan
        with dry_run_patches(), \
                patch.object(clip_grad.dist, "is_initialized", return_value=True), \
                patch.object(clip_grad.dist, "get_rank", return_value=1), \
                patch.object(clip_grad.dist, "all_gather_object", side_effect=AssertionError("unexpected gather")), \
                patch.object(clip_grad, "_norm_coverage", return_value=((2, 2), ((1, 2), (0, 2)))) as coverage:
            plan = host_state.build_norm_shard_plan(model, [model.external], SimpleNamespace(device_mesh=None))
            coverage.assert_called_once_with(model.lm_head.weight)
            self.assertEqual(plan.representatives, {"lm_head.weight": True})
            self.assertEqual(plan.replica_ranks, {"lm_head.weight": (1,)})
            squared, refs = clip_grad.dense_grad_norm_sq_and_refs(model, [model.external], plan, None)
            self.assertEqual(squared.item(), 25.)
            clip_grad.scale_grad_refs_(refs, torch.tensor(0.5))
            torch.testing.assert_close(model.lm_head.weight.grad, torch.tensor([[1.5, 2.]]))
        self.assertIs(host_state.build_norm_shard_plan, original)
        self.assertIs(clip_grad.build_norm_shard_plan, original)

    def test_stale_plan_still_fails(self):
        """A cached plan must detect changed parameter names before computing norms."""
        model = nn.Linear(2, 1)
        with dry_run_patches(), patch.object(clip_grad.dist, "is_initialized", return_value=True), \
                patch.object(clip_grad.dist, "get_rank", return_value=0):
            plan = host_state.build_norm_shard_plan(model, [], None)
            model.bias.requires_grad_(False)
            with self.assertRaisesRegex(ValueError, "Dense parameter names changed"):
                clip_grad.dense_grad_norm_sq_and_refs(model, [], plan, None)

    def test_invalid_local_layout_still_fails(self):
        """A malformed local shard must fail even when peer checks are unavailable."""
        with self.assertRaisesRegex(ValueError, "bad local slice"), dry_run_patches(), \
                patch.object(clip_grad, "_norm_coverage", side_effect=ValueError("bad local slice")):
            host_state.build_norm_shard_plan(nn.Linear(2, 1), [], None)
