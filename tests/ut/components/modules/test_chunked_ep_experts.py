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
"""Dynamic routes, uneven chunks and both expert probability placements."""

from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch
from torch.utils.checkpoint import checkpoint

from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.ep.ep_grouped_experts import EPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from hyper_parallel.distributed.expert_parallel.ep_context import EPContext


def _mesh(size):
    mesh = MagicMock(ndim=1)
    mesh.size.return_value = size
    mesh.get_local_rank.return_value = 0
    return mesh


class TestChunkedEP(TestCase):
    """Check scheduling and numerical equivalence independent of the transport backend."""

    def test_model_family(self) -> None:
        """Expose chunks only for the EP implementation that owns the split protocol."""
        config = GroupedExpertsConfig(4, 6, 8, num_layers=1)
        model = GroupedExperts(config=config, dispatch_chunks=3, context={"ep_size": 2})
        self.assertIsInstance(model, EPGroupedExperts)
        self.assertEqual(model.dispatch_chunks, 3)
        for invalid in [0, True, -1, 1.5]:
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "dispatch_chunks"):
                GroupedExperts(config=config, dispatch_chunks=invalid, context={"ep_size": 2})
        with self.assertRaisesRegex(ValueError, "ordinary EP"):
            GroupedExperts(config=config, dispatch_chunks=2)

    def test_one_split_exchange(self) -> None:
        """Each peer receives its own count for every chunk, even with empty sources."""
        ctx = EPContext(_mesh(2), num_experts=4)
        ids = torch.tensor([[1, 0], [2, 3], [2, 0]])
        incoming = torch.tensor([[2, 0, 1, 0, 1], [1, 2, 0, 0, 1]])
        with patch("hyper_parallel.distributed.expert_parallel.ep_context.ep_exchange_counts",
                   return_value=incoming) as exchange:
            splits = ctx.chunk_splits(ids.tensor_split(4), True)
            exchange.assert_called_once()
            self.assertEqual(exchange.call_args.args[0].tolist(), [[2, 0, 1, 0, 1], [0, 2, 1, 0, 1]])
            self.assertEqual(splits, [([2, 0], [2, 1]), ([0, 2], [0, 2]), ([1, 1], [1, 0]), ([0, 0], [0, 0])])
            incoming[0, -1] = 0
            with self.assertRaisesRegex(ValueError, "agree"):
                ctx.chunk_splits(ids.tensor_split(4), True)

    def test_ragged_gradients_and_replay(self) -> None:
        """Compare against the standard unchunked module including duplicate and empty expert routes."""
        for mode in ("before_fc2", "output"):
            for chunks in (2, 3, 8):
                with self.subTest(mode=mode, chunks=chunks):
                    self._compare(mode, chunks)

    def test_schedule_lookahead(self) -> None:
        """Start one future dispatch before consuming the current chunk, without re-entering the module."""
        config = GroupedExpertsConfig(4, 6, 8, num_layers=1)
        model = EPGroupedExperts(config=config, dispatch_chunks=3)
        ctx = EPContext(_mesh(1), num_experts=4)
        model.ep_context = ctx
        calls = MagicMock()
        for name in ("begin_dispatch", "finish_dispatch", "combine"):
            wrapped = MagicMock(wraps=getattr(ctx, name))
            calls.attach_mock(wrapped, name)
            setattr(ctx, name, wrapped)
        entered = MagicMock(return_value=None)
        model.register_forward_pre_hook(entered)
        ids = torch.tensor([[3, 1], [1, 0], [2, 0], [1, 3]])
        model(torch.randn(4, 6), ids, torch.rand(4, 2))
        entered.assert_called_once()
        self.assertEqual([call[0] for call in calls.mock_calls], [
            "begin_dispatch", "begin_dispatch", "finish_dispatch", "combine",
            "begin_dispatch", "finish_dispatch", "combine", "finish_dispatch", "combine",
        ])
        for call in calls.begin_dispatch.call_args_list + calls.combine.call_args_list:
            self.assertTrue(call.kwargs["defer_wait"])

    def _compare(self, mode, chunks):
        config = GroupedExpertsConfig(4, 6, 8, num_layers=1, routing_weight_mode=mode)
        model = EPGroupedExperts(config=config, dispatch_chunks=chunks).double()
        model.ep_context = EPContext(_mesh(1), num_experts=4)
        ids = torch.tensor([[3, 0], [0, 3], [1, 0], [3, 1], [1, 1]])
        tokens = torch.randn(1, 5, 6, dtype=torch.float64, requires_grad=True)
        probs = torch.randn(5, 2, dtype=torch.float64, requires_grad=True)
        args = (tokens, probs, model.gate_up_proj, model.down_proj)
        grad = torch.randn_like(tokens)
        actual = checkpoint(model, tokens, ids, probs, use_reentrant=False)
        grads = torch.autograd.grad(actual, args, grad)
        model.dispatch_chunks = 1
        expected = model(tokens, ids, probs)
        torch.testing.assert_close(actual, expected)
        for left, right in zip(grads, torch.autograd.grad(expected, args, grad)):
            torch.testing.assert_close(left, right)
