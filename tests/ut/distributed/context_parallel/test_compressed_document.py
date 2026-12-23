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
"""CPU coverage for compressed block ownership and compact all-gather gradients."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn import functional

from hyper_parallel.distributed.context_parallel.compressed_document import (
    aligned_compression_plan, document_compression_plan, launch_compressed_bank,
)


class TestCompressionPlan(unittest.TestCase):
    """Check ownership independently of interval planning."""

    def test_aligned_grid_matches_document_plan(self):
        """Feature: Graph CP compression across shards.
        Description: Compare equal shards that split compressed blocks, including empty owners.
        Expectation: Block ownership and boundary transfers agree with eager planning for every rank.
        """
        for size, ratio, local in ((2, 2, 63), (4, 4, 5), (4, 4, 1)):
            for rank in range(size):
                with self.subTest(size=size, ratio=ratio, local=local, rank=rank):
                    expected = document_compression_plan((0, size * local), ratio, local, size, rank)
                    self.assertEqual(aligned_compression_plan(ratio, local, size, rank), expected)

    def test_block_can_cross_multiple_shards(self):
        """
        Feature: Natural document compression across CP shards.
        Description: Include short documents and shards narrower than a complete block.
        Expectation: Only the rank holding a block's last token produces its key.
        """
        boundaries = (0, 1, 8, 10, 16)
        for ratio in (2, 4):
            blocks = [row for first, end in zip(boundaries, boundaries[1:])
                      for row in range(first, end - ratio + 1, ratio)]
            for local in (1, 2, 4, 8):
                size = boundaries[-1] // local
                for rank in range(size):
                    plan = document_compression_plan(boundaries, ratio, local, size, rank)
                    expected = [row for row in blocks if (row + ratio - 1) // local == rank]
                    actual = [start + i * ratio for start, count in plan.local_blocks for i in range(count)]
                    self.assertEqual(actual, expected)
                    self.assertEqual(plan.counts[rank], len(expected))
                    self.assertEqual(plan.route.global_start, min([rank * local, *expected]))


class TestCompactBankGather(unittest.TestCase):
    """De-padding must return each gradient once and discard padded rows."""

    def test_symbolic_compaction_backward(self):
        """Feature: Uneven CP block ownership.
        Description: Replay a compact bank and its gradient with different per-rank capacities.
        Expectation: The padding between owners is skipped and receives zero gradient.
        """
        def compact(bank):
            capacity = bank.shape[1] // 2
            handle = SimpleNamespace(wait=lambda: bank)
            pending = launch_compressed_bank(bank[:, :capacity], (capacity - 1, capacity), lambda *_: handle)
            output = pending.wait()
            return output, torch.autograd.grad(output.sum(), bank)[0]

        with patch("hyper_parallel.distributed.context_parallel.compressed_document._is_tracing_or_compiling",
                   return_value=True):
            traced = make_fx(compact, tracing_mode="symbolic")(torch.randn(1, 64, 4, requires_grad=True))
        for capacity in (32, 24, 28):
            bank = torch.randn(1, 2 * capacity, 4)
            output, grad = traced(bank)
            expected = torch.cat((bank[:, :capacity - 1], bank[:, capacity:]), dim=1)
            torch.testing.assert_close(output, expected)
            expected_grad = torch.ones_like(bank)
            expected_grad[:, capacity - 1] = 0
            torch.testing.assert_close(grad, expected_grad)

    def test_uneven_owners_and_noncontiguous_gradient(self):
        """Match independent owner banks, including empty owners and BF16 gradients."""
        for counts in ((3, 0, 2, 1), (1, 0, 1, 1)):
            for batch, dtype in ((1, torch.bfloat16), (2, torch.bfloat16), (2, torch.float32)):
                with self.subTest(counts=counts, batch=batch, dtype=dtype):
                    capacity = max(counts)
                    banks = [torch.arange(batch * count * 4, dtype=dtype).reshape(batch, count, 4)
                             .requires_grad_() for count in counts]
                    references = [value.detach().clone().requires_grad_() for value in banks]
                    rank = 1
                    plan = replace(document_compression_plan((0, 8), 2, 2, 4, rank), counts=counts)
                    padded = [functional.pad(bank, (0, 0, 0, capacity - count))
                              for bank, count in zip(banks, counts)]
                    gathered = torch.cat(padded, dim=1)
                    gathered.retain_grad()
                    handle = Mock()
                    handle.wait.return_value = gathered
                    context = SimpleNamespace(launch=Mock(return_value=handle))
                    pending = launch_compressed_bank(banks[rank], plan.counts, context.launch)
                    handle.wait.assert_not_called()
                    actual = pending.wait()
                    handle.wait.assert_called_once_with()
                    torch.testing.assert_close(context.launch.call_args.args[0], padded[rank], rtol=0, atol=0)
                    self.assertEqual(context.launch.call_args.args[1], 1)
                    expected = torch.cat(references, dim=1)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    gradient = torch.arange(actual.numel() * 2, dtype=torch.float32).reshape(
                        batch, sum(counts), 8).to(dtype)[..., ::2]
                    self.assertFalse(gradient.is_contiguous())
                    # Two consumers exercise accumulation before the compaction inverse.
                    (actual + actual).backward(gradient)
                    (expected + expected).backward(gradient)
                    for bank, reference in zip(banks, references):
                        torch.testing.assert_close(bank.grad, reference.grad, rtol=0, atol=0)
                    for owner, count in enumerate(counts):
                        padding = gathered.grad[:, owner * capacity + count:(owner + 1) * capacity]
                        torch.testing.assert_close(padding, torch.zeros_like(padding), rtol=0, atol=0)

    def test_equal_and_empty_owners_keep_fast_paths(self):
        """Equal capacities need no compaction; all-empty banks need no communication."""
        for count in (0, 2):
            with self.subTest(count=count):
                bank = torch.ones(1, count, 4, requires_grad=True)
                plan = replace(document_compression_plan((0, 8), 2, 2, 4, 0), counts=(count,) * 4)
                gathered = bank.repeat(1, 4, 1)
                handle = Mock()
                handle.wait.return_value = gathered
                context = SimpleNamespace(launch=Mock(return_value=handle))
                actual = launch_compressed_bank(bank, plan.counts, context.launch).wait()
                self.assertIs(actual, gathered if count else bank)
                if count:
                    context.launch.assert_called_once_with(bank, 1)
                else:
                    context.launch.assert_not_called()
                actual.sum().backward()
                torch.testing.assert_close(bank.grad, torch.full_like(bank, 4), rtol=0, atol=0)
