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
"""Independent host oracles for contiguous, neighbor-only attention."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from hyper_parallel.distributed.context_parallel import window_attention as swa


class TestWindowPlan(unittest.TestCase):
    """Check every document split of small chains against literal per-query visibility."""

    def test_all_document_splits(self) -> None:
        """Feature: One-hop routing.
        Description: Exhaust short document partitions and windows on up to four ranks.
        Expectation: Every rank agrees to reject multi-hop histories or sends exactly the missing rows.
        """
        length = 2
        for size in range(1, 5):
            total = length * size
            for cuts in range(1 << (total - 1)):
                ends = tuple(i for i in range(1, total) if cuts & (1 << (i - 1))) + (total,)
                doc = [i for i, (lo, hi) in enumerate(zip((0, *ends), ends)) for _ in range(lo, hi)]
                for window in (1, 2, 3, 4, total + 2):
                    needs = []
                    for start in range(0, total, length):
                        remote = {k for q in range(start, start + length) for k in range(start)
                                  if doc[k] == doc[q] and q - k < window}
                        needs.append(len(remote))
                    needs.append(0)
                    for rank in range(size):
                        args = (ends, 1, length, size, rank, window)
                        if max(needs) > length:
                            with self.assertRaisesRegex(ValueError, "more than one"):
                                swa.window_plan(*args)
                            continue
                        plan = swa.window_plan(*args)
                        row = plan.rows[0]
                        self.assertEqual((row.receive, row.send), tuple(needs[rank:rank + 2]))
                        self.assertEqual(plan.exchange, any(needs))
                        self.assertEqual(plan.key_ends[-1], length + needs[rank])

    def test_aligned_window_retains_the_wire_rows(self) -> None:
        """Feature: Local key alignment.
        Description: Compare complete and truncated halos with aligned and unaligned windows.
        Expectation: Only eligible segments gain one masked key and the communication counts stay unchanged.
        """
        plain = swa.window_plan((), 1, 256, 3, 1, 128)
        aligned = plain.align_full_window()
        self.assertEqual(plain.key_ends, (383,))
        self.assertEqual(aligned.key_ends, (384,))
        self.assertEqual(plain.rows, aligned.rows)
        self.assertIs(aligned.align_full_window(), aligned)
        for plan in (swa.window_plan((), 1, 256, 3, 0, 128),
                     swa.window_plan((230, 768), 1, 256, 3, 1, 128),
                     swa.window_plan((260, 768), 1, 256, 3, 1, 128),
                     swa.window_plan((), 1, 256, 3, 1, 127),
                     swa.window_plan((), 1, 256, 3, 1, 128, ((0, 511),))):
            self.assertIs(plan.align_full_window(), plan)
        bank = torch.randn(1, 256, 2, 4, requires_grad=True)
        halo = torch.randn(127, 2, 8, requires_grad=True)
        exchange = swa.WindowExchange(aligned, (bank, bank), SimpleNamespace(wait=lambda: halo))
        key, value = exchange.wait()
        self.assertEqual(key.shape[1], 384)
        torch.testing.assert_close(key[0, 0], torch.zeros_like(key[0, 0]))
        torch.testing.assert_close(key[0, 1:128], halo[..., :4])
        torch.testing.assert_close(value[0, 128:], bank[0])
        (key + value).sum().backward()
        torch.testing.assert_close(halo.grad, torch.ones_like(halo))
        torch.testing.assert_close(bank.grad, torch.full_like(bank, 2))

    def test_document_alignment_and_padding(self) -> None:
        """Feature: Document boundaries and padding.
        Description: Compact rows with leading, trailing and all padding and restore outputs.
        Expectation: History resets at document cuts and gradients flow only through valid rows.
        """
        plan = swa.window_plan((5, 18, 32), 1, 8, 4, 2, 5)
        self.assertEqual(plan.query_ends, (2, 8))
        self.assertEqual(plan.key_ends, (6, 12))
        mask = torch.tensor([[0, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
        ranges = swa.valid_token_ranges(mask)
        self.assertEqual(ranges, ((1, 4), (0, 2), (0, 0)))
        plan = swa.window_plan((), 3, 2, 2, 1, 3, ranges)
        self.assertEqual(plan.key_ends, (3,))
        tensor = torch.ones(3, 2, 1, 1, requires_grad=True)
        restored = plan.restore(plan.compact(tensor))
        restored.sum().backward()
        torch.testing.assert_close(tensor.grad[:, :, 0, 0], mask[:, 2:].float())

    def test_reject_lost_semantics(self) -> None:
        """Feature: Window input validation.
        Description: Try invalid widths before and after warming the cache, masks with holes and cross-row cuts.
        Expectation: Invalid requests fail before communication even when a valid width was cached.
        """
        with self.assertRaisesRegex(ValueError, "interior"):
            swa.valid_token_ranges(torch.tensor([[True, False, True]]))
        with self.assertRaisesRegex(ValueError, "within each row"):
            swa.window_plan((3, 8), 2, 2, 2, 0, 2)
        context = SimpleNamespace(size=2, rank=0)
        for operation, args in ((swa.sliding_window_halos, ((0, 4), 2, 2)),
                                (swa.window_plan, ((), 1, 2, 2, 0))):
            operation(*args, 1)
            for invalid in (True, 1.0):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    operation(*args, invalid)
        for window in (True, 0, -1, 1.5, None):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                swa.plan_window_inputs(context, (1, 2), None, window, None, {})
        for mask in (torch.ones(4, 4, dtype=torch.bool), torch.zeros(1, 4), torch.ones(1, 2, dtype=torch.bool)):
            with self.assertRaises(ValueError):
                swa.plan_window_inputs(context, (1, 2), None, 2, mask, {})

    def test_group_order_is_independent_of_sequence_order(self) -> None:
        """Feature: CP mesh ordering.
        Description: Map a non-monotonic sequence order onto the process group.
        Expectation: Only the predecessor and successor have nonzero splits at their group indices.
        """
        mesh = SimpleNamespace(rank_list=(6, 1, 4, 2), get_local_rank=lambda: 1, size=lambda: 4, get_group=object)
        with patch.object(swa.dist, "get_process_group_ranks", return_value=(1, 2, 4, 6)):
            group = swa.NeighborGroup(mesh)
        self.assertEqual((group.source, group.destination), (6, 4))
        with patch.object(swa, "differentiable_all_to_all_single_async") as exchange:
            group.launch(torch.zeros(3, 8), 2, "window_a2av")
        self.assertEqual(exchange.call_args.args[1:3], ([0, 0, 3, 0], [0, 0, 0, 2]))

    def test_native_a2av_waits_on_consumption_and_reverses_splits(self) -> None:
        """Feature: Native async AllToAllV.
        Description: Mock completion on send-only, receive-only, empty and two-sided ranks.
        Expectation: Wait happens on consumption and backward swaps the split lists.
        """
        mesh = SimpleNamespace(rank_list=(6, 1, 4, 2), get_local_rank=lambda: 1, size=lambda: 4, get_group=object)
        with patch.object(swa.dist, "get_process_group_ranks", return_value=(1, 2, 4, 6)):
            group = swa.NeighborGroup(mesh, native_a2av=True)
        with self.assertRaisesRegex(TypeError, "swa_a2av_native"):
            swa.NeighborGroup(mesh, native_a2av="false")
        for sent, received in ((3, 2), (2, 0), (0, 2), (0, 0)):
            calls = []

            def post(target: torch.Tensor, source: torch.Tensor, *, input_split_sizes: list[int],
                     output_split_sizes: list[int], group: object, async_op: bool) -> SimpleNamespace:
                """Record the posted split sizes without materializing a result.

                Args:
                    target: Receive buffer.
                    source: Send buffer.
                    input_split_sizes: Rows sent per peer.
                    output_split_sizes: Rows received per peer.
                    group: Process group for the transfer.
                    async_op: Whether to defer completion.
                """
                self.assertIsNotNone(group)
                self.assertTrue(async_op)
                self.assertEqual(source.shape[0], sum(input_split_sizes))
                self.assertEqual(target.shape[0], sum(output_split_sizes))
                calls.append((input_split_sizes, output_split_sizes))

                def finish() -> None:
                    """Materialize this fake transfer only at the explicit wait."""
                    target.fill_(7)
                    calls.append("wait")

                return SimpleNamespace(wait=finish)

            with patch.object(swa.dist, "all_to_all_single", side_effect=post):
                x = torch.zeros(sent, 4, requires_grad=True)
                pending = group.launch(x, received, "window_a2av")
                inputs, outputs = [0, 0, sent, 0], [0, 0, 0, received]
                self.assertEqual(calls, [(inputs, outputs)])
                value = pending.wait()
                self.assertEqual(calls[-1], "wait")
                torch.testing.assert_close(value, torch.full_like(value, 7))
                value.sum().backward()
                self.assertEqual(calls, [(inputs, outputs), "wait", (outputs, inputs), "wait"])
                torch.testing.assert_close(x.grad, torch.full_like(x, 7))

    def test_send_only_reuses_banks_and_retains_remote_gradient(self) -> None:
        """Feature: Local window banks with no incoming rows.
        Description: Simulate a send-only first rank and return a gradient for its transmitted tail.
        Expectation: Local storage is reused and both banks get the remote contribution.
        """
        plan = swa.window_plan((8,), 1, 4, 2, 0, 3)
        for compact in (False, True):
            banks = tuple(torch.randn(1, 4, 1, width, requires_grad=True) for width in (3, 1))
            message = torch.cat([bank[0, -2:] for bank in banks], -1)

            def reverse(send: torch.Tensor, receive: torch.Tensor) -> tuple:
                """Simulate the remote tail gradient.

                Args:
                    send: Empty outgoing gradient.
                    receive: Remote contribution to the local tail.
                """
                self.assertEqual(send.shape, (0, 1, 4))
                receive.fill_(2)
                return ()

            pending = swa._PendingRows(message, message[:0].detach(), ((), reverse))
            values = swa.WindowExchange(plan, banks, pending, compact).wait()
            for value, bank in zip(values, banks):
                self.assertEqual(value.data_ptr(), bank.data_ptr())
            sum(value.sum() for value in values).backward()
            for bank in banks:
                expected = torch.ones_like(bank)
                expected[:, -2:] += 2
                torch.testing.assert_close(bank.grad, expected)

    def test_single_row_restore_preserves_valid_gradients(self) -> None:
        """Feature: Single-row restoration.
        Description: Differentiate the round trip for partially and fully padded rows.
        Expectation: Batch shape is preserved and valid positions alone receive gradients.
        """
        for low, high in ((0, 5), (2, 8), (2, 6), (0, 0), (0, 8)):
            plan = swa.window_plan((), 1, 8, 1, 0, 4, ((low, high),))
            x = torch.randn(1, 8, 2, 4, requires_grad=True)
            restored = plan.restore(plan.compact(x))
            mask = torch.zeros_like(x)
            mask[:, low:high] = 1
            torch.testing.assert_close(restored, x * mask)
            restored.sum().backward()
            torch.testing.assert_close(x.grad, mask)
