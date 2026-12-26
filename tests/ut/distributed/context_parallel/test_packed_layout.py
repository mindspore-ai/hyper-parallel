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
"""CPU checks for document-aware input ownership and gathered KV addresses."""

import unittest
from dataclasses import replace

import torch

from hyper_parallel.data.batching.get_batch import TextParallelBatch
from hyper_parallel.data.batching.runtime_input import PackedAttentionRuntime
from hyper_parallel.data.parallel import DataLoaderParallelContext
from hyper_parallel.distributed.context_parallel.packed_layout import (
    _SelectPackedKV, build_packed_cp_layout,
)
from hyper_parallel.distributed.context_parallel.query_balance import QueryTask


class TestPackedCPLayout(unittest.TestCase):
    """Check physical selection against the original document coordinates."""

    def test_prefixes_and_repeated_key_gradients(self) -> None:
        """Feature: Packed KV selection.
        Description: Compare selected prefixes and accumulated gradients with document order.
        Expectation: Short fragments, an incomplete block round and mirrored pairs share one gather order.
        """
        bounds = (0, 1, 23, 28, 32)
        for mode in ("zigzag", "greedy", "hybrid", "adaptive"):
            with self.subTest(mode=mode):
                width = None if mode == "zigzag" else 2
                layouts = [build_packed_cp_layout(bounds, 4, rank, mode=mode, block_size=width, device="cpu")
                           for rank in range(4)]
                keys = torch.arange(32, dtype=torch.float64, requires_grad=True)
                rows = torch.cat([layout.local_token_indices for layout in layouts])
                torch.testing.assert_close(rows.sort().values, torch.arange(32))
                gathered = keys.index_select(0, rows)
                expected_grad = torch.zeros_like(keys)
                outputs = []
                for layout in layouts:
                    self.assertEqual(layout.local_token_indices.numel(), 8)
                    self.assertEqual(layout.q_ends[-1], 8)
                    actual = layout.select_kv(gathered.unsqueeze(0)).squeeze(0)
                    self.assertEqual(layout.unique_kv, layout.kv_indices.unique().numel() == actual.numel())
                    outputs.append(actual)
                    q_start = kv_start = 0
                    for task, q_end, kv_end in zip(layout.tasks, layout.q_ends, layout.kv_ends, strict=True):
                        begin = bounds[task.document]
                        self.assertLessEqual(begin + task.end, bounds[task.document + 1])
                        self.assertEqual(layout.local_token_indices[q_start:q_end].tolist(),
                                         list(range(begin + task.start, begin + task.end)))
                        torch.testing.assert_close(actual[kv_start:kv_end], keys[begin:begin + task.end])
                        expected_grad[begin:begin + task.end] += 1
                        q_start, kv_start = q_end, kv_end
                torch.cat(outputs).sum().backward()
                torch.testing.assert_close(keys.grad, expected_grad)

    def test_ulysses_peer_strips_and_document_positions(self) -> None:
        """Feature: Ulysses input layout.
        Description: Concatenate input strips and compare local document positions.
        Expectation: An inner head exchange reconstructs each logical worker's original Q order.
        """
        bounds = (0, 1, 23, 28, 32)
        positions = torch.cat([torch.arange(b - a) for a, b in zip(bounds, bounds[1:])])
        for peers in (2, 4):
            adapter = PackedAttentionRuntime(cp_load_balance="hybrid", block_size=2, ulysses_cp_size=peers)
            layouts = [adapter.build_cp_layout(
                bounds, DataLoaderParallelContext(cp_rank=r, cp_world_size=4), "cpu") for r in range(4)]
            physical = torch.cat([layout.local_token_indices for layout in layouts])
            torch.testing.assert_close(physical.sort().values, torch.arange(32))
            for rank, layout in enumerate(layouts):
                rows = layout.local_token_indices
                torch.testing.assert_close(layout.position_ids(True)[0], positions[rows])
                self.assertEqual(layout.q_ends[-1], peers * 8)
                group = rank // peers
                task_rows = torch.cat([torch.arange(bounds[t.document] + t.start, bounds[t.document] + t.end)
                                       for t in layout.tasks])
                torch.testing.assert_close(task_rows, physical.chunk(4 // peers)[group])
                expected = torch.cat([torch.arange(bounds[t.document], bounds[t.document] + t.end)
                                      for t in layout.tasks])
                torch.testing.assert_close(layout.select_kv(physical[None])[0], expected)
                layout.validate(rank, 4, torch.zeros(1, 8, 2), bounds)
        with self.assertRaisesRegex(ValueError, "Ulysses"):
            build_packed_cp_layout(bounds, 4, 0, mode="hybrid", device="cpu", ulysses_cp_size=3)

    def test_deterministic_prefix_gradients(self) -> None:
        """Feature: Deterministic prefix reduction.
        Description: Check gradient sums against independent indexed selection.
        Expectation: A worker may have unique addresses, or two or more nested prefixes.
        """
        counts = set()
        for bounds in ((0, 7, 32, 37, 64), (0, 9, 11, 23, 35, 52, 64), (0, 4, 8, 12, 16)):
            for rank in range(2):
                layout = build_packed_cp_layout(bounds, 2, rank, mode="greedy", block_size=4, device="cpu")
                indices = layout.kv_indices
                counts.add(int(torch.bincount(indices).max()))
                keys = torch.randn(1, bounds[-1], 3, dtype=torch.bfloat16, requires_grad=True)
                selected = _SelectPackedKV.apply(keys, indices, layout.gradient_runs)
                upstream = torch.randn_like(selected)
                selected.backward(upstream)
                expected = torch.zeros_like(keys, dtype=torch.float32).index_add_(1, indices, upstream.float())
                torch.testing.assert_close(keys.grad, expected.bfloat16(), atol=0, rtol=0)
        self.assertIn(1, counts)
        self.assertGreaterEqual(max(counts), 3)

    def test_adaptive_refines_heavy_tail_only_within_limits(self) -> None:
        """Feature: Adaptive allocation.
        Description: Compare base and candidate pairs, rows and segment counts.
        Expectation: Keep row counts fixed and only change allocation for a useful split.
        """
        for bounds, expected in (((0, 8, 24, 32), (68, 52)), ((0, 12, 24, 28, 32), (52, 52))):
            peaks = []
            for mode in ("hybrid", "adaptive"):
                layouts = [build_packed_cp_layout(bounds, 4, rank, mode=mode, block_size=4, device="cpu")
                           for rank in range(4)]
                self.assertEqual([layout.q_ends[-1] for layout in layouts], [8] * 4)
                peaks.append(max(sum((t.start + t.end + 1) * t.length // 2 for t in layout.tasks)
                                 for layout in layouts))
            self.assertEqual(tuple(peaks), expected)
        with self.assertRaisesRegex(ValueError, "hybrid"):
            PackedAttentionRuntime(cp_load_balance="adaptive", zigzag_min_length=8)

    @staticmethod
    def _runtime(rank, shifted=True):
        return TextParallelBatch(
            mesh_context=None, device="cpu", tokenizer=None, pp_shared_data=False, source_type="offline",
            data_config={"labels_are_shifted": shifted}, attention_mode="compressed", reset_position_ids=True,
            dataloader_context=DataLoaderParallelContext(cp_rank=rank, cp_world_size=2),
            runtime_input_adapter=PackedAttentionRuntime(cp_load_balance="hybrid", block_size=2),
        )

    def test_shift_before_selection_and_position_alignment(self) -> None:
        """Feature: Aligned labels and positions.
        Description: Run shifted and unshifted inputs on both CP ranks.
        Expectation: Shift once in source order, preserving existing ignores, positions and fractional supervision.
        """
        ids = torch.arange(16)[None]
        labels = ids.clone()
        labels[:, 11] = -100
        shifted = torch.cat([labels[:, 1:], torch.tensor([[-100]])], dim=1)
        mask = torch.arange(16, dtype=torch.float32)[None] / 16
        expected_mask = torch.cat([mask[:, 1:], torch.zeros(1, 1)], dim=1) * (shifted >= 0)
        for rank in range(2):
            batch = {"input_ids": ids, "labels": labels, "loss_mask": mask,
                     "cu_seq_lens": torch.tensor([[0, 11, 16, 16]])}
            model, loss = self._runtime(rank, shifted=False)(iter([batch]))
            layout = model["packed_cp_layout"]
            self.assertIs(model["cu_seq_lens_q"], layout.cu_seq_lens)
            self.assertIs(model["cu_seq_lens_k"], layout.cu_seq_lens)
            self.assertEqual(layout.cu_seq_lens, (0, 11, 16))
            rows = layout.local_token_indices
            positions = torch.cat([torch.arange(11), torch.arange(5)])[None]
            torch.testing.assert_close(model["position_ids"], positions[:, rows])
            torch.testing.assert_close(model["input_ids"], ids[:, rows])
            torch.testing.assert_close(model["shift_labels"], shifted[:, rows])
            torch.testing.assert_close(loss["loss_mask"], expected_mask[:, rows])
            batch.update(position_ids=ids + 99, shift_labels=shifted, loss_mask=expected_mask)
            model, loss = self._runtime(rank)(iter([batch]))
            torch.testing.assert_close(model["position_ids"], (ids + 99)[:, rows])
            torch.testing.assert_close(model["shift_labels"], shifted[:, rows])
            torch.testing.assert_close(loss["loss_mask"], expected_mask[:, rows])

    def test_addition_budget_counts_each_document_independently(self) -> None:
        """Feature: Bounded deterministic KV reduction.
        Description: Compare many shallow overlaps with one deeply nested document.
        Expectation: Equal addition counts share the same budget, and overflow skips run construction.
        """
        for count in (36, 37):
            layout = build_packed_cp_layout(tuple(range(0, 4 * count + 1, 4)), 2, 0, mode="zigzag", device="cpu")
            self.assertEqual(layout.extra_prefixes, count)
            self.assertEqual(layout.within_gradient_budget, count == 36)
            self.assertEqual(bool(layout.gradient_runs), count == 36)
            depth = 9 if count == 36 else 10
            nested = replace(layout, tasks=tuple(QueryTask(0, i * 2, i * 2 + 1) for i in range(depth)))
            self.assertEqual(nested.within_gradient_budget, depth == 9)
            self.assertEqual(bool(nested.gradient_runs), depth == 9)
        layout = build_packed_cp_layout(tuple(range(0, 145, 4)), 2, 0, mode="zigzag", device="cpu")
        keys = torch.zeros(1, 144, 2, dtype=torch.bfloat16, requires_grad=True)
        values = _SelectPackedKV.apply(keys, layout.kv_indices, layout.gradient_runs)
        grad = torch.randn_like(values)
        values.backward(grad)
        reference = torch.zeros_like(keys, dtype=torch.float32).index_add_(1, layout.kv_indices, grad.float())
        torch.testing.assert_close(keys.grad, reference.bfloat16(), rtol=0, atol=0)

    def test_multirow_offsets_and_targets(self) -> None:
        """Feature: Packed logical microbatches.
        Description: Compare global and per-row boundaries with repeated terminal offsets.
        Expectation: Each row terminates independently before sharding. Reject a missing row boundary.
        """
        ids = torch.arange(16).reshape(2, 8)
        shifted = torch.cat([ids[:, 1:], torch.full((2, 1), -100)], dim=1).reshape(1, -1)
        ends = (0, 3, 8, 10, 16)
        pos = torch.cat([torch.arange(n) for n in (3, 5, 2, 6)])[None]
        for offsets in (torch.tensor(ends), torch.tensor([[0, 3, 8, 8], [0, 2, 8, 8]])):
            for rank in range(2):
                batch = {"input_ids": ids, "labels": ids, "cu_seq_lens": offsets}
                result, loss = self._runtime(rank, shifted=False)(iter([batch]))
                rows = result["packed_cp_layout"].local_token_indices
                self.assertEqual(result["cu_seq_lens_q"], ends)
                self.assertEqual(loss["logical_batch_size"], 2)
                torch.testing.assert_close(result["position_ids"], pos[:, rows])
                torch.testing.assert_close(result["shift_labels"], shifted[:, rows])
        for offsets in (torch.tensor([0, 3, 10, 16]), torch.tensor([[0, 8, 8], [0, 8, 7]])):
            with self.assertRaises(ValueError):
                self._runtime(0)(iter([{"input_ids": ids, "labels": ids, "cu_seq_lens": offsets}]))

    def test_reject_invalid_input(self) -> None:
        """Feature: Packed input validation.
        Description: Try fractional offsets, padding and incompatible local shapes.
        Expectation: Never round a fractional boundary or fabricate rows to satisfy a shard budget.
        """
        ids = torch.arange(8)[None]
        base = {"input_ids": ids, "labels": ids, "cu_seq_lens": torch.tensor([0, 8])}
        for change in ({"cu_seq_lens": torch.tensor([0., 1.5, 8.])}, {"cu_seq_lens": torch.tensor([0, 7])},
                       {"input_ids": ids.repeat(2, 1)}, {"token_valid_mask": ids != 7}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self._runtime(0)(iter([{**base, **change}]))
        with self.assertRaises(ValueError):
            build_packed_cp_layout((0, 7), 2, 0, mode="zigzag", device="cpu")
