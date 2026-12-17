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
"""Hardware-free checks for bounded ordinary TND addressing."""

import unittest
from unittest.mock import patch

import torch

from hyper_parallel.components.functional import lightning_indexer as indexer
from hyper_parallel.components.functional.sparse_flash_mla import csa_tnd_plan


class TestIndexerPacking(unittest.TestCase):
    """Test TND packing, query coverage and TopK IDs independently of native kernels."""

    def tearDown(self) -> None:
        """Do not retain this test's cache entries across other tests."""
        indexer._tnd_key_rows.cache_clear()
        indexer._tnd_key_plan.cache_clear()
        indexer._tnd_indexer_metadata.cache_clear()

    def test_tnd_packing_reuses_addresses_but_not_key_values(self):
        """Feature: Ordinary TND prefix packing.

        Description: Repeated and reordered prefixes reuse only their addresses,
            including when the first preparation occurs in inference mode.
        Expectation: Updated keys remain visible and consecutive ranges stay views.
        """
        bank = torch.arange(128 * 8).reshape(1, 128, 8)
        plan = csa_tnd_plan(((0, 2, 32, 60, 0), (2, 4, 5, 20, 0), (4, 6, 32, 75, 0)), 1)
        with torch.inference_mode():
            packed = indexer._pack_tnd_key(plan, bank)
        torch.testing.assert_close(packed, plan.key(bank), rtol=0, atol=0)
        packing = indexer._tnd_key_plan(plan.k_ranges)
        rows = indexer._tnd_key_rows().get(packing, bank.device)
        self.assertFalse(rows.is_inference())
        self.assertIs(rows, indexer._tnd_key_rows().get(packing, bank.device))
        bank.add_(19)
        torch.testing.assert_close(indexer._pack_tnd_key(plan, bank), plan.key(bank), rtol=0, atol=0)
        indexer._tnd_key_rows.cache_clear()
        consecutive = csa_tnd_plan(((0, 2, 10, 40, 0), (2, 4, 40, 60, 0)), 1)
        view = indexer._pack_tnd_key(consecutive, bank)
        self.assertEqual(view.data_ptr(), bank[:, 10:60].data_ptr())
        self.assertEqual(indexer._tnd_key_rows().retained_bytes, 0)

    def test_query_coverage_preserves_gaps_and_gradients(self):
        """
        Feature: TND query packing with zero-length prefixes.
        Description: Compare contiguous and gapped query plans of the same outer extent.
        Expectation: Only the full plan can use the complete input and backpropagate to every query.
        """
        query = torch.arange(8.).reshape(1, 4, 2).requires_grad_()
        full = csa_tnd_plan(((0, 2, 0, 2, 0), (2, 4, 2, 4, 0)), 1)
        gap = csa_tnd_plan(((0, 1, 0, 1, 0), (1, 2, 1, 1, 0), (2, 4, 1, 3, 0)), 1)
        self.assertTrue(full.covers_queries(4))
        self.assertFalse(full.covers_queries(5))
        self.assertFalse(gap.covers_queries(4))
        self.assertEqual(full.query(query).data_ptr(), query.data_ptr())
        torch.testing.assert_close(gap.query(query), query[0, [0, 2, 3]], rtol=0, atol=0)
        (full.query(query).sum() + gap.query(query).sum()).backward()
        expected = torch.tensor([2., 1., 2., 2.]).view(1, 4, 1).expand_as(query)
        torch.testing.assert_close(query.grad, expected, rtol=0, atol=0)

    def test_packed_indexer_keeps_document_local_order(self):
        """Feature: Shared LI packing with different consumer index conventions.

        Description: Decode ordinary TND keys in a CPU LI stub for repeated
            prefixes, including a second document with nonzero bank origin.
        Expectation: DSA keeps score-ordered document IDs; CSA adds bank offsets
            and sorts IDs.
        """
        def _native(query, key, weights, topk, **options):
            query_ends = options["cu_seqlens_q"].tolist()
            key_ends = options["cu_seqlens_k"]
            self.assertEqual(key_ends.tolist(), [0, 130, 388, 518])
            output, key_offset = [], 0
            for row, (first, last) in enumerate(zip(query_ends, query_ends[1:])):
                count = int(key_ends[row + 1]) - key_offset
                keys = key[key_offset:key_offset + count, 0]
                key_offset += count
                scores = (torch.einsum("qhd,kd->qhk", query[first:last], keys).relu()
                          * weights[first:last, :, None]).sum(1)
                visible = torch.arange(count)[None, :] <= torch.arange(last-first)[:, None] + count-(last-first)
                scores = scores.masked_fill(~visible, -torch.inf)
                ids = scores.argsort(dim=-1, descending=True, stable=True)[:, :topk]
                output.append(ids.int().unsqueeze(1))
            return torch.cat(output), None

        generator = torch.Generator().manual_seed(23)
        query = torch.randn(1, 7, 2, 8, generator=generator)
        key = torch.randn(1, 400, 8, generator=generator)
        weights = torch.randn(1, 7, 2, generator=generator)
        segments = ((0, 2, 3, 133, 0), (2, 5, 3, 261, 0), (5, 7, 261, 391, 0))
        with patch.object(indexer, "_uses_indexer_metadata", return_value=False), \
                patch.object(indexer, "_load_indexer_op", return_value=_native):
            selected = indexer.packed_lightning_indexer(query, key, weights, segments, 8)
            csa = indexer.lightning_indexer(query, key, weights, 1, 8, segments)
            offsets = torch.tensor([3, 3, 3, 3, 3, 261, 261], dtype=torch.int32).unsqueeze(1)
            expected = (selected[:, 0] + offsets).sort(-1).values.unsqueeze(0)
            torch.testing.assert_close(csa, expected, rtol=0, atol=0)
            logical = ((0, 2, 400, 530, 0), (2, 5, 400, 658, 0), (5, 7, 903, 1033, 0))
            global_ids = indexer.lightning_indexer(query, key, weights, 1, 8, segments,
                                                   output_layout=(logical, 1033))
            origins = torch.tensor([400, 400, 400, 400, 400, 903, 903], dtype=torch.int32).unsqueeze(1)
            torch.testing.assert_close(global_ids[0], (selected[:, 0] + origins).sort(-1).values, rtol=0, atol=0)

    def test_bsnd_compact_indices_keep_inactive_slots(self):
        """
        Feature: Single-segment selection from a compact bank.
        Description: A global ID can equal the compact bank length. The first Q is outside the segment.
        Expectation: Only invalid slots and the uncovered row are filled with -1.
        """
        ids = torch.tensor([[[[1, -1, 0]], [[-1, -1, -1]]]], dtype=torch.int32)
        with patch.object(indexer, "_uses_indexer_metadata", return_value=False), \
                patch.object(indexer, "_load_indexer_op", return_value=lambda *a, **kw: (ids, None)):
            actual = indexer.lightning_indexer(
                torch.ones(1, 3, 1, 2), torch.ones(1, 4, 2), torch.ones(1, 3, 1),
                1, 3, ((1, 3, 0, 4, 0),), output_layout=(((1, 3, 4, 8, 0),), 8),
            )
        expected = torch.tensor([[[-1, -1, -1], [4, 5, -1], [-1, -1, -1]]], dtype=torch.int32)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
