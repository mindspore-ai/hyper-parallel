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
"""Unit tests for Muon HSDP owner-assignment batch limits."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.core.optimizer.muon import Muon


class TestMuonHsdpBatchLimit(unittest.TestCase):
    """Exercise the automatic, bounded and whole-group assignments."""

    def test_zero_keeps_each_communication_group_in_one_batch(self) -> None:
        """Keep topology groups separate while disabling the size split within each group."""
        optimizer = Muon([torch.nn.Parameter(torch.empty(2, 2))], hsdp_batch_max_numel=0)
        records = [SimpleNamespace(param=torch.empty(numel)) for numel in (6, 4, 3)]
        groups = [SimpleNamespace(records=records), SimpleNamespace(records=records[:1])]
        optimizer._hsdp_grouping = {0: ([], groups)}  # pylint: disable=protected-access
        optimizer.replicate_broadcast_max_bytes = 7

        for limit, expected in ((None, [[2, 1], [1]]), (4, [[1, 1, 1], [1]]), (0, [[3], [1]])):
            with self.subTest(limit=limit):
                optimizer._build_hsdp_batch(max_batch_numel=limit)  # pylint: disable=protected-access
                batches = optimizer._hsdp_batches[0]  # pylint: disable=protected-access
                actual = [[len(bucket) for bucket in group["sub_batches"]] for group in batches]
                self.assertEqual(actual, expected, f"Expected batches {expected}, got {actual}")
                self.assertIs(batches[0]["hsdp_group"], groups[0])
                self.assertIs(batches[1]["hsdp_group"], groups[1])

    def test_rotate_compute_across_expert_batches(self) -> None:
        """Balance two projection shapes over eight ranks without changing the records."""
        optimizer = Muon([torch.nn.Parameter(torch.empty(2, 2))], balance_shard_compute=True)
        pg = object()
        assignments = []
        for start, width, columns in ((0, 3, 6), (78, 6, 3)):
            rows = [SimpleNamespace(index=i, param=torch.empty(8, columns, requires_grad=True))
                    for i in range(start, start + 78)]
            for i in range(0, len(rows), width):
                assignments.append(SimpleNamespace(owned_records=rows[i:i + width], is_replicated=False))
        with patch.object(Muon, "_get_shard_info", return_value=((8,), (0,), (pg,), 8)):
            owners = optimizer._assign_shard_compute(assignments)  # pylint: disable=protected-access
            self.assertEqual(owners, {i: (i % 8,) for i in range(156)})
            optimizer.balance_shard_compute = False
            original = optimizer._assign_shard_compute(assignments)  # pylint: disable=protected-access
            self.assertEqual(original[3], (0,))
            self.assertEqual(original[78], (0,))

    def test_keep_ineligible_assignments_and_process_groups_separate(self) -> None:
        """Skip replicated and mixed buckets, frozen rows and unrelated groups."""
        optimizer = Muon([torch.nn.Parameter(torch.empty(2, 2))], balance_shard_compute=True)
        first, second = object(), object()
        rows = [SimpleNamespace(index=i, param=torch.empty(2, 2, requires_grad=i != 1)) for i in range(7)]
        rows[4].param = torch.empty(3, 3, requires_grad=True)
        batches = [
            SimpleNamespace(owned_records=rows[:2], is_replicated=False),
            SimpleNamespace(owned_records=rows[2:3], is_replicated=True),
            SimpleNamespace(owned_records=rows[3:5], is_replicated=False),
            SimpleNamespace(owned_records=rows[5:6], is_replicated=False),
            SimpleNamespace(owned_records=rows[6:], is_replicated=False),
        ]
        topology = [((8,), (0,), (pg,), 8) for pg in (first, first, first, second, first)]
        with patch.object(Muon, "_get_shard_info", side_effect=topology):
            owners = optimizer._assign_shard_compute(batches)  # pylint: disable=protected-access
        self.assertEqual(owners, {0: (0,), 2: (0,), 3: (1,), 4: (0,), 5: (0,), 6: (1,)})
        with self.assertRaisesRegex(TypeError, "balance_shard_compute"):
            Muon([torch.nn.Parameter(torch.empty(2, 2))], balance_shard_compute=1)

    def test_rejects_invalid_batch_limits(self) -> None:
        """Reject negative and non-integer settings at construction."""
        param = torch.nn.Parameter(torch.empty(2, 2))
        for limit in (-1, 3.0, True):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "non-negative integer or None"):
                Muon([param], hsdp_batch_max_numel=limit)
