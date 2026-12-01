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

    def test_rejects_invalid_batch_limits(self) -> None:
        """Reject negative and non-integer settings at construction."""
        param = torch.nn.Parameter(torch.empty(2, 2))
        for limit in (-1, 3.0, True):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "non-negative integer or None"):
                Muon([param], hsdp_batch_max_numel=limit)
