# Copyright 2027 Huawei Technologies Co., Ltd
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
"""Shape policy and opt-in backend boundaries for disjoint-token VP."""

import unittest
from unittest.mock import Mock

import torch

from hyper_parallel.components.losses.vp_head import _window_size, vp_head_loss
from hyper_parallel.distributed.vocab_parallel import VocabPartition


class TestVPHead(unittest.TestCase):
    """Verify rank-independent launch geometry and pre-collective failures."""

    def test_geometry(self) -> None:
        """Feature: Local projection geometry.
        Description: Vary the number of sources, row counts and local vocabulary size.
        Expectation: Bound scratch and avoid a small final projection.
        """
        for peers in (2, 3, 4, 8):
            counts = [0] * (peers - 1) + [17003]
            rows = _window_size(counts, 4096, 32000, 1024, True)
            self.assertEqual(rows, _window_size(counts[::-1], 4096, 32000, 1024, True))
            self.assertEqual((rows * peers) % 256, 0)
            self.assertLessEqual(rows * peers * 4096 * 4, 256 << 20)
            self.assertGreater(counts[-1] % rows, rows // 2)
            native = _window_size(counts, 4096, 150000, 1024, False)
            self.assertLessEqual(native * peers * 150000 * 4, 512 << 20)
            self.assertLessEqual(native * peers, 1024)
        self.assertEqual(_window_size([0, 0], 1, 1, 1, True), 1)

    def test_contract(self) -> None:
        """Feature: VP head contract.
        Description: Supply wrong weight ownership, labels and backend choices.
        Expectation: Reject invalid arguments before starting collectives.
        """
        group = Mock()
        group.rank.return_value = 0
        group.size.return_value = 2
        part = VocabPartition(15, 16, 2, 0, group)
        inputs = torch.zeros(4, 11)
        labels = torch.ones(4, dtype=torch.long)
        weight = torch.zeros(8, 11)
        with self.assertRaisesRegex(ValueError, "local VP weight"):
            vp_head_loss(inputs, weight.repeat(2, 1), labels, part)
        with self.assertRaisesRegex(ValueError, "aligned int64"):
            vp_head_loss(inputs, weight, labels.float(), part)
        with self.assertRaisesRegex(ValueError, "chunk_size"):
            vp_head_loss(inputs, weight, labels, part, chunk_size=0)
        with self.assertRaisesRegex(ValueError, "backend"):
            vp_head_loss(inputs, weight, labels, part, backend="invalid")
        with self.assertRaisesRegex(ValueError, "BF16 NPU"):
            vp_head_loss(inputs, weight, labels, part, backend="ascendc")
