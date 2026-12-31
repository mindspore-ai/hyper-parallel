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
"""Tests for CPU slot lifetimes and transport fallbacks."""

import pickle
import unittest
from collections import deque
from unittest.mock import patch

import torch

from hyper_parallel.data.distributed import DistributedDatasetConfig
from hyper_parallel.data.distributed.process_data import ProcessDataWorker
from hyper_parallel.data.distributed.shared_memory_buffer import SharedWindowBuffer


class TestSharedWindowBuffer(unittest.TestCase):
    """Use the same descriptor handoff as a spawned producer."""

    def setUp(self) -> None:
        """Map two small slots and preserve the real storage lifetime."""
        self.reader = SharedWindowBuffer(1, 8)
        self.addCleanup(self.reader.close)
        self.writer = pickle.loads(pickle.dumps(self.reader))

    def _transfer(self, tensor: torch.Tensor) -> torch.Tensor:
        slot = self.reader.available_slot()
        self.assertIsNotNone(slot)
        batches = self.writer.pack(deque([tensor]), slot)
        return self.reader.unpack(batches, slot)[0]

    def test_reuse_after_last_view(self) -> None:
        """Feature: Slot lifetime.
        Description: Retain a slice and then close the reader with active tensors.
        Expectation: Protect occupied slots until the final tensor alias goes away.
        """
        first = self._transfer(torch.arange(8))
        alias = first[1:]
        ptr = first.data_ptr()
        del first
        second = self._transfer(torch.arange(16))
        self.assertIsNone(self.reader.available_slot())
        torch.testing.assert_close(alias, torch.arange(8)[1:])
        del alias
        third = self._transfer(torch.full((8,), -1))
        self.assertEqual(third.data_ptr(), ptr)
        self.reader.close()
        torch.testing.assert_close(second, torch.arange(16))
        torch.testing.assert_close(third, torch.full((8,), -1))

    def test_mixed_window(self) -> None:
        """Feature: Nested CPU tensors.
        Description: Transfer two tensors with different alignment requirements.
        Expectation: Nested, mixed-dtype batches share one slot without mutating their input.
        """
        first = torch.arange(13, dtype=torch.uint8)
        second = torch.arange(32, dtype=torch.float64).reshape(4, 8)
        batches = deque([{"a": [first, "tag"], "shape": first.shape}, (second, None)])
        packed = self.writer.pack(batches, 0)
        self.assertIs(batches[0]["a"][0], first)
        self.assertNotIsInstance(packed[0]["a"][0], torch.Tensor)
        restored = self.reader.unpack(packed, 0)
        torch.testing.assert_close(restored[0]["a"][0], first)
        torch.testing.assert_close(restored[1][0], second)
        self.assertEqual(restored[0]["a"][1], "tag")
        self.assertIsInstance(restored[0]["shape"], torch.Size)
        self.assertEqual(restored[1][0].data_ptr() % 64, 0)

    def test_aliases_keep_the_original_storage(self) -> None:
        """Feature: Storage aliasing.
        Description: Pack overlapping views from distinct micro-batches.
        Expectation: Both views use the original IPC reducer and retain their alias.
        """
        base = torch.arange(8)
        packed = self.writer.pack(deque([base, base[2:]]), 0)
        self.assertIs(packed[0], base)
        packed[1][0] = -1
        self.assertEqual(base[2].item(), -1)

    def test_fallback(self) -> None:
        """Feature: IPC fallback.
        Description: Mix unsupported tensors with a window that exceeds capacity.
        Expectation: Keep small, unsupported and oversized leaves on the normal tensor path.
        """
        for tensor in (torch.empty(0), torch.arange(1, dtype=torch.int32), torch.empty(512, 1024),
                       torch.arange(16)[::2], torch.ones(8, requires_grad=True)):
            self.assertIs(self.writer.pack(deque([tensor]), 0)[0], tensor)
        large = torch.ones(768, 256)
        packed = self.writer.pack(deque([large, large.clone()]), 1)
        self.assertNotIsInstance(packed[0], torch.Tensor)
        self.assertIsInstance(packed[1], torch.Tensor)

    def test_reservation_failure(self) -> None:
        """Feature: Reservation failure.
        Description: Simulate a full tmpfs while enabling slots.
        Expectation: An unavailable tmpfs must not break normal data loading.
        """
        with patch("os.posix_fallocate", side_effect=OSError("no space")), self.assertLogs(level="WARNING"):
            worker = object.__new__(ProcessDataWorker)
            worker._buffer = None
            worker.enable_shared_memory(1, 8)
            self.assertIsNone(worker._buffer)

    def test_options(self) -> None:
        """Feature: Configuration boundaries.
        Description: Supply invalid metadata and process settings.
        Expectation: Reject incompatible modes and non-integer capacities.
        """
        for options in ({"shared_memory_slot_mib": 1},
                        {"metadata_mode": True, "shared_memory_slot_mib": 1, "use_data_process": False},
                        {"shared_memory_slot_mib": -1}, {"shared_memory_min_tensor_bytes": False}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                DistributedDatasetConfig(seq_len=8, local_batch_size=1, **options)
