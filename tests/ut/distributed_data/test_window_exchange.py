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
"""Owner retention, whole-round exchange boundaries, and metadata-only reads."""

import unittest
from unittest.mock import Mock, patch

import torch

from hyper_parallel.data.distributed import DistributedDatasetConfig, SampleMetadata, WorkloadCost
from hyper_parallel.data.distributed.batch_sampler import BatchSamplerReader
from hyper_parallel.data.distributed.native_source import _retain_readers
from hyper_parallel.data.distributed.schema import DistributedPackingPlan, PackingBinPlan, SampleKey
from hyper_parallel.data.distributed.transport import (
    DataGroups, DataPlaneTransport, _encode_payload_segment, _payload_ranges,
)


class TestWindowExchange(unittest.TestCase):
    """Check control decisions without a distributed runtime."""

    def test_reader_permutation_retains_costs_and_occurrences(self) -> None:
        """Feature: Reader locality.
        Description: Permute one accepted round and compare its slot costs.
        Expectation: Two occurrences of one index remain distinct on a non-contiguous mesh.
        """
        keys = (SampleKey(6, 5, 1), SampleKey(6, 5, 2), SampleKey(2, 8, 3))
        batches = tuple((PackingBinPlan((key,), 8),) for key in keys)
        costs = tuple(WorkloadCost(llm=x) for x in (8, 7, 5))
        original = DistributedPackingPlan(12, 8, batches, costs)
        result = _retain_readers(original, (2, 4, 6))
        self.assertEqual(result.local_batches, (batches[2], batches[1], batches[0]))
        self.assertEqual(result.rank_costs, (costs[2], costs[1], costs[0]))
        self.assertEqual(result.step, original.step)

    def test_multi_record_locality(self) -> None:
        """Feature: Whole-batch placement.
        Description: Reverse two multi-record slots on a non-contiguous mesh.
        Expectation: Preserve repeated occurrences, slot costs and avoid all remote transfers.
        """
        keys = tuple(SampleKey(rank, 5, i) for i, rank in enumerate((6, 6, 2, 2)))
        batches = tuple(tuple(PackingBinPlan((key,), 8) for key in row) for row in (keys[:2], keys[2:]))
        costs = (WorkloadCost(llm=12), WorkloadCost(llm=19))
        result = _retain_readers(DistributedPackingPlan(1, 8, batches, costs), (2, 6))
        self.assertEqual(result.rank_costs, costs[::-1])
        self.assertEqual(result.local_batches, batches[::-1])
        transport = DataPlaneTransport(DataGroups((2, 6), object(), object(), None, 2, True), 2)
        local = {key: object() for key in keys[2:]}
        self.assertEqual(transport.exchange_window((result.selected_keys,), (2, 6), local, 1024), local)
        with self.assertRaisesRegex(ValueError, "complete batches"):
            transport.exchange_window((keys[:3],), (2, 6), local, 1024)

    def test_batch_metadata_order_and_length(self) -> None:
        """Feature: Batched metadata.
        Description: Request repeated indices and simulate an incomplete result.
        Expectation: An index may be requested twice. Reject missing metadata before any plan is built.
        """
        metadata = Mock()
        sampler = Mock()
        sampler.state_dict.return_value = {}
        reader = BatchSamplerReader(sampler, reader_rank=2, metadata=metadata, metadata_fn=None, sample_loader=None)
        keys = tuple(SampleKey(2, index, occurrence) for occurrence, index in enumerate((5, 2, 5)))
        metadata.get_metadata_batch.return_value = [SampleMetadata(1, sample_id=key.dataset_index) for key in keys]
        window = reader._load_window((keys,))
        metadata.get_metadata_batch.assert_called_once_with((5, 2, 5))
        self.assertEqual([sample.key for sample in window.metadata], list(keys))
        self.assertEqual([sample.sample_id for sample in window.metadata], [5, 2, 5])
        metadata.get_metadata_batch.return_value = [SampleMetadata(1)]
        with self.assertRaisesRegex(ValueError, "one entry"):
            reader._load_window((keys,))

    def test_round_budget(self) -> None:
        """Feature: Exchange window cuts.
        Description: Split encoded round sizes against a small byte target.
        Expectation: An indivisible oversized round stands alone and local-only windows need no collective.
        """
        sizes = [[2, 1], [0, 0], [1, 2], [7, 0], [0, 4]]
        self.assertEqual(list(_payload_ranges(sizes, 6)), [(0, 3), (3, 4), (4, 5)])
        self.assertEqual(list(_payload_ranges([[0, 0]], 2)), [])
        for invalid in (-1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "exchange_window_bytes"):
                DistributedDatasetConfig(8, 1, exchange_window_bytes=invalid)
        for kwargs in ({"metadata_mode": True}, {"repack_sequences": True}):
            with self.assertRaisesRegex(ValueError, "online whole records"):
                DistributedDatasetConfig(8, 1, exchange_window_bytes=64, **kwargs)

    def test_coalescing_keeps_local_references_and_splits_frames(self) -> None:
        """Feature: Online payload exchange.
        Description: Combine remote frames and exercise the local bypass.
        Expectation: Decode two different-size frames from one sender and preserve the unchanged local sample.
        """
        groups = DataGroups((0, 2), object(), object(), None, 0, True)
        transport = DataPlaneTransport(groups, 2)
        local, other = SampleKey(2, 1), SampleKey(0, 2)
        s1, s2 = SampleKey(2, 3), SampleKey(2, 4)
        r1, r2 = SampleKey(0, 5), SampleKey(0, 6)
        data = {local: object(), s1: b"first", s2: torch.tensor([8, 2])}
        received = [_encode_payload_segment(((r1, [1]),)), _encode_payload_segment(((r2, b"large"),))]
        with patch("torch.distributed.all_reduce") as reduce, patch("torch.distributed.all_to_all_single") as send:
            result = transport.exchange_window(((other, local),), (0, 2), {local: data[local]}, 1)
            self.assertIs(result[local], data[local])
            reduce.assert_not_called()
            send.assert_not_called()

            def sum_counts(sizes: torch.Tensor, **kwargs: object) -> None:
                """Contribute remote frame sizes."""
                del kwargs
                sizes[1:, 1] = torch.tensor([len(frame) for frame in received])

            def copy_frames(output: torch.Tensor, inputs: torch.Tensor, **kwargs: object) -> None:
                """Simulate one coalesced receive."""
                self.assertEqual(kwargs["input_split_sizes"], [inputs.numel(), 0])
                output.copy_(torch.tensor(list(b"".join(received)), dtype=torch.uint8))

            reduce.side_effect = sum_counts
            send.side_effect = copy_frames
            routes = ((other, local), (s1, r1), (s2, r2))
            result = transport.exchange_window(routes, (0, 2), data, 2**20)
            send.assert_called_once()
            self.assertEqual(result, {local: data[local], r1: [1], r2: b"large"})
            reduce.side_effect = lambda sizes, **_: sizes[0, 2:].copy_(torch.tensor([len(x) for x in received]))
            send.reset_mock()
            result = transport.exchange_window(((s1, s2, r1, r2),), (0, 2), data, 1)
            send.assert_called_once()
            self.assertEqual(result, {r1: [1], r2: b"large"})
