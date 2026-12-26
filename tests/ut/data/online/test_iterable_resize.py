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
"""Restore real file streams and packed rows over successive DP changes."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from hyper_parallel.data.batching import TokenBatchLoader, build_online_text_collate_fn
from hyper_parallel.data.online.iterable import IterableTransformDataset, build_online_iterable_source
from hyper_parallel.data.parallel import DataLoaderParallelContext


def _transform(record: dict) -> list:
    tokens = torch.tensor(record["tokens"])
    return [{"input_ids": tokens, "labels": torch.cat((tokens[1:], torch.tensor([-100])))}]


def _read(readers: list, count: int) -> list:
    streams = list(map(iter, readers))
    rows = []
    for _ in range(count // len(readers)):
        for stream in streams:
            batch = next(stream)
            rows.append(tuple(batch[key].tolist() for key in ("input_ids", "labels", "cu_seq_lens")))
    return rows


class TestIterableResize(unittest.TestCase):
    """Verify physical rank changes never reinterpret an original shard cursor."""

    def test_restore_twice(self) -> None:
        """Compare committed rows before and after expansion and contraction."""
        with tempfile.TemporaryDirectory() as directory:
            files = []
            for shard in range(4):
                path = Path(directory) / f"part-{shard}.jsonl"
                with path.open("w", encoding="utf-8") as output:
                    for index in range(256):
                        print(json.dumps({"tokens": [shard * 256 + index] * (3 + index % 5)}), file=output)
                files.append(str(path))

            def build(dp: int, rank: int) -> TokenBatchLoader:
                source = build_online_iterable_source(
                    data_path=files, data_config=dict(shuffle=False, elastic_iterable=True),
                    dataloader_context=DataLoaderParallelContext(dp_rank=rank, dp_world_size=dp))
                return TokenBatchLoader(
                    IterableTransformDataset.apply(source, _transform), batch_size=1, dp_world_size=dp,
                    collate_fn=build_online_text_collate_fn(max_seq_len=16), max_seq_len=16,
                    min_buffered_samples=12, iterable_global_batch_size=8, repeat=True)

            readers = [build(2, rank) for rank in range(2)]
            _read(readers, 32)
            states = [reader.state_dict() for reader in readers]
            expected = _read(readers, 128)
            with patch("hyper_parallel.data.batching.elastic_online.dist") as group:
                group.get_backend.return_value = "gloo"
                group.get_world_size.return_value = 1
                group.get_rank.return_value = 0
                group.all_gather_object.side_effect = lambda received, data: received.__setitem__(0, data)
                owner = build(1, 0)
                owner.share_iterable_readers = True
                owner.load_state_dict({"rank_states": states})
                self.assertEqual(_read([owner], 32), expected[:32])
                saved = owner.state_dict()
                self.assertEqual(len(saved["elastic_online"]["streams"]), 2)
                local = build(1, 0)
                local.load_state_dict(saved)
                self.assertEqual(_read([local], 32), expected[32:64])
            with self.assertRaisesRegex(ValueError, "missing logical"):
                build(1, 0).load_state_dict({"rank_states": states[:1]})
            for start, dp in ((0, 4), (64, 1)):
                restored = [build(dp, rank) for rank in range(dp)]
                for reader in restored:
                    reader.load_state_dict({"rank_states": states})
                self.assertEqual(_read(restored, 64), expected[start:start + 64])
                states = [reader.state_dict() for reader in restored]
