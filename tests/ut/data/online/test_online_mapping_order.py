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
"""Verify single-source sampling does not depend on the training horizon."""

import gc
import json
import pickle
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hyper_parallel.data.online.mapping import build_online_mapping_source
from hyper_parallel.data.parallel.batch_sampler import build_dataset_batch_sampler


class TestOnlineMappingOrder(unittest.TestCase):
    """Keep source ordering separate from epoch sampling."""

    def test_jsonl_readers_are_process_local_and_closed_on_release(self) -> None:
        """Reuse a handle per process and close live readers when their owners go away."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            path.write_text('{"id": 7}\n', encoding="utf-8")
            source = build_online_mapping_source(data_path=str(path), data_config={}, sampler_type="cyclic")
            self.assertEqual(source[0]["id"], 7)
            reader = source._file_handles[str(path)]
            self.assertEqual(source[0]["id"], 7)
            self.assertIs(source._file_handles[str(path)], reader)
            restored = pickle.loads(pickle.dumps(source))
            self.assertEqual(restored[0]["id"], 7)
            child_reader = restored._file_handles[str(path)]
            self.assertIsNot(child_reader, reader)
            with patch("os.getpid", return_value=-1):
                self.assertEqual(source[0]["id"], 7)
            self.assertTrue(reader.closed)
            last_reader = source._file_handles[str(path)]
            del source, restored
            gc.collect()
            self.assertTrue(last_reader.closed)
            self.assertTrue(child_reader.closed)

    def test_jsonl_parse_error_closes_reader_before_source_release(self) -> None:
        """A failed read must release the handle even if the caller keeps the source alive."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            path.write_text('{"id": 7}\ninvalid\n', encoding="utf-8")
            source = build_online_mapping_source(data_path=str(path), data_config={}, sampler_type="cyclic")
            for _ in range(2):
                self.assertEqual(source[0]["id"], 7)
                reader = source._file_handles[str(path)]
                with self.assertRaisesRegex(ValueError, "Invalid JSONL record"):
                    _ = source[1]
                self.assertTrue(reader.closed)
                self.assertNotIn(str(path), source._file_handles)

    def test_jsonl_open_error_closes_cached_readers(self) -> None:
        """Release the first reader if a second indexed file vanishes before use."""
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.jsonl"
            second = Path(directory) / "second.jsonl"
            first.write_text('{"id": 1}\n', encoding="utf-8")
            second.write_text('{"id": 2}\n', encoding="utf-8")
            source = build_online_mapping_source(
                data_path=[str(first), str(second)], data_config={}, sampler_type="cyclic",
            )
            self.assertEqual(source[0]["id"], 1)
            reader = source._file_handles[str(first)]
            second.unlink()
            with self.assertRaises(FileNotFoundError):
                _ = source[1]
            self.assertTrue(reader.closed)
            self.assertEqual(source[0]["id"], 1)

    def test_training_horizon_preserves_cyclic_prefix(self):
        """Different training lengths must share the same initial samples.

        Feature: Single-source online sampling.
        Description: Build short and long training views of a real JSONL file.
        Expectation: Both preserve full source order and the legacy cyclic permutation.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            path.write_text("".join(json.dumps({"id": index}) + "\n" for index in range(32)))
            expected = list(range(32))
            random.Random(42).shuffle(expected)
            for target in (16, 24, 64):
                with self.subTest(target=target):
                    source = build_online_mapping_source(
                        data_path=str(path), data_config={"random_seed": 42}, sampler_type="cyclic",
                        train_valid_test_num_samples=(target, 0, 0),
                    )
                    self.assertEqual(len(source), 32)
                    self.assertEqual([source[i]["id"] for i in range(32)], list(range(32)))
                    sampler = build_dataset_batch_sampler(
                        total_samples=len(source), micro_batch_size=2, global_batch_size=8,
                        dp_rank=0, dp_world_size=1, sampler_type="cyclic", seed=42,
                    )
                    actual = [source[i]["id"] for batch in sampler for i in batch]
                    self.assertEqual(actual, expected)

    def test_cyclic_blend_preserves_source_order_and_weights(self):
        """Feature: Cyclic source ordering.

        Description: Blend two files at 1:3 across different horizons and seeds.
        Expectation: Source order is sequential, weights are retained, and the epoch is stable.
        """
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{name}.jsonl" for name in ("a", "b")]
            for path in paths:
                path.write_text("".join(json.dumps({"source": path.stem, "id": i}) + "\n" for i in range(8)))
            for seed in (42, 99):
                for target in (4, 64):
                    with self.subTest(seed=seed, target=target):
                        source = build_online_mapping_source(
                            data_config={"random_seed": seed, "sources": [
                                {"data_path": str(paths[0]), "weight": 1},
                                {"data_path": str(paths[1]), "weight": 3}]},
                            sampler_type="cyclic", train_valid_test_num_samples=(target, 0, 0),
                        )
                        records = [source[i] for i in range(len(source))]
                        self.assertEqual(len(records), 16)
                        self.assertEqual([r["id"] for r in records if r["source"] == "a"], list(range(4)))
                        self.assertEqual([r["id"] for r in records if r["source"] == "b"],
                                         list(range(8)) + list(range(4)))

    def test_single_and_cyclic_preserve_raw_source_with_sample_targets(self):
        """Feature: Sampler-specific source policy.

        Description: Build ordinary and explicitly configured sources in both modes.
        Expectation: Both preserve the complete raw source despite a smaller packed-sample budget.
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            path.write_text("".join(json.dumps({"id": i}) + "\n" for i in range(8)))
            for explicit in (False, True):
                kwargs = ({"data_config": {"sources": [{"data_path": str(path), "weight": 1}]}}
                          if explicit else {"data_path": str(path), "data_config": {}})
                source = build_online_mapping_source(**kwargs, sampler_type="cyclic",
                                                     train_valid_test_num_samples=(2, 0, 0))
                self.assertEqual([source[i]["id"] for i in range(len(source))], list(range(8)))
                single = build_online_mapping_source(**kwargs, sampler_type="single",
                                                     train_valid_test_num_samples=(2, 0, 0))
                ids = sorted(single[i]["id"] for i in range(len(single)))
                self.assertEqual(ids, list(range(8)), f"single source IDs {ids}, expected {list(range(8))}")
            splits = build_online_mapping_source(data_path={"train": str(path)}, data_config={},
                                                  sampler_type="cyclic")
            self.assertEqual(len(splits[0]), 8)
            self.assertEqual(splits[1:], (None, None))
            empty = build_online_mapping_source(data_path=str(path), data_config={},
                                                 sampler_type="cyclic", sample_filter=lambda _: False)
            self.assertIsNone(empty)
