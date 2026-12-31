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
"""Exercise native indexed construction through the public Dataset builder."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml
from fsspec.implementations.local import LocalFileSystem

from hyper_parallel.data.offline.blended_dataset import BlendedDataset
from hyper_parallel.data.offline.build_dataset import LazyDatasetProxy, build_indexed_dataset
from hyper_parallel.data.offline.dataset import GPTDataset, GPTFromMRDataset, MockGPTDataset
from hyper_parallel.data.tools.io import IndexedDatasetBuilder
from hyper_parallel.data.tools.prepare_cache import prepare_cache
from hyper_parallel.trainer.config.parser import load_training_config


class _Tokenizer:
    """Describe a fixed vocabulary without external tokenizer files."""

    pad = 0
    eod = 999
    vocab_size = 1000
    unique_identifiers = {"vocab_size": 1000}

    def __len__(self) -> int:
        """Return the vocabulary size checked by GPT construction."""
        return self.vocab_size


def _config(directory: str, **options: object) -> dict:
    return {
        "random_seed": 7, "max_seq_len": 4, "tokenizer": _Tokenizer(),
        "mock_data": False, "data_lazy_load": False, "split": "1,0,0",
        "distributed_walk": False, "low_level_dataset": GPTDataset, "simple_blend": "no",
        "data_cache_path": str(Path(directory) / "cache"), "dataset_margin": 1.0,
        **options,
    }


def _write_records(directory: str, name: str, records: list[list[int]]) -> str:
    prefix = str(Path(directory) / name)
    writer = IndexedDatasetBuilder(prefix + ".bin")
    for record in records:
        writer.add_document(torch.tensor(record), [len(record)])
    writer.finalize(prefix + ".idx")
    return prefix


class TestIndexedDataset(unittest.TestCase):
    """Preserve native packing, lazy loading and weighted sample counts."""

    def test_prepare_cache_reused_by_training(self) -> None:
        """A CPU prebuild covers every lazy source and split used by a fresh training builder."""
        recipe = Path(__file__).resolve().parents[4] / "examples/training_demo/qwen3_moe/train_parallel_offline.yaml"
        raw = yaml.safe_load(recipe.read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory:
            paths = [_write_records(directory, name, [list(range(20))] * 12) for name in ("books", "code")]
            cache = Path(directory) / "cache"
            config_path = Path(directory) / "train.yaml"
            raw["dataset"]["data_path"] = ["1", paths[0], "2", paths[1]]
            raw["dataset"]["data_config"].update(data_cache_path=str(cache), split="2,1,1", max_seq_len=4)
            raw["training"].update(eval_iters=1, global_batch_size=2)
            config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            overrides = ["--training.train_iters=4"]
            lengths = prepare_cache(config_path, overrides)
            self.assertTrue(all(lengths))
            self.assertEqual(len(list(cache.glob("*-document_index.npy"))), 6)
            self.assertEqual(len(list(cache.glob("*-dataset_index.npy"))), 3)

            # Remove accelerator-only operator imports for the CPU training-side config parser.
            raw.pop("plan_overrides")
            config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            config = load_training_config(config_path, overrides)
            tokenizer = config.dataset.model_assets.build_tokenizer(None)
            with patch("numpy.save", side_effect=AssertionError("training rebuilt a cached index")):
                splits = config.dataset.build(tokenizer=tokenizer, training_config=config.training)
                self.assertEqual(tuple(map(len, splits)), lengths)
                for split in splits:
                    self.assertEqual(len(split[0]["input_ids"]), 4)

    def test_s3_index_and_payload_ranges(self) -> None:
        """Prebuilding a remote prefix reads metadata only and training reads exact token byte ranges."""
        filesystem = LocalFileSystem()
        with TemporaryDirectory() as directory:
            prefix = _write_records(directory, "remote", [[3, 4, 5, 6, 7], [8, 9, 10, 11, 12]])
            options = _config(directory)
            with patch("fsspec.core.url_to_fs", return_value=(filesystem, prefix)), patch.object(
                filesystem, "cat_file", wraps=filesystem.cat_file
            ) as read_range:
                remote, _, _ = build_indexed_dataset(data_path="s3://bucket/text", data_config=options,
                                                      train_valid_test_num_samples=(2, 0, 0))
                read_range.assert_not_called()
                reader = remote.dataset
                np.testing.assert_array_equal(reader.get(0, offset=1, length=2), [4, 5])
                width = reader.index.dtype.itemsize
                read_range.assert_called_once_with(prefix + ".bin", start=width, end=3 * width)
                local, _, _ = build_indexed_dataset(data_path=prefix, data_config=options,
                                                     train_valid_test_num_samples=(2, 0, 0))
                np.testing.assert_array_equal(remote[0]["input_ids"], local[0]["input_ids"])

    def test_gpt_and_precut_records_with_eager_and_lazy_loading(self) -> None:
        """Feature: Indexed Dataset storage.
        Description: Read real files through both Dataset types and eager/lazy loading.
        Expectation: Both modes preserve tokens, labels, lengths and sample counts.
        """
        records = [list(range(1 + i * 5, 6 + i * 5)) for i in range(6)]
        with TemporaryDirectory() as directory:
            prefix = _write_records(directory, "text", records)
            for precut in (False, True):
                baseline = None
                for lazy in (False, True):
                    with self.subTest(precut=precut, lazy=lazy):
                        expected_type = GPTFromMRDataset if precut else GPTDataset
                        train, valid, test = build_indexed_dataset(
                            data_path=prefix,
                            data_config=_config(
                                directory, low_level_dataset=expected_type, data_lazy_load=lazy,
                                simple_blend="intra" if precut else "no",
                            ),
                            train_valid_test_num_samples=(3, 0, 0),
                        )
                        self.assertIsNone(valid)
                        self.assertIsNone(test)
                        if lazy:
                            self.assertIsInstance(train, LazyDatasetProxy)
                            self.assertIsNone(train._dataset)
                        else:
                            self.assertIsInstance(train, expected_type)
                        rows = [train[i] for i in range(len(train))]
                        actual = []
                        for row in rows:
                            self.assertEqual(row["input_ids"].shape, (4,))
                            self.assertEqual(row["labels"].shape, (4,))
                            np.testing.assert_array_equal(row["input_ids"][1:], row["labels"][:-1])
                            actual.append((row["input_ids"].tolist(), row["labels"].tolist()))
                        if precut:
                            self.assertEqual(actual, [(record[:-1], record[1:]) for record in records[:3]])
                        if baseline is None:
                            baseline = actual
                        self.assertEqual(actual, baseline)
                        if lazy:
                            self.assertIsInstance(train._dataset, expected_type)

    def test_weighted_blend_preserves_requested_counts_without_repeating_sources(self) -> None:
        """Feature: Weighted indexed Dataset blending.
        Description: Select a short training plan from two larger corpora.
        Expectation: Counts follow blend weights without repeating source records.
        """
        with TemporaryDirectory() as directory:
            first = _write_records(directory, "first", [list(range(i, i + 5)) for i in range(1, 31, 5)])
            second = _write_records(directory, "second", [list(range(i, i + 5)) for i in range(101, 146, 5)])
            for lazy in (False, True):
                with self.subTest(lazy=lazy):
                    train, _, _ = build_indexed_dataset(
                        data_path=["1", first, "2", second],
                        data_config=_config(directory, data_lazy_load=lazy),
                        train_valid_test_num_samples=(6, 0, 0),
                    )
                    self.assertIsInstance(train, BlendedDataset)
                    self.assertEqual(len(train), 6)
                    rows = [train[i] for i in range(len(train))]
                    self.assertEqual(Counter(row["dataset_id"] for row in rows), {0: 2, 1: 4})
                    self.assertCountEqual(
                        list(zip(train.dataset_index.tolist(), train.dataset_sample_index.tolist())),
                        [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (1, 3)],
                    )
                    self.assertEqual(len({tuple(row["input_ids"].tolist()) for row in rows}), 6)
                    with self.assertRaisesRegex(ValueError, "blend requested"):
                        BlendedDataset(
                            train.datasets, [1, 1], sum(len(dataset) for dataset in train.datasets) + 1, train.config,
                        )

    def test_mock_splits_need_no_files(self) -> None:
        """Feature: Mock Dataset splits.
        Description: Build training and validation without indexed files.
        Expectation: Each split honors its independently requested sample count.
        """
        with TemporaryDirectory() as directory:
            train, valid, test = build_indexed_dataset(
                data_config=_config(directory, mock_data=True, low_level_dataset=MockGPTDataset),
                train_valid_test_num_samples=(3, 2, 0),
            )
            self.assertIsInstance(train, MockGPTDataset)
            self.assertIsInstance(valid, MockGPTDataset)
            self.assertEqual((len(train), len(valid)), (3, 2))
            self.assertEqual(train[0]["input_ids"].shape, (4,))
            self.assertIsNone(test)
