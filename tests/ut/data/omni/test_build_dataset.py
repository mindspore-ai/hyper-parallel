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
"""Omni mapping and streaming sources, media preparation, packing and replay."""

import json
import pickle
import tempfile
import unittest
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, IterableDataset

from hyper_parallel.data.batching import OmniPackingLoader, build_omni_collate_fn
from hyper_parallel.data.omni import build_online_omni_iterable_dataset, build_online_omni_mapping_dataset
from hyper_parallel.data.omni.omni_transform import OmniDataTransform
from hyper_parallel.data.parallel import DataLoaderParallelContext
from tests.ut.data.omni.test_omni_transform import image_bytes


class PreparedTransform(OmniDataTransform):
    """Return prepared messages to inspect source-to-processor inputs."""

    def __init__(self) -> None:
        """Use the normal eager lifecycle without needing a downloaded processor."""
        super().__init__(max_seq_len=4096, processor=object())

    def encode_sample(self, sample: dict) -> dict:
        """Prepare images while keeping source identifiers available for assertions."""
        return {**sample, "messages": self.prepare_messages(sample)}


class TestOmniParquet(unittest.TestCase):
    """Keep Parquet reads lazy and source indices deterministic."""

    def test_row_groups_filter_order_bytes_and_pickle(self):
        """Verify random access and worker replay.

        Feature: Parquet mapping sources.
        Description: Read filtered rows across groups and spawned workers.
        Expectation: Source order and embedded bytes remain unchanged.
        """
        records = [{"id": index, "messages": [{"role": "user", "content": "<image>"}],
                    "images": [{"bytes": image_bytes(color), "path": None}]}
                   for index, color in enumerate(("red", "green", "blue", "white"))]
        records[1]["messages"] = []
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.parquet"
            pq.write_table(pa.Table.from_pylist(records), path, row_group_size=2)
            dataset = build_online_omni_mapping_dataset(
                data_path=str(path), data_config={"shuffle": False, "cache_dir": str(Path(tmp) / "cache")},
                transform=PreparedTransform(),
            )
            self.assertEqual(len(dataset), 3)
            for index, source_id in ((2, 3), (0, 0), (1, 2), (-1, 3)):
                row = dataset[index]
                self.assertEqual(row["id"], source_id)
                self.assertEqual(row["__online_source_path__"], str(path))
                self.assertEqual(row["images"][0]["bytes"], records[source_id]["images"][0]["bytes"])
                self.assertEqual(row["messages"][0]["content"][0]["image"].mode, "RGB")
            restored = pickle.loads(pickle.dumps(dataset))
            self.assertEqual(restored[1]["id"], 2)
            # Keep CPU worker replay independent of torch_npu's DataLoader device hook.
            with patch.dict("os.environ", {"ASCEND_RT_VISIBLE_DEVICES": ""}):
                loader = DataLoader(dataset, batch_size=None, num_workers=2, multiprocessing_context="spawn")
                self.assertEqual([row["id"] for row in loader], [0, 2, 3])
            with self.assertRaises(IndexError):
                _ = dataset[3]
            row = dataset[0]
            row["messages"][0]["content"][0]["image"].putpixel((0, 0), (0, 0, 0))
            self.assertEqual(dataset[0]["messages"][0]["content"][0]["image"].getpixel((0, 0)), (255, 0, 0))

    def test_parquet_split_builder_and_relative_paths(self):
        """Verify explicit split paths.

        Feature: Parquet split builder.
        Description: Build train and valid sources with relative image paths.
        Expectation: Paths resolve relative to the Parquet file.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.parquet"
            records = [{"messages": [{"role": "user", "content": "<image>"}],
                        "images": [{"bytes": None, "path": "images/a.png"}]}]
            pq.write_table(pa.Table.from_pylist(records), path)
            train, valid, test = build_online_omni_mapping_dataset(
                data_path={"train": str(path), "valid": str(path)},
                data_config={"cache_dir": str(Path(tmp) / "cache")}, transform=PreparedTransform(),
            )
            self.assertIsNone(test)
            self.assertEqual(len(train), len(valid))
            self.assertEqual(train[0]["messages"][0]["content"][0]["image"], str(Path(tmp) / "images/a.png"))

    def test_no_valid_rows_returns_empty_source(self):
        """Verify the empty-source contract.

        Feature: Parquet source validation.
        Description: Build a source containing only empty conversations.
        Expectation: Construction preserves the shared source empty-dataset contract.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.parquet"
            pq.write_table(pa.Table.from_pylist([{"messages": []}]), path)
            dataset = build_online_omni_mapping_dataset(
                data_path=str(path), data_config={"shuffle": False, "cache_dir": str(Path(tmp) / "cache")},
                transform=PreparedTransform(),
            )
            self.assertIsNone(dataset)


    def test_image_decoding_is_deferred_until_getitem(self):
        """Verify lazy media decoding.

        Feature: Parquet media lifecycle.
        Description: Track image decoding during construction and item access.
        Expectation: Only item access invokes image decoding.
        """
        record = {"messages": [{"content": "<image>"}], "images": [{"bytes": image_bytes("red")}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.parquet"
            pq.write_table(pa.Table.from_pylist([record]), path)
            with patch("PIL.Image.open", side_effect=OSError("decode reached")) as decode:
                dataset = build_online_omni_mapping_dataset(
                    data_path=str(path), data_config={"shuffle": False, "cache_dir": str(Path(tmp) / "cache")},
                    transform=PreparedTransform(),
                )
                decode.assert_not_called()
                with self.assertRaisesRegex(ValueError, r"images\[0\]"):
                    _ = dataset[0]
                decode.assert_called_once()

    def test_multiple_file_roots_survive_ratio_split(self):
        """Verify file provenance across source composition.

        Feature: Multi-file Parquet source paths.
        Description: Split files in different directories after filtering.
        Expectation: Each image resolves against its own source directory.
        """
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name in ("a", "b"):
                directory = Path(tmp) / name
                directory.mkdir()
                path = directory / "data.parquet"
                records = [{"messages": [{"role": "user", "content": "<image>"}],
                            "images": [{"bytes": None, "path": "image.png"}]}]
                pq.write_table(pa.Table.from_pylist(records), path)
                paths.append(str(path))
            train, valid, test = build_online_omni_mapping_dataset(
                data_path=paths,
                data_config={"shuffle": False, "split": "50,50,0", "cache_dir": str(Path(tmp) / "cache")},
                transform=PreparedTransform(),
            )
            self.assertIsNone(test)
            for dataset, name in ((train, "a"), (valid, "b")):
                self.assertEqual(len(dataset), 1)
                self.assertEqual(dataset[0]["messages"][0]["content"][0]["image"],
                                 str(Path(tmp) / name / "image.png"))

    def test_json_image_paths_use_source_directory(self) -> None:
        """Feature: Local JSON media provenance.

        Description: Read relative image paths from a JSON file outside the working directory.
        Expectation: Resolve against the record file, matching JSONL and Parquet.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.json"
            path.write_text(json.dumps([{
                "messages": [{"role": "user", "content": "<image>"}],
                "images": [{"path": "images/a.png"}],
            }]), encoding="utf-8")
            dataset = build_online_omni_mapping_dataset(
                data_path=str(path), data_config={"cache_dir": str(Path(tmp) / "cache")},
                transform=PreparedTransform(),
            )
            self.assertEqual(dataset[0]["messages"][0]["content"][0]["image"],
                             str(Path(tmp) / "images/a.png"))


class DeferredTransform(OmniDataTransform):
    """Record which candidates have actually reached media encoding."""

    def __init__(self) -> None:
        super().__init__(max_seq_len=8, processor=object())
        self.prepared = []
        self.encoded = []
        self.batches = 0

    def preencode_sample(self, sample: dict) -> dict:
        """Expose lengths for selection without decoding media."""
        self.prepared.append(sample["id"])
        return {"packing_length": len(sample["ids"]), "record": sample}

    def postencode_sample(self, sample: dict) -> dict:
        """Create text and image fields only after the candidate is selected."""
        record = sample["record"]
        self.encoded.append(record["id"])
        tokens = torch.tensor(record["ids"])
        result = {"input_ids": tokens, "labels": tokens.clone()}
        if record["id"] % 2:
            result.update(
                image_token_starts=torch.tensor([1]),
                image_patch_lengths=torch.tensor([2]),
                pixel_values=torch.full((2, 2), float(record["id"])),
            )
        return result

    def encode_batch(self, batch: dict) -> dict:
        """Count calls to the final batch hook."""
        self.batches += 1
        return batch


class TestOmniIterable(unittest.TestCase):
    """Verify source ownership, media paths and the streaming packing lifecycle."""

    def test_relative_paths_and_empty_messages(self) -> None:
        """Resolve the same relative name against each file after filtering invalid rows.

        Feature: Local media provenance.
        Description: Stream two directories with identical relative file names and empty records.
        Expectation: Each retained image resolves against its own source directory.
        """
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name in ("a", "b"):
                root = Path(tmp) / name
                root.mkdir()
                path = root / "train.jsonl"
                row = {"messages": [{"role": "user", "content": "<image>"}], "images": [{"path": "frame.png"}]}
                path.write_text(json.dumps({"messages": []}) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
                paths.append(str(path))
            dataset = build_online_omni_iterable_dataset(
                data_path=paths, data_config={"shuffle": False, "cache_dir": tmp}, transform=PreparedTransform(),
            )
            self.assertIsInstance(dataset, IterableDataset)
            images = [row["messages"][0]["content"][0]["image"] for row in dataset]
            self.assertEqual(images, [str(Path(tmp) / name / "frame.png") for name in ("a", "b")])

    def test_mixed_jsonl_and_epoch_reset(self) -> None:
        """Keep string and block content in one file and reset a restored cursor at the next epoch.

        Feature: Heterogeneous JSONL records.
        Description: Restore between a text message and an image block, then advance the epoch.
        Expectation: The restored pass reads its remaining record and the next pass reads both.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed.jsonl"
            rows = [
                {"id": 0, "messages": [{"role": "user", "content": "hello"}]},
                {"id": 1, "messages": [{"role": "user", "content": [{"type": "image", "url": "frame.png"}]}]},
            ]
            path.write_text("\n\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            options = {"data_path": str(path), "data_config": {"shuffle": False}, "transform": PreparedTransform()}
            stream = build_online_omni_iterable_dataset(**options)
            iterator = iter(stream)
            self.assertEqual(next(iterator)["id"], 0)
            restored = build_online_omni_iterable_dataset(**options)
            restored.load_state_dict(stream.state_dict())
            self.assertEqual(list(restored), list(iterator))
            restored.set_epoch(1)
            self.assertEqual([row["id"] for row in restored], [0, 1])

    def test_recursive_glob_retains_media_roots(self) -> None:
        """Read the root and every descendant exactly once.

        Feature: Recursive streaming file discovery.
        Description: Match three levels of JSONL files referencing the same relative image name.
        Expectation: All twelve records retain the directory of their own file.
        """
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp) / "tree"
            expected = []
            for root in (tree, tree / "a", tree / "a" / "b"):
                root.mkdir()
                with (root / "train.jsonl").open("w", encoding="utf-8") as records:
                    for _ in range(4):
                        row = {"id": len(expected), "messages": [{"content": "<image>"}],
                               "images": [{"path": "frame.png"}]}
                        records.write(json.dumps(row) + "\n")
                        expected.append((row["id"], str(root / "frame.png")))

            stream = build_online_omni_iterable_dataset(
                data_path=str(tree / "**" / "*.jsonl"), data_config={"shuffle": False, "cache_dir": tmp},
                transform=PreparedTransform(),
            )
            actual = [(row["id"], row["messages"][0]["content"][0]["image"]) for row in stream]
            self.assertCountEqual(actual, expected)

    def test_jsonl_uses_configured_cache(self) -> None:
        """Build a local stream without accessing the default cache.

        Feature: Per-source cache configuration.
        Description: Use a regular file as the default cache so it cannot contain a lock directory.
        Expectation: Stream creation and reading succeed using the configured cache.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            path.write_text(json.dumps({"id": 1, "messages": [{"content": "text"}]}), encoding="utf-8")
            cache = Path(tmp) / "cache"
            with patch("datasets.config.HF_DATASETS_CACHE", path):
                stream = build_online_omni_iterable_dataset(
                    data_path=str(path), data_config={"shuffle": False, "cache_dir": str(cache)},
                    transform=PreparedTransform(),
                )
                self.assertEqual([row["id"] for row in stream], [1])
                self.assertTrue(cache.is_dir())

    def test_local_paths_and_file_uris_keep_media_roots(self) -> None:
        """Resolve relative media in both a native path and a file URI.

        Feature: Mixed local path syntax.
        Description: Load files in separate directories, including a percent-encoded URI.
        Expectation: The URI works alone and in a list without changing the other record's media root.
        """
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name / "train.jsonl" for name in ("plain", "with spaces")]
            row = {"messages": [{"content": "<image>"}], "images": [{"path": "frame.png"}]}
            for path in paths:
                path.parent.mkdir()
                path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            uri = paths[1].as_uri()
            for spec, files in ((uri, paths[1:]), ([str(paths[0]), uri], paths)):
                with self.subTest(spec=spec):
                    dataset = build_online_omni_iterable_dataset(
                        data_path=spec, data_config={"shuffle": False, "cache_dir": tmp}, transform=PreparedTransform(),
                    )
                    images = [sample["messages"][0]["content"][0]["image"] for sample in dataset]
                    self.assertEqual(images, [str(path.parent / "frame.png") for path in files])

    def test_literal_file_wins_over_glob_match(self) -> None:
        """Keep explicit file names literal across both streaming readers.

        Feature: Unambiguous local shard selection.
        Description: Place different records in two directories whose names collide under glob expansion.
        Expectation: The requested file supplies both the record and the image root for each format.
        """
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("set[1]", "set1"):
                root = Path(tmp) / name
                root.mkdir()
                row = {"id": name, "messages": [{"content": "<image>"}], "images": [{"path": "frame.png"}]}
                (root / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
                pq.write_table(pa.Table.from_pylist([row]), root / "train.parquet")

            target = Path(tmp) / "set[1]"
            for path in (target / "train.jsonl", target / "train.parquet"):
                for spec in (str(path), path.as_uri(), f"{target.as_uri()}/*{path.suffix}"):
                    with self.subTest(spec=spec):
                        stream = build_online_omni_iterable_dataset(
                            data_path=spec, data_config={"shuffle": False, "cache_dir": tmp},
                            transform=PreparedTransform(),
                        )
                        actual = [(item["id"], item["messages"][0]["content"][0]["image"]) for item in stream]
                        self.assertEqual(actual, [("set[1]", str(target / "frame.png"))])

            missing = Path(tmp) / "set[12]" / "train.jsonl"
            with self.assertRaises(FileNotFoundError):
                stream = build_online_omni_iterable_dataset(
                    data_path=missing.as_uri(), data_config={"shuffle": False, "cache_dir": tmp},
                    transform=PreparedTransform(),
                )
                next(iter(stream))

    def test_remote_shard_preserves_local_media_root(self) -> None:
        """Keep local media paths when another shard uses a different filesystem.

        Feature: Mixed local and remote sources.
        Description: Combine a local JSONL file with an in-memory URI in both orders.
        Expectation: Only the local relative image reference gains a directory prefix.
        """
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "local[1].jsonl"
            remote = f"memory://{local.parent.name}/remote.jsonl"
            media_url = "https://example.org/frame.png"
            row = {"messages": [{"content": "<image>"}], "images": [{"path": "frame.png"}]}
            local.write_text(json.dumps(row) + "\n", encoding="utf-8")
            decoy = {**row, "images": [{"path": "wrong.png"}]}
            (Path(tmp) / "local1.jsonl").write_text(json.dumps(decoy) + "\n", encoding="utf-8")
            memory = fsspec.filesystem("memory")
            memory.pipe(remote, json.dumps({**row, "images": [{"path": media_url}]}).encode() + b"\n")
            self.addCleanup(memory.rm, remote)
            expected = {str(local): str(local.parent / "frame.png"), remote: media_url}
            for paths in (list(expected), list(reversed(expected))):
                stream = build_online_omni_iterable_dataset(
                    data_path=paths, data_config={"shuffle": False, "cache_dir": tmp}, transform=PreparedTransform(),
                )
                images = [sample["messages"][0]["content"][0]["image"] for sample in stream]
                self.assertEqual(images, [expected[path] for path in paths])

    def test_parquet_image_bytes_are_lazy(self) -> None:
        """Only decode embedded images when their records are consumed.

        Feature: Lazy image decoding.
        Description: Observe the decoder while opening a Parquet stream and consuming one row.
        Expectation: The decoder runs once on demand.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.parquet"
            record = {"messages": [{"content": "<image>"}], "images": [{"bytes": image_bytes("red")}]}
            pq.write_table(pa.Table.from_pylist([record]), path)
            with patch("PIL.Image.open", side_effect=OSError("decode reached")) as decode:
                dataset = build_online_omni_iterable_dataset(
                    data_path=str(path), data_config={"shuffle": False, "cache_dir": tmp},
                    transform=PreparedTransform(),
                )
                decode.assert_not_called()
                with self.assertRaisesRegex(ValueError, r"images\[0\]"):
                    next(iter(dataset))
                decode.assert_called_once()

    def test_seeded_weighted_sources(self) -> None:
        """Rebuild buffered streams using the training seed and consume each source exactly once.

        Feature: Weighted streaming sources.
        Description: Mix two shuffled sources without replacement and vary the training seed.
        Expectation: The seed controls the order and every record occurs once.
        """
        with tempfile.TemporaryDirectory() as tmp:
            sources = []
            for source_id, weight in enumerate((1, 3)):
                path = Path(tmp) / f"source{source_id}.jsonl"
                rows = [{"id": source_id * 6 + index, "messages": [{"content": "text"}]} for index in range(6)]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                sources.append({"data_path": str(path), "weight": weight})
            config = {
                "sources": sources, "shuffle": True, "shuffle_buffer_size": 3,
                "stopping_strategy": "all_exhausted_without_replacement",
            }

            def read(seed: int) -> list[int]:
                """Collect record identifiers in source order for one training seed."""
                stream = build_online_omni_iterable_dataset(
                    data_config=config, training_config=SimpleNamespace(seed=seed), transform=PreparedTransform(),
                )
                return [row["id"] for row in stream]

            order = read(17)
            self.assertEqual(sorted(order), list(range(12)))
            self.assertEqual(read(17), order)
            self.assertNotEqual(read(42), order)
            self.assertNotIn("random_seed", config)

    def test_weighted_resume_across_source_restarts(self) -> None:
        """A restored cursor only applies to the unfinished pass of each source.

        Feature: Weighted streaming recovery with replacement.
        Description: Save after the first row and again between a source restart and its next draw.
        Expectation: Both complete suffixes match uninterrupted reading, including repeated records.
        """
        with tempfile.TemporaryDirectory() as tmp:
            sources = []
            for start, weight in ((0, 0.7), (4, 0.3)):
                path = Path(tmp) / f"part{start}.jsonl"
                rows = [{"id": index, "messages": [{"content": "text"}]} for index in range(start, start + 4)]
                path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                sources.append({"data_path": str(path), "weight": weight})
            config = {
                "sources": sources, "shuffle": False, "cache_dir": tmp,
                "blend_strategy": "local_weighted", "stopping_strategy": "all_exhausted",
            }

            def build() -> IterableDataset:
                """Recreate the stream with an identical selection policy."""
                return build_online_omni_iterable_dataset(
                    data_config=config, training_config=SimpleNamespace(seed=42), transform=PreparedTransform(),
                )

            stream = build()
            iterator = iter(stream)
            self.assertEqual(next(iterator)["id"], 0)
            state = pickle.loads(pickle.dumps(stream.state_dict()))
            expected = [row["id"] for row in iterator]
            self.assertEqual(expected[:9], [1, 2, 3, 4, 5, 0, 1, 2, 3])
            restored = build()
            restored.load_state_dict(state)
            iterator = iter(restored)
            prefix = [next(iterator)["id"] for _ in range(5)]
            next_state = pickle.loads(pickle.dumps(restored.state_dict()))
            self.assertEqual(prefix + [row["id"] for row in iterator], expected)
            restarted = build()
            restarted.load_state_dict(next_state)
            self.assertEqual([row["id"] for row in restarted], expected[5:])

    def test_transform_validation_and_rank_ownership(self) -> None:
        """Reject missing or incompatible hooks and avoid opening sources on non-reader ranks.

        Feature: Omni builder validation.
        Description: Supply invalid transforms and a valid transform on a non-reader rank.
        Expectation: Invalid transforms fail and the non-reader returns None without opening a source.
        """
        with self.assertRaisesRegex(ValueError, "data_transform"):
            build_online_omni_iterable_dataset(data_config={})
        with self.assertRaisesRegex(TypeError, "OmniDataTransform"):
            build_online_omni_iterable_dataset(data_config={}, transform=object())
        context = DataLoaderParallelContext(distributed_enabled=True, build_on_rank=lambda: False)
        dataset = build_online_omni_iterable_dataset(
            data_config={"data_index_cache": True}, transform=PreparedTransform(), dataloader_context=context,
        )
        self.assertIsNone(dataset)

    @staticmethod
    def _loader(path: Path, rank: int, transform: DeferredTransform) -> OmniPackingLoader:
        dataset = build_online_omni_iterable_dataset(
            data_path=str(path), data_config={"shuffle": False, "cache_dir": str(path.parent)},
            dataloader_context=DataLoaderParallelContext(dp_rank=rank, dp_world_size=2), transform=transform,
        )
        return OmniPackingLoader(
            dataset, collate_fn=build_omni_collate_fn(max_seq_len=8), batch_size=1, dp_world_size=2,
            max_seq_len=8, min_buffered_samples=3, num_workers=0, repeat=False,
        )

    def test_resume_inside_repeated_source_pass(self) -> None:
        """Restore the epoch that owns the checkpointed cursor.

        Feature: Repeating packed stream recovery.
        Description: Save one microbatch into the second pass, then read across the next pass boundary.
        Expectation: Both sampler policies reproduce all tensor fields with pending candidates.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            with path.open("w", encoding="utf-8") as records:
                for index in range(8):
                    ids = [index, 91, 92, 22, 23] if index % 2 else [index, 12, 13]
                    records.write(json.dumps({"id": index, "ids": ids, "messages": [{"role": "user"}]}) + "\n")

            def build(sampler: str) -> OmniPackingLoader:
                """Create a fresh loader with identical packing and repeat settings."""
                dataset = build_online_omni_iterable_dataset(
                    data_path=str(path), data_config={"shuffle": False, "cache_dir": tmp},
                    transform=DeferredTransform(),
                )
                return OmniPackingLoader(
                    dataset, collate_fn=build_omni_collate_fn(max_seq_len=8), batch_size=1, dp_world_size=1,
                    max_seq_len=8, min_buffered_samples=3, num_workers=0, repeat=True, sampler_type=sampler,
                )

            for sampler in ("single", "cyclic"):
                with self.subTest(sampler=sampler):
                    loader = build(sampler)
                    iterator = iter(loader)
                    self.assertEqual(len(list(islice(iterator, 5))), 5)
                    state = pickle.loads(pickle.dumps(loader.state_dict()))
                    self.assertEqual(state["source_epoch"], 1)
                    self.assertTrue(state["dataloader"]["buffer"])
                    expected = list(islice(iterator, 5))
                    self.assertEqual(expected[0]["input_ids"].tolist(), [[2, 12, 13, 3, 91, 92, 22, 23]])
                    restored = build(sampler)
                    restored.load_state_dict(state)
                    torch.testing.assert_close(list(islice(restored, 5)), expected, rtol=0, atol=0)

    def test_worker_epoch_restored_before_iteration(self) -> None:
        """Publish the saved pass before workers restore their individual cursors.

        Feature: Multi-worker recovery of a repeating stream.
        Description: Restore a rank partway through the second pass over four shards.
        Expectation: The parent sets the pass once and the next twelve microbatches match.
        """
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for shard in range(4):
                path = Path(tmp) / f"part{shard}.jsonl"
                paths.append(str(path))
                with path.open("w", encoding="utf-8") as records:
                    for index in range(8 * shard, 8 * (shard + 1)):
                        ids = [index, 91, 92, 22, 23] if index % 2 else [index, 12, 13]
                        records.write(json.dumps({"id": index, "ids": ids, "messages": [{"role": "user"}]}) + "\n")

            def build() -> OmniPackingLoader:
                """Assign two local shards to two workers."""
                dataset = build_online_omni_iterable_dataset(
                    data_path=paths, data_config={"shuffle": False, "cache_dir": tmp},
                    dataloader_context=DataLoaderParallelContext(dp_rank=0, dp_world_size=2),
                    transform=DeferredTransform(),
                )
                return OmniPackingLoader(
                    dataset, collate_fn=build_omni_collate_fn(max_seq_len=8), batch_size=1, dp_world_size=2,
                    max_seq_len=8, min_buffered_samples=3, num_workers=2, repeat=True, sampler_type="cyclic",
                )

            loader = build()
            iterator = iter(loader)
            self.assertEqual(len(list(islice(iterator, 10))), 10)
            state = loader.state_dict()
            self.assertEqual(state["source_epoch"], 1)
            expected = list(islice(iterator, 12))
            restored = build()
            restored.load_state_dict(state)
            self.assertEqual(restored.source_dataloader.dataset.source_dataset.epoch, 1)
            torch.testing.assert_close(list(islice(restored, 12)), expected, rtol=0, atol=0)

    def test_packed_resume_per_rank(self) -> None:
        """Restore the stream cursor and pending candidates on both DP ranks without replaying consumed rows.

        Feature: Rank-local packing recovery.
        Description: Checkpoint both streams after one mixed row with a pending candidate.
        Expectation: Deferred hooks run only on selection and every remaining packed tensor matches.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            records = []
            for index in range(8):
                ids = [index, 91, 92, 22, 23] if index % 2 else [index, 12, 13]
                for rank in range(2):
                    records.append({"id": index, "ids": [ids[0] + rank * 10, *ids[1:]], "messages": [{"role": "user"}]})
            path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
            for rank in range(2):
                with self.subTest(rank=rank):
                    transform = DeferredTransform()
                    loader = self._loader(path, rank, transform)
                    iterator = iter(loader)
                    first = next(iterator)
                    offset = rank * 10
                    self.assertEqual(first["input_ids"].tolist(), [[offset, 12, 13, offset + 1, 91, 92, 22, 23]])
                    self.assertEqual(first["cu_seq_lens"].tolist(), [0, 3, 8])
                    self.assertEqual(first["image_token_starts"].tolist(), [4])
                    self.assertEqual(transform.prepared, [0, 1, 2])
                    self.assertEqual(transform.encoded, [0, 1])
                    self.assertEqual(transform.batches, 1)
                    state = pickle.loads(pickle.dumps(loader.state_dict()))
                    self.assertFalse(state["save_by_idx"])
                    self.assertTrue(state["buffer"])
                    expected = list(iterator)
                    self.assertEqual(len(expected), 3)
                    restored = self._loader(path, rank, DeferredTransform())
                    restored.load_state_dict(state)
                    torch.testing.assert_close(list(restored), expected, rtol=0, atol=0)
