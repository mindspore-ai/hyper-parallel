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
"""Opt-in CPU checks for native 64K sampling, source parity and HP batch transport.

Set HP_HULK2_TEST_DATA_ROOT and make the external reader importable. Optional
HP_HULK2_TEST_NATIVE_REFERENCE points to signatures exported by a separate native
reader process: dataset_length, source_config, data_file_sha256 and samples whose
fields contain dtype/shape/sha256. No tensor data or model state is stored there.
"""

import hashlib
import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from hyper_parallel.data.batching.get_batch import TextParallelBatch
from hyper_parallel.data.batching.runtime_input import PackedAttentionRuntime
from hyper_parallel.data.hulk2 import Hulk2PackedCollator, build_hulk2_packed_dataset
from hyper_parallel.data.parallel.batch_sampler import build_dataset_batch_sampler
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext


def _signature(value) -> dict:
    """Fingerprint one source field without changing its dtype, shape or values."""
    array = np.asarray(value)
    return {"dtype": str(array.dtype), "shape": list(array.shape),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest()}


def _file_digest(path: Path) -> str:
    """Hash an index file without loading a large corpus into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class TestRealHulk2Integration(unittest.TestCase):
    """Read real packs without model construction or distributed initialization."""

    @classmethod
    def setUpClass(cls) -> None:
        """Require an explicit fixture instead of a machine-specific data default."""
        root = os.environ.get("HP_HULK2_TEST_DATA_ROOT")
        if not root:
            raise unittest.SkipTest("Set HP_HULK2_TEST_DATA_ROOT and install the reader for CPU integration")
        cls.root = Path(root)
        cls.datasets = {}
        cls.vocab_size = int(os.environ.get("HP_HULK2_TEST_VOCAB_SIZE", "131632"))
        for length in (int(value) for value in os.environ.get("HP_HULK2_TEST_SEQ_LENGTHS", "65536").split(",")):
            cls.datasets[length] = build_hulk2_packed_dataset(data_config={
                "data_root": str(cls.root), "split": f"bsz_1_seq_{length}_global_shuf",
                "seq_length": length, "vocab_size": cls.vocab_size, "pad_id": 0,
                "source_root": os.environ.get("HP_HULK2_TEST_SOURCE_ROOT"),
                "loader_target": os.environ.get(
                    "HP_HULK2_TEST_LOADER_TARGET", "offline_dataset.OfflinePretrainDataset"),
                "loader_kwargs": {"masked_label_ids": [0, 2, 26, 27, 28, 29], "masked_token_ids": []},
                "pad_to_length": length,
            })

    def test_native_reader_eight_field_reference(self) -> None:
        """Compare an independent native process's source fields and snapshot fingerprints."""
        path = os.environ.get("HP_HULK2_TEST_NATIVE_REFERENCE")
        if not path:
            self.skipTest("Set HP_HULK2_TEST_NATIVE_REFERENCE to enable independent source parity")
        reference = json.loads(Path(path).read_text(encoding="utf-8"))
        length = reference["source_config"]["seq_length"]
        dataset = self.datasets[length]
        self.assertEqual(reference["source_config"]["tokenizer_vocab_size"], self.vocab_size)
        self.assertEqual(len(dataset), reference["dataset_length"])
        for relative, expected in reference["data_file_sha256"].items():
            source = (self.root / relative).resolve()
            self.assertTrue(source.is_relative_to(self.root.resolve()), "Reference paths must stay in the fixture")
            self.assertEqual(_file_digest(source), expected, relative)
        required = {"tokens", "labels", "loss_mask", "position_ids", "cu_seqlens",
                    "cu_seqlens_padded", "length", "max_seqlen"}
        for index, expected in reference["samples"].items():
            with self.subTest(source_index=index):
                raw = dataset.hulk_dataset[int(index)]
                self.assertEqual(set(raw), required)
                self.assertEqual({field: _signature(value) for field, value in raw.items()}, expected["fields"])

    def test_reader_and_adapter_preserve_targets_masks_and_documents(self) -> None:
        """Check first, second, midpoint and final source packs, including the valid-prefix length."""
        for length, dataset in self.datasets.items():
            for index in dict.fromkeys((0, 1, len(dataset) // 2, len(dataset) - 1)):
                with self.subTest(length=length, index=index):
                    raw = dataset.hulk_dataset[index]
                    batch = dataset[index]
                    tokens = torch.as_tensor(raw["tokens"]).reshape(-1)
                    labels = torch.as_tensor(raw["labels"]).reshape(-1)
                    mask = torch.as_tensor(raw["loss_mask"]).reshape(-1)
                    count = tokens.numel()
                    self.assertEqual(batch["input_ids"].device.type, "cpu")
                    self.assertEqual(tuple(batch["input_ids"].shape), (1, length))
                    self.assertEqual(int(batch["real_query_length"]), count)
                    torch.testing.assert_close(batch["input_ids"][0, :count], tokens.long())
                    torch.testing.assert_close(batch["labels"][0, :count], labels.long())
                    torch.testing.assert_close(batch["loss_mask"][0, :count], mask.long())
                    boundaries = torch.as_tensor(raw["cu_seqlens"]).long()
                    self.assertTrue(bool(torch.all(mask[boundaries[1:] - 1] == 0)))
                    expected = boundaries.tolist() + ([length] if count < length else [])
                    self.assertEqual(batch["cu_seq_lens"].tolist(), expected)
                    self.assertTrue(bool(torch.all(batch["input_ids"][0, count:] == 0)))
                    self.assertTrue(bool(torch.all(batch["labels"][0, count:] == -100)))
                    self.assertTrue(bool(torch.all(batch["loss_mask"][0, count:] == 0)))

    def test_real_packs_flow_through_cpu_loader_and_cp_runtime(self) -> None:
        """Inverse-map continuous CP slices, including actual runtime positions and source masks."""
        for length, dataset in self.datasets.items():
            batch = next(iter(DataLoader(dataset, batch_size=1, collate_fn=Hulk2PackedCollator(), num_workers=0)))
            raw = dataset.hulk_dataset[0]
            count = int(batch["real_query_length"])
            positions = torch.cat((torch.as_tensor(raw["position_ids"]).reshape(-1).long(),
                                   torch.arange(length - count))).unsqueeze(0)
            for cp_size in (1, 2, 8):
                reconstructed = {name: [] for name in ("input_ids", "shift_labels", "loss_mask", "position_ids")}
                for rank in range(cp_size):
                    with self.subTest(length=length, cp_size=cp_size, rank=rank):
                        context = DataLoaderParallelContext(cp_rank=rank, cp_world_size=cp_size)
                        runtime = TextParallelBatch(
                            mesh_context=SimpleNamespace(cp_size=cp_size, tp_size=1, sequence_parallel=False),
                            device="cpu", tokenizer=None, pp_shared_data=False,
                            data_config={"labels_are_shifted": True, "loss_mask_from_source": True,
                                         "create_attention_mask_in_dataloader": True},
                            dataloader_context=context, source_type="packed_text", attention_mode="compressed",
                            runtime_input_adapter=PackedAttentionRuntime(),
                        )
                        shard = runtime.cp_sharder.shard(batch)
                        self.assertEqual(int(shard["real_query_length"]), count)
                        model, loss = runtime(iter((batch,)))
                        self.assertEqual(tuple(model["cu_seq_lens_q"]), tuple(batch["cu_seq_lens"].tolist()))
                        reconstructed["input_ids"].append(model["input_ids"])
                        reconstructed["position_ids"].append(model["position_ids"])
                        reconstructed["shift_labels"].append(loss["shift_labels"])
                        reconstructed["loss_mask"].append(loss["loss_mask"])
                for name, expected in (("input_ids", batch["input_ids"]), ("shift_labels", batch["labels"]),
                                       ("loss_mask", batch["loss_mask"]), ("position_ids", positions)):
                    torch.testing.assert_close(torch.cat(reconstructed[name], dim=1), expected)

    def test_framework_dp_sampler_matches_optimizer_step_and_resume(self) -> None:
        """Compare global batch membership at compatible DP widths using consumed source samples."""
        for dataset in self.datasets.values():
            for batch_size in (16, 32):
                for dp_size in (1, 2, 4, 8, 16, 32):
                    with self.subTest(global_batch_size=batch_size, dp_world_size=dp_size):
                        options = dict(total_samples=len(dataset), micro_batch_size=1,
                                       global_batch_size=batch_size, dp_world_size=dp_size, sampler_type="single")
                        if batch_size % dp_size:
                            with self.assertRaises(ValueError):
                                build_dataset_batch_sampler(dp_rank=0, **options)
                            continue
                        first, resumed = [], []
                        for rank in range(dp_size):
                            sampler = build_dataset_batch_sampler(dp_rank=rank, **options)
                            other = build_dataset_batch_sampler(dp_rank=rank, consumed_samples=batch_size, **options)
                            micro_steps = batch_size // dp_size
                            first.extend(itertools.chain.from_iterable(itertools.islice(sampler, micro_steps)))
                            resumed.extend(itertools.chain.from_iterable(itertools.islice(other, micro_steps)))
                        self.assertEqual(sorted(first), list(range(batch_size)))
                        self.assertEqual(sorted(resumed), list(range(batch_size, 2 * batch_size)))
                        self.assertEqual(len(set(first)), batch_size)
