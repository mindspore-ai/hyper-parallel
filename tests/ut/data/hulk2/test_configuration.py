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
"""Resolve and assemble the Hulk2 packed data fragment without building a model."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import yaml

from hyper_parallel.data.batching import FixedBatchDataLoader
from hyper_parallel.data.batching.get_batch import TextParallelBatch
from hyper_parallel.data.batching.runtime_input import PackedAttentionRuntime
from hyper_parallel.data.hulk2 import build_dataset as hulk2_build
from hyper_parallel.data.hulk2.hulk2_dataset import Hulk2PackedDataset
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.trainer.config.data import DataLoaderConfig, DatasetConfig
from hyper_parallel.trainer.config.resolver import resolve_component
from hyper_parallel.trainer.text_trainer import TextTrainer

_FRAGMENT = Path(__file__).resolve().parents[4] / "examples" / "data" / "hulk2_packed.yaml"
_SEQUENCE_LENGTH = 64
_DOCUMENT_ENDS = (32, 64)


class _StubReader:
    """Stand-in for the external Hulk2 reader: two documents, shifted labels, source mask.

    The signature mirrors the real ``OfflinePretrainDataset`` constructor instead of accepting
    ``**kwargs``: an unexpected key (for example ``tokenizer_pad``) must raise here rather than
    be silently swallowed by the stub.
    """

    def __init__(
            self,
            manifest: str,
            batches_dir: str,
            *,
            seq_length: int,
            vocab_size: int,
            pad_id: int,
            masked_label_ids: list[int] | None = None,
            masked_token_ids: list[int] | None = None,
            source_root: str | None = None,
    ) -> None:
        """Keep the builder's arguments so a mis-wired recipe still fails here."""
        self.manifest = manifest
        self.batches_dir = batches_dir
        self.seq_length = seq_length
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.masked_label_ids = masked_label_ids
        self.masked_token_ids = masked_token_ids
        self.source_root = source_root

    def __len__(self) -> int:
        """Return the number of packed samples."""
        return 1

    def __getitem__(self, index: int) -> dict:
        """Return one valid packed sample whose mask is not derivable from labels."""
        tokens = torch.arange(_SEQUENCE_LENGTH, dtype=torch.int64)
        labels = torch.cat((tokens[1:], torch.tensor([-100], dtype=torch.int64)))
        loss_mask = torch.ones(_SEQUENCE_LENGTH, dtype=torch.int64)
        loss_mask[::2] = 0
        loss_mask[torch.tensor(_DOCUMENT_ENDS) - 1] = 0
        boundaries = torch.tensor((0, *_DOCUMENT_ENDS), dtype=torch.int64)
        return {
            "tokens": tokens,
            "labels": labels,
            "loss_mask": loss_mask,
            "cu_seqlens": boundaries,
            "cu_seqlens_padded": boundaries,
        }


def _load_fragment() -> tuple[DatasetConfig, DataLoaderConfig]:
    """Resolve the YAML fragment through the public config resolver."""
    node = yaml.safe_load(_FRAGMENT.read_text(encoding="utf-8"))
    dataset = resolve_component(node["dataset"], annotation=DatasetConfig, path="$.dataset")
    dataloader = resolve_component(node["dataloader"], annotation=DataLoaderConfig, path="$.dataloader")
    return dataset, dataloader


class TestHulk2PackedConfiguration(unittest.TestCase):
    """Verify the fragment resolves and assembles through the real Trainer builders."""

    def _build(self, cp_size: int = 1):
        """Resolve the fragment, build every component on CPU, and return the runtime."""
        dataset_config, dataloader_config = _load_fragment()
        context = DataLoaderParallelContext(cp_rank=0, cp_world_size=cp_size)
        mesh = SimpleNamespace(cp_size=cp_size, tp_size=1, dp_size=1, sequence_parallel=False)
        data_config = dict(dataset_config.data_config)
        # addCleanup owns the lifetime, so the context manager form would clean up twice.
        tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / data_config["split"]).mkdir()
        (root / data_config["manifest_name"]).write_text("{}", encoding="utf-8")
        data_config.update({
            "data_root": str(root),
            "loader_target": "tests.ut.data.hulk2.test_configuration._StubReader",
            # Keep the CPU fixture small; the fragment itself declares the 65,536 contract.
            "seq_length": _SEQUENCE_LENGTH,
            "max_seq_len": _SEQUENCE_LENGTH,
            "pad_to_length": _SEQUENCE_LENGTH,
        })

        with mock.patch.object(hulk2_build, "_resolve_loader", return_value=_StubReader):
            dataset = dataset_config.target.build(data_config=data_config, transform=None)
        # The reader signature is explicit, so a stray key (tokenizer_pad/tokenizer_eod) would
        # already have raised above; these checks pin what the reader actually received.
        self.assertEqual(dataset.hulk_dataset.pad_id, 0)
        self.assertEqual(dataset.hulk_dataset.masked_label_ids, [0, 2, 26, 27, 28, 29])
        self.assertEqual(dataset.hulk_dataset.masked_token_ids, [])
        self.assertIsInstance(dataset, Hulk2PackedDataset)

        base = SimpleNamespace(
            config=SimpleNamespace(
                dataset=dataset_config,
                dataloader=dataloader_config,
                training=SimpleNamespace(global_batch_size=2, micro_batch_size=1),
            ),
            mesh=mesh,
            dataloader_context=context,
            device="cpu",
            tokenizer=None,
            monitor=None,
        )
        trainer = SimpleNamespace(base=base)
        TextTrainer._build_collate_fn(trainer)
        TextTrainer._build_get_batch(trainer)
        return dataset, base

    def test_fragment_resolves_to_the_packed_contract(self) -> None:
        """Feature: Fragment resolution.

        Description: Resolve the dataset and dataloader sections and inspect the contract.
        Expectation: The packed source, source mask, shifted labels and document attention are
            all declared, and the collator and runtime targets use the intended classes.
        """
        dataset_config, dataloader_config = _load_fragment()
        config = dataset_config.data_config

        self.assertIsNone(dataset_config.data_transform)
        # Sampled from my_workspace/xunfei/hulk2-64k-data-sampling.md: one pack is 65,536
        # tokens of the globally shuffled reference index, and the reader vocabulary is the
        # source vocabulary (131,632), not the model embedding size.
        self.assertEqual(config["seq_length"], 65536)
        self.assertEqual(config["max_seq_len"], 65536)
        self.assertEqual(config["pad_to_length"], 65536)
        self.assertEqual(config["split"], "bsz_1_seq_65536_global_shuf")
        self.assertEqual(config["vocab_size"], 131632)
        self.assertEqual(config["pad_id"], 0)
        # PAD travels to the reader as the builder's top-level pad_id; the standalone reader
        # constructor has no tokenizer_pad/tokenizer_eod argument, so those keys must be absent.
        self.assertNotIn("tokenizer_pad", config["loader_kwargs"])
        self.assertNotIn("tokenizer_eod", config["loader_kwargs"])
        # EOD=2 belongs to the reader's fixed semantics; data_config only informs the runtime.
        self.assertEqual(config["eod_token_id"], 2)
        self.assertEqual(config["loader_kwargs"]["masked_label_ids"], [0, 2, 26, 27, 28, 29])
        self.assertEqual(config["loader_kwargs"]["masked_token_ids"], [])
        self.assertTrue(config["keep_loss_mask"])
        self.assertTrue(config["labels_are_shifted"])
        self.assertTrue(config["loss_mask_from_source"])
        self.assertTrue(config["create_attention_mask_in_dataloader"])
        self.assertEqual(dataloader_config.target.batch_size, 1)
        self.assertEqual(dataloader_config.sampler_type, "single")
        self.assertIs(dataloader_config.collate_fn.callable, hulk2_build.Hulk2PackedCollator)
        self.assertIs(dataloader_config.target.callable, FixedBatchDataLoader)
        self.assertEqual(dataloader_config.get_batch.source_type, "packed_text")
        self.assertEqual(dataloader_config.get_batch.attention_mode, "compressed")

    def test_trainer_builders_assemble_and_batch_keeps_source_semantics(self) -> None:
        """Feature: Real assembly through TextTrainer hooks.

        Description: Build the collator and batch runtime with the Trainer's own builders and
            run one CPU get_batch. Only contiguous CP is covered: the reference's static CP4
            layout is a separate transport and is not exercised or relaxed here.
        Expectation: Labels stay right-shifted once, the source mask survives, CP boundaries
            stay global, positions restart inside every document, and ``real_query_length``
            stays batch metadata instead of a model forward argument.
        """
        dataset, base = self._build()

        sample = dataset[0]
        self.assertEqual(sample["labels"][0, -1].item(), -100)
        self.assertTrue(torch.equal(sample["labels"][0, :-1], sample["input_ids"][0, 1:]))
        # Every packed batch carries the raw row count as a scalar int64 for model runtimes.
        self.assertEqual(sample["real_query_length"].ndim, 0)
        self.assertEqual(sample["real_query_length"].dtype, torch.int64)
        self.assertEqual(int(sample["real_query_length"]), _SEQUENCE_LENGTH)

        batch = base.collate_fn([sample])
        model, loss = base.get_batch(iter((batch,)))

        self.assertEqual(base.num_micro_batches, 2)
        self.assertEqual(model["input_ids"].shape, sample["input_ids"].shape)
        self.assertNotIn("real_query_length", model)
        torch.testing.assert_close(loss["labels"], sample["labels"])
        torch.testing.assert_close(loss["loss_mask"], sample["loss_mask"])
        self.assertFalse(torch.equal(loss["loss_mask"], (loss["labels"] >= 0).to(torch.int64)))
        # Positions must equal the raw reader's per-document ramp, rebuilt by the new master
        # packed_text contract; the retired B77 "no reset" recipe is not the new fact.
        sharded = base.get_batch.cp_sharder.shard(batch)
        documents = sharded["cu_seq_lens"].tolist()
        expected_positions = torch.cat([
            torch.arange(end - start, dtype=torch.int64)
            for start, end in zip(documents[:-1], documents[1:])
        ])
        torch.testing.assert_close(model["position_ids"][0], expected_positions)
        self.assertEqual(tuple(model["cu_seq_lens_q"]), tuple(documents))

    def test_real_query_length_is_metadata_not_a_model_argument(self) -> None:
        """Feature: Packed batch metadata transport.

        Description: Push one batch through the CP sharder and the TP mapping transport, then
            split model and loss inputs.
        Expectation: ``real_query_length`` survives both transports unchanged (it is not a
            token field) and never appears in the model forward inputs.
        """
        batch = {
            "input_ids": torch.arange(_SEQUENCE_LENGTH).unsqueeze(0),
            "labels": torch.arange(_SEQUENCE_LENGTH).unsqueeze(0),
            "loss_mask": torch.ones(1, _SEQUENCE_LENGTH, dtype=torch.int64),
            "cu_seq_lens": torch.tensor((0, *_DOCUMENT_ENDS), dtype=torch.int32),
            "real_query_length": torch.tensor(_SEQUENCE_LENGTH, dtype=torch.int64),
        }
        dataset_config, dataloader_config = _load_fragment()
        runtime = TextParallelBatch(
            mesh_context=SimpleNamespace(cp_size=2, tp_size=1, dp_size=1, sequence_parallel=False),
            device="cpu", tokenizer=None, pp_shared_data=False,
            data_config=dataset_config.data_config,
            dataloader_context=DataLoaderParallelContext(cp_rank=1, cp_world_size=2),
            source_type=dataloader_config.get_batch.source_type,
            attention_mode=dataloader_config.get_batch.attention_mode,
            runtime_input_adapter=PackedAttentionRuntime(),
        )
        sharded = runtime.cp_sharder.shard(batch)
        self.assertEqual(int(sharded["real_query_length"]), _SEQUENCE_LENGTH)
        self.assertEqual(tuple(sharded["cu_seq_lens"].tolist()), (0, *_DOCUMENT_ENDS))

        model_inputs, loss_inputs = runtime._split_model_and_loss_inputs(
            dict(sharded, position_ids=runtime._build_local_position_ids(
                sharded["input_ids"], sharded["cu_seq_lens"])), {})
        self.assertNotIn("real_query_length", model_inputs)
        self.assertNotIn("real_query_length", loss_inputs)

        metadata = []
        tensors = []
        state = {"source": True, "cursor": 0}

        def broadcast_objects(objects, **_kwargs):
            """Replay the source's mapping metadata on the receiver without a group."""
            if state["source"]:
                metadata.extend(deepcopy(objects[0]))
            else:
                objects[0] = deepcopy(metadata)

        def broadcast_tensor(tensor, **_kwargs):
            """Replay the source tensor payloads in collective order."""
            if state["source"]:
                tensors.append(tensor.clone())
            else:
                tensor.copy_(tensors[state["cursor"]])
                state["cursor"] += 1

        transported = []
        with mock.patch("torch.distributed.broadcast_object_list", side_effect=broadcast_objects), \
                mock.patch("torch.distributed.broadcast", side_effect=broadcast_tensor):
            for tp_rank in (0, 1):
                state["source"] = tp_rank == 0
                context = DataLoaderParallelContext(
                    tp_rank=tp_rank, tp_world_size=2, tp_source_rank=0, tp_group="mock_tp_group",
                )
                receiver = TextParallelBatch(
                    mesh_context=SimpleNamespace(cp_size=1, tp_size=2, dp_size=1, sequence_parallel=False),
                    device="cpu", tokenizer=None, pp_shared_data=False,
                    data_config=dataset_config.data_config,
                    dataloader_context=context, source_type="packed_text",
                    attention_mode="compressed", runtime_input_adapter=PackedAttentionRuntime(),
                )
                model, _ = receiver(iter((batch,)))
                transported.append(model)
        for model in transported:
            self.assertNotIn("real_query_length", model)

    def test_context_parallel_slices_mask_and_keeps_boundaries(self) -> None:
        """Feature: Packed batch over context parallelism.

        Description: Assemble the same fragment for CP=2 and CP=8 slices.
        Expectation: Each rank receives its token interval, the mask is sliced with it, and the
            global document boundaries survive.
        """
        for cp_size in (2, 8):
            for cp_rank in range(cp_size):
                with self.subTest(cp_size=cp_size, cp_rank=cp_rank):
                    dataset_config, dataloader_config = _load_fragment()
                    context = DataLoaderParallelContext(cp_rank=cp_rank, cp_world_size=cp_size)
                    mesh = SimpleNamespace(cp_size=cp_size, tp_size=1, dp_size=1, sequence_parallel=False)
                    base = SimpleNamespace(
                        config=SimpleNamespace(
                            dataset=dataset_config,
                            dataloader=dataloader_config,
                            training=SimpleNamespace(global_batch_size=cp_size, micro_batch_size=1),
                        ),
                        mesh=mesh,
                        dataloader_context=context,
                        device="cpu",
                        tokenizer=None,
                        monitor=None,
                    )
                    TextTrainer._build_collate_fn(SimpleNamespace(base=base))
                    TextTrainer._build_get_batch(SimpleNamespace(base=base))
                    sample = _StubReader(
                        "m", "d", seq_length=_SEQUENCE_LENGTH, vocab_size=131632, pad_id=0)[0]
                    tokens = sample["tokens"].unsqueeze(0)
                    labels = sample["labels"].unsqueeze(0)
                    mask = sample["loss_mask"].unsqueeze(0)
                    boundaries = sample["cu_seqlens"]
                    packed = {
                        "input_ids": tokens,
                        "labels": labels,
                        "loss_mask": mask,
                        "cu_seq_lens": boundaries,
                    }
                    model, loss = base.get_batch(iter((packed,)))
                    local = _SEQUENCE_LENGTH // cp_size
                    start = cp_rank * local
                    torch.testing.assert_close(loss["loss_mask"], mask[:, start:start + local])
                    self.assertEqual(model["input_ids"].shape, (1, local))
                    self.assertEqual(tuple(model["cu_seq_lens_q"]), (0, *_DOCUMENT_ENDS))
