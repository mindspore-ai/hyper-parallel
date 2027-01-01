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
"""Check native index-only metadata against independently computed slice costs."""
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import default_collate

from hyper_parallel.data.batching.build_dataloader import _native_metadata_provider, _trainer_model_batch_spec
from hyper_parallel.data.batching.get_batch import TextParallelBatch
from hyper_parallel.data.batching.runtime_input import PackedAttentionRuntime
from hyper_parallel.data.distributed import PackedCausalAttentionCostModel, packed_causal_text_metadata
from hyper_parallel.data.distributed.model_batch import ModelBatchLayout
from hyper_parallel.data.offline.blended_dataset import BlendedDataset
from hyper_parallel.data.offline.build_dataset import build_indexed_dataset
from hyper_parallel.data.offline.dataset import GPTDataset
from hyper_parallel.data.parallel import DataLoaderParallelContext
from hyper_parallel.trainer.config.data import DatasetConfig
from hyper_parallel.trainer.config.resolver import ConfigResolutionError, resolve_component
from tests.ut.data.indexed.test_indexed_dataset import _config, _write_records


class TestIndexedMetadata(unittest.TestCase):
    """Verify access through the default Trainer provider selection."""

    def setUp(self) -> None:
        """Prepare a shuffled two-record index with an empty intermediate document."""
        self.data = object.__new__(GPTDataset)
        self.data.config = SimpleNamespace(sequence_length=8, inter_document_masking=True)
        self.data.dataset = SimpleNamespace(sequence_lengths=np.array([5, 9, 3, 0]))
        self.data.document_index = np.array([2, 3, 0, 1])
        self.data.sample_index = np.array([[0, 0], [3, 0], [3, 8]])
        self.data.shuffle_index = np.array([1, 0])
        self.cost = PackedCausalAttentionCostModel()

    def test_shuffle_and_blend(self) -> None:
        """Feature: Index-only planning.
        Description: Read within one document and exactly up to a boundary through a repeated blend.
        Expectation: No token payload access, zero-length slices ignored, repeated indices stay in order.
        """
        blend = object.__new__(BlendedDataset)
        blend.datasets = [self.data, self.data]
        blend.dataset_index = np.array([1, 0, 1])
        blend.dataset_sample_index = np.array([1, 0, 0])
        provider = _native_metadata_provider(blend, self.cost)
        rows = provider.get_metadata_batch([2, 0, 1, 0])
        self.assertEqual([self.cost(row).llm for row in rows], [36, 21, 36, 21])
        self.assertEqual([row.features["document_count"] for row in rows], [1, 2, 1, 2])
        self.assertEqual(provider[0], _native_metadata_provider(self.data, self.cost)[1])
        self.assertIsNone(_native_metadata_provider(blend, None))
        blend.metadata = object()
        self.assertIs(_native_metadata_provider(blend, self.cost), blend.metadata)

    def test_yaml_blend_paths(self) -> None:
        """Feature: Indexed dataset configuration.
        Description: Resolve a list of weights and prefixes with the real dataset factory.
        Expectation: Preserve the sequence and reject a non-string prefix before starting workers.
        """
        paths = ["1", "/data/first", "2", "/data/second"]
        node = {
            "_target_": "hyper_parallel.data.text.build_dataset.build_indexed_text_dataset",
            "data_path": paths, "data_config": {"max_seq_len": 8},
        }
        config = resolve_component(node, annotation=DatasetConfig, path="$.dataset")
        self.assertEqual(config.to_dict()["data_path"], paths)
        node["data_path"] = ["1", 42]
        with self.assertRaises(ConfigResolutionError):
            resolve_component(node, annotation=DatasetConfig, path="$.dataset")

    def test_native_weighted_blend(self) -> None:
        """Feature: Native GPT metadata and packed batch delivery.
        Description: Mix document-aligned and split documents with a next-token label at each sample end.
        Expectation: Index-only costs match fetched rows, and single-row batches retain labels and EOD masks.
        """
        with TemporaryDirectory() as directory:
            first = _write_records(directory, "a", [[1, 999], [2, 999]] * 6)
            second = _write_records(directory, "b", [list(range(40, 60))])
            config = _config(directory, inter_document_masking=True, eod_mask_loss=True,
                             create_attention_mask_in_dataloader=True)
            data, _, _ = build_indexed_dataset(
                data_path=["1", first, "1", second], data_config=config, train_valid_test_num_samples=(8, 0, 0),
            )
            with patch.object(GPTDataset, "__getitem__", side_effect=AssertionError("unexpected payload read")):
                metadata = _native_metadata_provider(data, self.cost).get_metadata_batch(range(len(data)))
            layout = ModelBatchLayout(_trainer_model_batch_spec(SimpleNamespace(), default_collate, config, data))
            with self.assertRaisesRegex(ValueError, "labels_are_shifted=True"):
                TextParallelBatch(
                    SimpleNamespace(), torch.device("cpu"), config["tokenizer"], dict(config, labels_are_shifted=False),
                    False, source_type="offline", attention_mode="compressed",
                    runtime_input_adapter=PackedAttentionRuntime(), dataloader_context=DataLoaderParallelContext(),
                )
            runtime = TextParallelBatch(
                SimpleNamespace(), torch.device("cpu"), config["tokenizer"], config, False,
                source_type="packed_text", attention_mode="compressed", runtime_input_adapter=PackedAttentionRuntime(),
                dataloader_context=DataLoaderParallelContext(),
            )
            for index, row in enumerate(metadata):
                sample = data[index]
                self.assertEqual(row, packed_causal_text_metadata(sample))
                batch = default_collate([sample])
                layout.flatten(batch)
                model, loss = runtime(iter([batch]))
                torch.testing.assert_close(loss["labels"], batch["labels"])
                expected = batch["labels"].masked_fill(batch["input_ids"].eq(999), -100)
                torch.testing.assert_close(model["shift_labels"], expected)
                torch.testing.assert_close(loss["loss_mask"].bool(), batch["input_ids"].ne(999))

    def test_unsupported_records_fail_at_selection(self) -> None:
        """Feature: Index-only preconditions.
        Description: A shuffled partial last record or cross-document attention invalidates packed costs.
        Expectation: Reject both before entering the first distributed planning window.
        """
        self.data.sample_index[-1, 1] = 7
        with self.assertRaisesRegex(ValueError, "full GPT records"):
            _native_metadata_provider(self.data, self.cost)
        self.data.config.inter_document_masking = False
        with self.assertRaisesRegex(ValueError, "inter_document_masking"):
            _native_metadata_provider(self.data, self.cost)
