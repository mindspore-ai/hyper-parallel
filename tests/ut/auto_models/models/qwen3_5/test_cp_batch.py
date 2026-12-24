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
"""Cover Qwen3.6 GDN P2P batch preparation on CPU."""
from types import SimpleNamespace
from unittest import TestCase

import torch

from hyper_parallel.core.fully_shard.utils import apply_to_tensors
from hyper_parallel.data.batching import FixedBatchDataLoader, TextParallelBatch, build_online_text_collate_fn
from hyper_parallel.data.batching.packed_runtime import PackedLinearAttentionRuntime
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.models.qwen3_5.data.batch import GDNCPDataCollator, GDNCPParallelBatch
from tests.common.mark_utils import arg_mark

_DATA_CONFIG = {"create_attention_mask_in_dataloader": False, "labels_are_shifted": True}


class TestGDNCPBatch(TestCase):
    """Exercise configured collators and runtime adapters across CP slices."""

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_packed_batch_preserves_document_boundaries(self) -> None:
        """Feature: Multiple documents in one packed GDN P2P row.
        Description: Prepare two CP slices with a document spanning the CP cut.
        Expectation: Both slices use global document boundaries and document-relative positions.
        """
        mesh = SimpleNamespace(cp_size=2, tp_size=1, sequence_parallel=False)
        collate = build_online_text_collate_fn(mesh, pad_to_length=False, max_seq_len=4096)
        samples = [{"input_ids": torch.arange(length), "labels": torch.arange(1, length + 1)}
                   for length in (240, 81)]
        loader = FixedBatchDataLoader(dataset=samples, collate_fn=collate, batch_size=2)
        positions = torch.cat((torch.arange(240), torch.arange(81), torch.zeros(1, dtype=torch.long)))

        batch = next(iter(loader))

        self.assertEqual(batch["input_ids"].shape, (1, 322))
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 240, 321, 322])
        self.assertEqual(batch["labels"][0, -1].item(), IGNORE_INDEX)
        for rank in (0, 1):
            with self.subTest(rank=rank):
                context = DataLoaderParallelContext(cp_rank=rank, cp_world_size=2)
                runtime = TextParallelBatch(
                    mesh_context=mesh, device="cpu", tokenizer=None, data_config=_DATA_CONFIG,
                    pp_shared_data=False, dataloader_context=context,
                    source_type="online", attention_mode="compressed", reset_position_ids=True,
                    runtime_input_adapter=PackedLinearAttentionRuntime(dense_passthrough=True),
                )
                model, loss = runtime(iter((batch,)))
                model = apply_to_tensors(lambda tensor: tensor.clone(), model)
                self.assertEqual(model["input_ids"].shape, (1, 161))
                self.assertEqual(model["cu_seq_lens_q"], (0, 240, 321, 322))
                self.assertEqual(model["cu_seq_lens_k"], model["cu_seq_lens_q"])
                info = model["packed_sequence_info"]
                offsets = (0, 161) if rank == 0 else (0, 79, 160, 161)
                self.assertEqual(info.local_offsets, offsets)
                self.assertEqual(info.continues_next, rank == 0)
                self.assertEqual(info.continues_previous, rank == 1)
                torch.testing.assert_close(model["position_ids"][0], positions[rank * 161:(rank + 1) * 161])
                self.assertEqual(loss["loss_mask"].sum().item(), 161 - rank)

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_unpacked_batch_keeps_independent_rows(self) -> None:
        """Feature: Multiple rows in an unpacked GDN P2P micro-batch.
        Description: Load variable-length conversations and prepare both CP slices.
        Expectation: Each conversation occupies one row and padding never contributes to loss.
        """
        mesh = SimpleNamespace(cp_size=2, tp_size=1, sequence_parallel=False)
        collate = GDNCPDataCollator(mesh)
        samples = [{"input_ids": torch.arange(length) + offset, "labels": torch.arange(1, length + 1) + offset}
                   for length, offset in ((65, 0), (19, 100))]

        for count in (1, 2):
            loader = FixedBatchDataLoader(dataset=samples[:count], collate_fn=collate, batch_size=count)
            batch = next(iter(loader))
            self.assertEqual(batch["input_ids"].shape, (count, 128))
            self.assertEqual(batch["cu_seq_lens"].tolist(), [row * 128 for row in range(count + 1)])
            for row, sample in enumerate(samples[:count]):
                length = sample["input_ids"].numel()
                torch.testing.assert_close(batch["input_ids"][row, :length], sample["input_ids"])
                self.assertEqual(batch["labels"][row, length:].unique().tolist(), [IGNORE_INDEX])
            for rank in (0, 1):
                with self.subTest(count=count, rank=rank):
                    context = DataLoaderParallelContext(cp_rank=rank, cp_world_size=2)
                    runtime = GDNCPParallelBatch(
                        mesh_context=mesh, device="cpu", tokenizer=None, data_config=_DATA_CONFIG,
                        pp_shared_data=False, dataloader_context=context, source_type="online",
                    )
                    model, loss = runtime(iter((batch,)))
                    start = rank * 64
                    positions = torch.arange(start, start + 64).expand(count, -1)
                    torch.testing.assert_close(model["position_ids"], positions)
                    self.assertEqual(model["attention_mask"], {"full_attention": None, "linear_attention": None})
                    self.assertNotIn("packed_sequence_info", model)
                    labels = batch["labels"][:, start:start + 64]
                    torch.testing.assert_close(model["shift_labels"], labels)
                    torch.testing.assert_close(loss["loss_mask"].bool(), labels.ne(IGNORE_INDEX))

    @arg_mark(plat_marks=["cpu_linux", "cpu_macos"], level_mark="level0",
              card_mark="allcards", essential_mark="essential")
    def test_unpacked_collator_rejects_multiple_documents_per_row(self) -> None:
        """Feature: Document isolation in an unpacked GDN P2P batch.
        Description: Submit two documents already packed into one row.
        Expectation: The collator rejects the row before GDN can share its state across documents.
        """
        sample = {"input_ids": torch.arange(4), "labels": torch.arange(4),
                  "cu_seq_lens": torch.tensor([0, 2, 4])}
        with self.assertRaisesRegex(ValueError, "one conversation per batch row"):
            GDNCPDataCollator()([sample])
