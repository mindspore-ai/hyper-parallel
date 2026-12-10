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
"""Cover the packed-source loss-mask opt-in on the text batch runtime."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from hyper_parallel.data.batching.build_collate_fn import TextPackingCollator
from hyper_parallel.data.batching.get_batch import TextParallelBatch
from hyper_parallel.data.batching.runtime_input import PackedAttentionRuntime
from hyper_parallel.data.constants import IGNORE_INDEX
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext


def _packed_batch(sequence_length: int = 64, document_ends: tuple = (32, 64)) -> dict:
    """Build one packed row whose labels are pre-shifted and whose mask is not derivable."""
    tokens = torch.arange(1, sequence_length + 1, dtype=torch.int64)
    labels = torch.cat((tokens[1:], torch.tensor([IGNORE_INDEX], dtype=torch.int64)))
    # The source mask zeroes every second token, which still carries supervision in labels:
    # that is the whole reason the packed source must supply it instead of ``labels >= 0``.
    loss_mask = torch.ones(1, sequence_length, dtype=torch.int64)
    loss_mask[0, ::2] = 0
    loss_mask[0, -1] = 0
    boundaries = torch.tensor((0, *document_ends), dtype=torch.int32)
    return {
        "input_ids": tokens.unsqueeze(0),
        "labels": labels.unsqueeze(0),
        "loss_mask": loss_mask,
        "cu_seq_lens": boundaries,
        # Raw packed row count: batch metadata a model runtime may read, never a forward kwarg.
        "real_query_length": torch.tensor(sequence_length, dtype=torch.int64),
    }


def _runtime(cp_rank: int, cp_size: int, *, source_type: str = "packed_text", **data_config) -> TextParallelBatch:
    """Build the runtime with a Trainer-supplied dataloader context (never a private one)."""
    config = {"create_attention_mask_in_dataloader": True, "labels_are_shifted": True, **data_config}
    mesh = SimpleNamespace(cp_size=cp_size, tp_size=1, sequence_parallel=False)
    context = DataLoaderParallelContext(cp_rank=cp_rank, cp_world_size=cp_size)
    return TextParallelBatch(
        mesh_context=mesh, device="cpu", tokenizer=None, data_config=config,
        pp_shared_data=False, dataloader_context=context, source_type=source_type,
        attention_mode="compressed", runtime_input_adapter=PackedAttentionRuntime(),
    )


class TestLossMaskFromSource(TestCase):
    """Exercise the opt-in flag, its guards, and CP slicing of the source mask."""

    def test_tp_receiver_gets_the_original_source_mask(self) -> None:
        """Use the existing mapping transport to retain source supervision on TP receivers."""
        batch = _packed_batch()
        metadata = []
        tensors = []
        state = {"source": True, "cursor": 0}

        def broadcast_objects(objects, **_kwargs):
            """Replay the source's tensor metadata on the receiver without a process group."""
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

        outputs = []
        with patch("torch.distributed.broadcast_object_list", side_effect=broadcast_objects), \
                patch("torch.distributed.broadcast", side_effect=broadcast_tensor):
            for rank in (0, 1):
                state["source"] = rank == 0
                context = DataLoaderParallelContext(
                    tp_rank=rank, tp_world_size=2, tp_source_rank=0, tp_group="mock_tp_group",
                )
                runtime = TextParallelBatch(
                    mesh_context=SimpleNamespace(cp_size=1, tp_size=2, sequence_parallel=False),
                    device="cpu", tokenizer=None, pp_shared_data=False,
                    data_config={"labels_are_shifted": True, "loss_mask_from_source": True,
                                 "create_attention_mask_in_dataloader": True},
                    dataloader_context=context, source_type="packed_text", attention_mode="compressed",
                    runtime_input_adapter=PackedAttentionRuntime(),
                )
                outputs.append(runtime(iter((batch,))))
        for model, loss in outputs:
            torch.testing.assert_close(model["input_ids"], batch["input_ids"])
            torch.testing.assert_close(loss["shift_labels"], batch["labels"])
            torch.testing.assert_close(loss["loss_mask"], batch["loss_mask"])
            self.assertEqual(tuple(model["cu_seq_lens_q"]), tuple(batch["cu_seq_lens"].tolist()))
        self.assertEqual(state["cursor"], len(tensors))

    def test_default_keeps_derived_mask_for_existing_sources(self) -> None:
        """Feature: Default behaviour for every existing dataset.

        Description: Build a packed runtime without the opt-in flag.
        Expectation: The sharder slices no extra fields and the mask stays ``labels >= 0``.
        """
        batch = _packed_batch()
        runtime = _runtime(0, 1)

        self.assertFalse(runtime.loss_mask_from_source)
        self.assertIsNone(runtime.cp_sharder.token_fields)
        derived = runtime._build_loss_mask(batch)
        torch.testing.assert_close(derived, (batch["labels"] >= 0).to(dtype=torch.int64))

    def test_opt_in_rejects_non_packed_sources(self) -> None:
        """Feature: Opt-in scope.

        Description: Enable the flag for a non packed text source.
        Expectation: Construction fails instead of silently ignoring the flag.
        """
        with self.assertRaisesRegex(ValueError, "loss_mask_from_source requires source_type='packed_text'"):
            _runtime(0, 1, source_type="online", loss_mask_from_source=True)

    def test_cp_slices_source_mask_and_keeps_global_boundaries(self) -> None:
        """Feature: Context-parallel slicing of the packed mask.

        Description: Shard one packed row over CP 1, 2 and 8.
        Expectation: Each rank sees its own token interval, the mask is not rebuilt, and
            ``cu_seq_lens`` stays global.
        """
        batch = _packed_batch()
        runtime = _runtime(0, 1, loss_mask_from_source=True)
        self.assertEqual(runtime.cp_sharder.token_fields, frozenset({"input_ids", "labels", "loss_mask"}))

        for cp_size in (1, 2, 8):
            local = 64 // cp_size
            for cp_rank in range(cp_size):
                with self.subTest(cp_size=cp_size, cp_rank=cp_rank):
                    sharded = _runtime(cp_rank, cp_size, loss_mask_from_source=True).cp_sharder.shard(batch)
                    start = cp_rank * local
                    torch.testing.assert_close(sharded["input_ids"], batch["input_ids"][:, start:start + local])
                    torch.testing.assert_close(sharded["loss_mask"], batch["loss_mask"][:, start:start + local])
                    torch.testing.assert_close(sharded["cu_seq_lens"], batch["cu_seq_lens"])

    def test_source_mask_is_used_and_differs_from_labels(self) -> None:
        """Feature: Mask ownership.

        Description: Run the full batch call for CP 1, 2 and 8 and compare with the derived mask.
        Expectation: The loss mask equals the sliced source mask and is unequal to ``labels >= 0``.
        """
        batch = _packed_batch()
        derived = (batch["labels"] >= 0).to(dtype=torch.int64)

        for cp_size in (1, 2, 8):
            local = 64 // cp_size
            for cp_rank in range(cp_size):
                with self.subTest(cp_size=cp_size, cp_rank=cp_rank):
                    model, loss = _runtime(cp_rank, cp_size, loss_mask_from_source=True)(iter((batch,)))
                    start = cp_rank * local
                    expected = batch["loss_mask"][:, start:start + local]
                    self.assertEqual(model["input_ids"].shape, (1, local))
                    torch.testing.assert_close(loss["loss_mask"], expected)
                    self.assertEqual(loss["loss_mask"].dtype, torch.int64)
                    self.assertFalse(torch.equal(loss["loss_mask"], derived[:, start:start + local]))
                    self.assertGreaterEqual(int((expected == 0).sum()), 1)

    def test_missing_or_malformed_mask_is_not_silently_derived(self) -> None:
        """Feature: Fail-closed validation.

        Description: Enable the opt-in and drop, reshape or retype the mask.
        Expectation: Each case raises a descriptive error instead of using ``labels >= 0``.
        """
        runtime = _runtime(0, 1, loss_mask_from_source=True)
        batch = _packed_batch()

        missing = dict(batch)
        missing.pop("loss_mask")
        with self.assertRaisesRegex(ValueError, "carries no loss_mask"):
            runtime._build_loss_mask(missing)

        wrong_shape = dict(batch)
        wrong_shape["loss_mask"] = torch.ones(1, 32, dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "match input_ids shape"):
            runtime._build_loss_mask(wrong_shape)

        float_mask = dict(batch)
        float_mask["loss_mask"] = torch.ones(1, 64, dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "integer or bool loss_mask"):
            runtime._build_loss_mask(float_mask)

        bool_mask = dict(batch)
        bool_mask["loss_mask"] = batch["loss_mask"].to(dtype=torch.bool)
        self.assertEqual(runtime._build_loss_mask(bool_mask).dtype, torch.int64)

    def test_collate_pads_source_mask_with_zero(self) -> None:
        """Feature: Padding contribution.

        Description: Pack two variable-length rows that both carry a mask into one row.
        Expectation: The padded tail keeps ``loss_mask == 0`` and ``labels == -100``.
        """
        collate = TextPackingCollator(alignment_size=1, pad_to_length=32)
        samples = [
            {"input_ids": torch.arange(1, 21), "labels": torch.arange(1, 21),
             "loss_mask": torch.ones(20, dtype=torch.int64)},
            {"input_ids": torch.arange(1, 11), "labels": torch.arange(1, 11),
             "loss_mask": torch.ones(10, dtype=torch.int64)},
        ]
        batch = collate(samples)

        self.assertEqual(batch["input_ids"].shape, (1, 32))
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 20, 30, 32])
        self.assertEqual(batch["loss_mask"].shape, (1, 32))
        self.assertEqual(batch["loss_mask"][0, 30:].tolist(), [0, 0])
        self.assertEqual(batch["labels"][0, 30:].tolist(), [IGNORE_INDEX, IGNORE_INDEX])

    def test_position_reset_is_unchanged_by_the_flag(self) -> None:
        """Feature: Position semantics.

        Description: Compare CP slices of one packed row with the mask flag off and on.
        Expectation: Packed text resets positions per document, and enabling the mask flag
            does not change them.
        """
        batch = _packed_batch(document_ends=(32, 64))
        for cp_rank in (0, 1):
            with self.subTest(cp_rank=cp_rank):
                baseline = _runtime(cp_rank, 2)(iter((batch,)))[0]["position_ids"]
                enabled = _runtime(cp_rank, 2, loss_mask_from_source=True)(iter((batch,)))[0]["position_ids"]
                torch.testing.assert_close(enabled, baseline)
                torch.testing.assert_close(
                    enabled[0], torch.arange(0, 32, dtype=torch.int64))

    def test_real_query_length_survives_slicing_without_becoming_a_model_input(self) -> None:
        """Feature: Packed batch metadata.

        Description: Slice one packed row over CP and split model from loss inputs.
        Expectation: ``real_query_length`` keeps its global value on every rank (it is not a
            token field) and is never forwarded as a model argument.
        """
        batch = _packed_batch()
        for cp_size in (1, 2, 8):
            for cp_rank in range(cp_size):
                with self.subTest(cp_size=cp_size, cp_rank=cp_rank):
                    runtime = _runtime(cp_rank, cp_size, loss_mask_from_source=True)
                    sharded = runtime.cp_sharder.shard(batch)
                    self.assertEqual(int(sharded["real_query_length"]), 64)
                    self.assertEqual(tuple(sharded["cu_seq_lens"].tolist()), (0, 32, 64))
                    model, loss = runtime(iter((batch,)))
                    self.assertNotIn("real_query_length", model)
                    self.assertNotIn("real_query_length", loss)
