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
"""Packed logical batches preserve document, target and image coordinates through CP."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.compile import GraphCompiler, PassConfig
from hyper_parallel.data.batching.get_batch import OmniParallelBatch, TextParallelBatch
from hyper_parallel.data.batching.build_collate_fn import (
    TextPackingCollator, build_online_text_collate_fn, build_omni_collate_fn,
)
from hyper_parallel.data.batching.packing import SamplePacker
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.distributed.encoder_parallel.batch_input import EncoderParallelInputAdapter
from hyper_parallel.models.deepseek_v41.data.image_processor import image_token_types
from hyper_parallel.models.deepseek_v41.data.processor import DeepseekV41Runtime
from hyper_parallel.models.deepseek_v41.components.vision_attention import build_deepseek_v41_work_items
from hyper_parallel.trainer.runtime.loss_aggregation import count_loss_token


class TestPackedBatchFlattening(unittest.TestCase):
    """Logical rows keep their tokens, positions and supervision through CP/TP."""

    @staticmethod
    def _runtime(context, *, reset=False, shifted=True):
        return TextParallelBatch(
            mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu", tokenizer=None,
            data_config={"labels_are_shifted": shifted}, pp_shared_data=False, source_type="online",
            attention_mode="compressed", reset_position_ids=reset, dataloader_context=context,
            runtime_input_adapter=DeepseekV41Runtime(
                include_position_ids=False, include_image_sequence_start=False,
            ),
        )

    def test_kl_padding_is_independent_of_ce_supervision(self):
        """Both collators preserve real ignored tokens and mark only physical padding."""
        sample = {"input_ids": torch.arange(3), "labels": torch.tensor([-100, 2, -100]),
                  "cu_seq_lens": torch.tensor([0, 3])}
        for build in (build_online_text_collate_fn, build_omni_collate_fn):
            collate = build(max_seq_len=5, emit_token_valid_mask=True)
            result = collate([sample])
            self.assertEqual(result["token_valid_mask"].tolist(), [[True, True, True, False, False]])
            self.assertNotIn("token_valid_mask", build(max_seq_len=5)([sample]))
            self.assertNotIn("token_valid_mask", sample)

    def test_dynamic_graph_replays_auxiliary_padding_masks(self) -> None:
        """Reuse one graph when online padding changes the CP-local sequence length."""
        def loss(model, model_inputs):
            values = model(model_inputs["input_ids"]).mean(-1)
            return (values * model_inputs["kl_token_valid_mask"]
                    + values.square() * model_inputs["router_token_mask"]).mean()

        collate = TextPackingCollator(alignment_size=4, emit_token_valid_mask=True)
        for size in (1, 2):
            batch = self._runtime(DataLoaderParallelContext(cp_world_size=size, cp_rank=size - 1))
            model = torch.nn.Embedding(16, 4)
            compiler = GraphCompiler(model, loss, pass_config=PassConfig(fsdp_enabled=False), dynamic=True)
            with patch.object(compiler, "compile", wraps=compiler.compile) as capture:
                for length in (7, 15, 10):
                    ids = torch.arange(length)
                    inputs, _ = batch(iter([collate([{"input_ids": ids, "labels": ids}])]))
                    collate.mark_dynamic_inputs(inputs, None)
                    prepared = batch.runtime_input_adapter.prepare_graph_inputs(inputs)
                    model.zero_grad()
                    actual, _ = compiler.forward_backward(model_inputs=prepared)
                    expected = loss(model, inputs)
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(model.weight.grad, torch.autograd.grad(expected, model.weight)[0])
                self.assertEqual(capture.call_count, 1)

    def test_partial_input_masks_preserve_independent_row_offsets(self) -> None:
        """An externally supplied mask must cover exactly its own sample before packing."""
        left = {"input_ids": torch.arange(4), "labels": torch.arange(4)}
        right = {"input_ids": torch.arange(3), "labels": torch.arange(3),
                 "token_valid_mask": torch.tensor([True, True, False])}
        packed = SamplePacker().pack_selected_samples([left, right])
        self.assertEqual(packed["token_valid_mask"].tolist(), [True] * 6 + [False])
        rows = build_omni_collate_fn(max_seq_len=4)([left, right])
        self.assertEqual(rows["token_valid_mask"].tolist(), [[True] * 4, [True, True, False, False]])
        self.assertNotIn("token_valid_mask", left)
        for bad in (torch.ones(2, dtype=torch.bool), torch.ones(3, dtype=torch.int32)):
            with self.assertRaisesRegex(ValueError, "token_valid_mask"):
                SamplePacker().pack_selected_samples([left, {**right, "token_valid_mask": bad}])

    def test_multiple_rows_keep_documents_positions_and_masks_across_cp_tp(self):
        """Check arbitrary logical B and CP boundaries crossing rows and odd documents."""
        for batch_size, cp_size, position_mode in (
                (1, 1, "row"), (2, 2, "document"), (3, 4, "row"), (3, 2, "explicit")):
            batch = {
                "input_ids": torch.arange(batch_size * 12).reshape(batch_size, 12),
                "labels": torch.arange(batch_size * 12).reshape(batch_size, 12) + 1,
                "cu_seq_lens": torch.tensor([0] + [row * 12 + end for row in range(batch_size)
                                                   for end in (3, 10, 12)], dtype=torch.int32),
                "token_valid_mask": torch.tensor([[True] * 10 + [False] * 2]).expand(batch_size, -1),
                "loss_mask": torch.full((batch_size, 12), 0.5),
            }
            batch["labels"][:, 9:] = -100
            source_batch = dict(batch)
            expected_positions = torch.arange(12).expand(batch_size, -1)
            if position_mode == "document":
                expected_positions = torch.tensor([[0, 1, 2, 0, 1, 2, 3, 4, 5, 6, 0, 1]]).expand(batch_size, -1)
            elif position_mode == "explicit":
                expected_positions = batch["input_ids"] * 2 + 17
                source_batch["position_ids"] = expected_positions
            length = batch_size * 12 // cp_size
            for cp_rank in range(cp_size):
                with self.subTest(batch_size=batch_size, cp_size=cp_size, cp_rank=cp_rank,
                                  positions=position_mode):
                    wire = []
                    source = DataLoaderParallelContext(cp_world_size=cp_size, cp_rank=cp_rank,
                                                       tp_world_size=2, tp_rank=0, tp_group=object())
                    receiver = DataLoaderParallelContext(cp_world_size=cp_size, cp_rank=cp_rank,
                                                         tp_world_size=2, tp_rank=1, tp_group=source.tp_group,
                                                         build_on_rank=lambda: False)
                    reset = position_mode == "document"
                    with patch("hyper_parallel.data.parallel.batch_parallel.dist.broadcast",
                               side_effect=lambda tensor, wire=wire, **_: wire.append(tensor.clone())):
                        sent = self._runtime(source, reset=reset)(iter([source_batch]))
                    with patch("hyper_parallel.data.parallel.batch_parallel.dist.broadcast",
                               side_effect=lambda tensor, wire=wire, **_: tensor.copy_(wire.pop(0))):
                        received = self._runtime(receiver, reset=reset)(None)
                    self.assertFalse(wire)
                    interval = slice(cp_rank * length, (cp_rank + 1) * length)
                    for pair in (sent, received):
                        model, loss = dict(pair[0]), dict(pair[1])
                        self.assertEqual(loss.get("logical_batch_size", 1), batch_size)
                        self.assertNotIn("logical_batch_size", model)
                        torch.testing.assert_close(
                            model["kl_token_valid_mask"], batch["token_valid_mask"].reshape(1, -1)[:, interval])
                        self.assertIs(model["kl_token_valid_mask"], model["router_token_mask"])
                        torch.testing.assert_close(
                            model["input_ids"], batch["input_ids"].reshape(1, -1)[:, interval])
                        torch.testing.assert_close(
                            model["position_ids"], expected_positions.reshape(1, -1)[:, interval])
                        torch.testing.assert_close(
                            model["shift_labels"], batch["labels"].reshape(1, -1)[:, interval])
                        expected_mask = (model["shift_labels"] >= 0).float() * 0.5
                        torch.testing.assert_close(loss["loss_mask"], expected_mask)
                        packed = model["packed_seq_params"]
                        torch.testing.assert_close(packed.cu_seq_lens, batch["cu_seq_lens"])
                        self.assertEqual(packed.local_query_start, cp_rank * length)
                        self.assertEqual(packed.global_sequence_length, batch_size * 12)
            self.assertEqual(batch["input_ids"].shape, (batch_size, 12))
            self.assertNotIn("position_ids", batch)

    def test_unshifted_labels_shift_within_original_rows_before_cp(self):
        """Keep next-token targets crossing CP boundaries and ignore original row ends."""
        batch = {"input_ids": torch.arange(24).reshape(3, 8), "labels": torch.arange(24).reshape(3, 8),
                 "cu_seq_lens": torch.tensor([0, 8, 16, 24], dtype=torch.int32),
                 "loss_mask": torch.full((3, 8), 0.25)}
        expected = torch.tensor([[1, 2, 3, 4, 5, 6, 7, -100, 9, 10, 11, 12,
                                  13, 14, 15, -100, 17, 18, 19, 20, 21, 22, 23, -100]])
        for cp_rank in range(4):
            context = DataLoaderParallelContext(cp_world_size=4, cp_rank=cp_rank)
            runtime = self._runtime(context, shifted=False)
            runtime.eod_mask_loss = True
            runtime.tokenizer = SimpleNamespace(eod=9)
            model, loss = runtime(iter([batch]))
            torch.testing.assert_close(model["shift_labels"], expected[:, cp_rank * 6:(cp_rank + 1) * 6])
            mask = ((model["shift_labels"] >= 0) & (model["shift_labels"] != 9)).float() * 0.25
            torch.testing.assert_close(loss["loss_mask"], mask)

    def test_missing_row_boundary_is_rejected_before_cp(self):
        """Flattening must not silently merge two independent batch rows."""
        batch = {"input_ids": torch.ones(3, 4, dtype=torch.long), "labels": torch.ones(3, 4, dtype=torch.long),
                 "cu_seq_lens": torch.tensor([0, 12], dtype=torch.int32)}
        with self.assertRaisesRegex(ValueError, "row boundary"):
            self._runtime(DataLoaderParallelContext())(iter([batch]))


class TestPackedOmniBatch(unittest.TestCase):
    """Keep media, supervision and sample counts aligned when B rows become one."""

    @staticmethod
    def _batch(batch_size):
        tokens = torch.arange(batch_size * 16).reshape(batch_size, 16)
        types = torch.full_like(tokens, -1)
        types[0, :8] = types[-1, 8:] = image_token_types(2, 2)
        return {
            "input_ids": tokens, "labels": tokens.clone(),
            "cu_seq_lens": torch.arange(batch_size * 2 + 1, dtype=torch.int32) * 8,
            "token_types": types, "loss_mask": torch.ones_like(tokens, dtype=torch.float),
            "stream_loss_mask": torch.ones_like(tokens), "token_valid_mask": torch.ones_like(tokens, dtype=torch.bool),
            "pixel_values": torch.randn(8, 3, 2, 2), "image_patch_offsets": torch.tensor([0, 4, 8]),
            "image_vit_grid_hw": torch.tensor([[2, 2], [2, 2]]),
            "image_llm_grid_hw": torch.tensor([[2, 2], [2, 2]]),
            "image_batch_indices": torch.tensor([0, batch_size - 1]), "image_token_starts": torch.tensor([0, 8]),
        }

    def test_media_and_targets_before_cp_and_encoder_planning(self):
        """Multiple rows keep image order, local targets and independent document intervals."""
        for batch_size, cp_size in ((2, 1), (2, 2), (3, 4)):
            batch = self._batch(batch_size)
            expected_targets = torch.full_like(batch["labels"], -100)
            expected_targets[:, :-1] = batch["labels"][:, 1:]
            for cp_rank in range(cp_size):
                with self.subTest(batch=batch_size, cp=cp_size, rank=cp_rank):
                    context = DataLoaderParallelContext(cp_world_size=cp_size, cp_rank=cp_rank)
                    recorded = []

                    def preflight(value, record=recorded.append):
                        items = build_deepseek_v41_work_items(value)
                        record(items)
                        return items, "layout"

                    inner = DeepseekV41Runtime()
                    adapter = EncoderParallelInputAdapter(
                        runtime=SimpleNamespace(preflight_batch=preflight, finalize_plan=lambda *args: args),
                        inner=inner,
                    )
                    runtime = OmniParallelBatch(mesh_context=SimpleNamespace(sequence_parallel=False),
                                                device="cpu", runtime_input_adapter=adapter,
                                                dataloader_context=context)
                    model, loss = runtime(iter([batch]))
                    local_length = batch_size * 16 // cp_size
                    interval = slice(cp_rank * local_length, (cp_rank + 1) * local_length)
                    self.assertEqual(model["input_ids"].shape, (1, local_length))
                    torch.testing.assert_close(model["shift_labels"], expected_targets.reshape(1, -1)[:, interval])
                    self.assertIs(loss["shift_labels"], model["shift_labels"])
                    torch.testing.assert_close(model["position_ids"],
                                               (torch.arange(batch_size * 16) % 16)[None, interval])
                    expected_mask = expected_targets.ne(-100).reshape(1, -1)[:, interval]
                    torch.testing.assert_close(loss["loss_mask"], expected_mask.float())
                    torch.testing.assert_close(loss["stream_loss_mask"], expected_mask.long())
                    self.assertEqual(loss["logical_batch_size"], batch_size)
                    self.assertNotIn("logical_batch_size", model)
                    self.assertEqual([item.decoder_token_start for item in recorded[0]],
                                     [0, (batch_size - 1) * 16 + 8])
                    self.assertTrue(all(item.batch_index == 0 for item in recorded[0]))
                    torch.testing.assert_close(model["pixel_values"], batch["pixel_values"])
                    torch.testing.assert_close(model["packed_seq_params"].cu_seq_lens, batch["cu_seq_lens"])
            self.assertEqual(batch["image_batch_indices"].tolist(), [0, batch_size - 1])
            self.assertEqual(batch["image_token_starts"].tolist(), [0, 8])
            self.assertNotIn("shift_labels", batch)

    def test_explicit_positions_and_aligned_targets_are_preserved(self):
        """Processor-supplied positions and prealigned targets are never shifted twice."""
        batch = self._batch(3)
        batch["position_ids"] = batch["input_ids"] * 3
        batch["shift_labels"] = batch["labels"] + 5
        batch["loss_mask"][:, -1] = 0.25
        runtime = OmniParallelBatch(mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu",
                                    runtime_input_adapter=DeepseekV41Runtime(include_position_ids=False),
                                    dataloader_context=DataLoaderParallelContext())
        model, loss = runtime(iter([batch]))
        for field in ("position_ids", "shift_labels"):
            torch.testing.assert_close(model[field], batch[field].reshape(1, -1))
        torch.testing.assert_close(loss["loss_mask"], batch["loss_mask"].reshape(1, -1))

    def test_single_row_targets_before_cp(self):
        """Count every caption target once, including the first token of the next CP shard."""
        labels = torch.tensor([[-100] * 6 + list(range(8, 17)) + [1]])
        batch = {"input_ids": torch.arange(16).reshape(1, 16), "labels": labels,
                 "cu_seq_lens": torch.tensor([0, 16], dtype=torch.int32),
                 "stream_loss_mask": labels.ne(-100).long()}
        expected = torch.tensor([[-100] * 5 + list(range(8, 17)) + [1, -100]])
        for cp in (1, 2, 4):
            for rank in range(cp):
                runtime = OmniParallelBatch(
                    mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu",
                    runtime_input_adapter=DeepseekV41Runtime(),
                    dataloader_context=DataLoaderParallelContext(cp_world_size=cp, cp_rank=rank),
                )
                model, loss = runtime(iter([batch]))
                if cp == 1:
                    self.assertNotIn("shift_labels", model)
                    continue
                local = expected.chunk(cp, dim=1)[rank]
                torch.testing.assert_close(model["shift_labels"], local)
                torch.testing.assert_close(loss["loss_mask"], local.ne(-100))
                torch.testing.assert_close(loss["stream_loss_mask"], local.ne(-100).long())
                self.assertIs(model["shift_labels"], loss["shift_labels"])
                aligned = dict(batch, shift_labels=expected, loss_mask=expected.ne(-100))
                prealigned, _ = runtime(iter([aligned]))
                torch.testing.assert_close(prealigned["shift_labels"], local)
        self.assertNotIn("shift_labels", batch)

    def test_prealigned_targets_default_mask_before_cp(self):
        """Infer masks from prealigned labels while preserving explicit target weights."""
        labels = torch.tensor([[-100] * 6 + list(range(8, 17)) + [1]])
        shifted = torch.tensor([[-100] * 5 + list(range(8, 17)) + [1, -100]])
        batch = {"input_ids": torch.arange(16).reshape(1, 16), "labels": labels,
                 "shift_labels": shifted, "cu_seq_lens": torch.tensor([0, 16], dtype=torch.int32)}
        default_mask = shifted.ge(0)
        explicit_mask = default_mask.float() * 0.25
        explicit_mask[:, 5] = 0
        for cp in (1, 2, 4):
            counts = [0, 0, 0]
            for rank in range(cp):
                with self.subTest(cp=cp, rank=rank):
                    runtime = OmniParallelBatch(
                        mesh_context=SimpleNamespace(sequence_parallel=False), device="cpu",
                        runtime_input_adapter=DeepseekV41Runtime(),
                        dataloader_context=DataLoaderParallelContext(cp_world_size=cp, cp_rank=rank),
                    )
                    for index, (source, mask) in enumerate((
                            (batch, default_mask),
                            (dict(batch, loss_mask=default_mask), default_mask),
                            (dict(batch, loss_mask=explicit_mask), explicit_mask))):
                        model, loss = runtime(iter([source]))
                        torch.testing.assert_close(model["shift_labels"], shifted.chunk(cp, dim=1)[rank])
                        torch.testing.assert_close(loss["loss_mask"], mask.chunk(cp, dim=1)[rank])
                        counts[index] += count_loss_token(loss)["foundation_tokens"].item()
            self.assertEqual(counts, [10, 10, 9], f"CP={cp}: expected [10, 10, 9], got {counts}")
        self.assertNotIn("loss_mask", batch)
        torch.testing.assert_close(batch["shift_labels"], shifted)

    def test_invalid_image_row_fails_before_transport(self):
        """Do not silently place a malformed image in the next packed row."""
        for index, start in ((3, 0), (-1, 0), (1, 9)):
            with self.subTest(index=index, start=start):
                batch = self._batch(3)
                batch["image_batch_indices"][0] = index
                batch["image_token_starts"][0] = start
                with self.assertRaisesRegex(ValueError, "original packed row"):
                    DeepseekV41Runtime().prepare_packed_batch(batch)
