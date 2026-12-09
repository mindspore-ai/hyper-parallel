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
"""DeepSeek decoder merge receives the TP-local token view after embedding."""

from types import SimpleNamespace
import unittest

import torch

from hyper_parallel.distributed.encoder_parallel.planning import DecoderSequenceLayout
from hyper_parallel.data.batching.runtime_input import RuntimeInputContext
from hyper_parallel.models.deepseek_v41.adapter.data.runtime import DeepseekV41Runtime
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Model
from hyper_parallel.models.deepseek_v41.adapter.data.image_processor import (
    IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START,
)


class TestEncoderMerge(unittest.TestCase):
    """Keep CP-local input IDs and route only local auxiliary rows to merge."""

    def test_merge_uses_tp_local_token_types_and_global_start(self):
        """Feature: DeepSeek image merge after TP reduce-scatter.

        Description: Prepare a CP0/TP3 decoder shard from CP-local token types.
        Expectation: Merge receives [96,128) and active anchors enter backward.
        """
        context = SimpleNamespace(cp_size=2, tp_size=4, cp_rank=0, tp_rank=3,
                                  sequence_parallel=True)
        layout = DecoderSequenceLayout.build(mesh_context=context, cp_local_length=128)
        vision_anchor = torch.zeros((), requires_grad=True)
        parameter_anchor = torch.zeros((), requires_grad=True)
        captured = []

        def _merge(hidden, local_types, records, global_start, **_kwargs):
            captured.append((local_types, records, global_start))
            return hidden

        model = SimpleNamespace(
            embed_tokens=lambda input_ids: torch.ones((1, 32, 8), requires_grad=True),
            _merge_image_embeddings=_merge,
            image_start=parameter_anchor,
            image_end=torch.zeros(()),
            image_newline=torch.zeros(()),
        )
        item = SimpleNamespace(batch_index=0, decoder_token_start=96, metadata={"llm_hw": (1, 1)})
        feature = torch.zeros((1, 8))
        record = (item, feature)
        plan = SimpleNamespace(
            encode_and_route=lambda _image_inputs: ([record], vision_anchor),
            decoder_layout=layout,
            active=True,
        )
        token_types = torch.arange(128).unsqueeze(0)
        output = DeepseekV41Model._prepare_image_embeddings(  # pylint: disable=protected-access
            model, input_ids=torch.zeros(1, 128, dtype=torch.long), inputs_embeds=None,
            token_types=token_types, image_inputs={name: None for name in (
                "pixel_values", "image_patch_offsets", "image_vit_grid_hw", "image_llm_grid_hw",
                "image_batch_indices", "image_token_starts",
            )}, image_sequence_start=0, encoder_parallel_plan=plan,
        )
        self.assertEqual(output.shape, (1, 32, 8))
        self.assertEqual(len(captured), 1)
        self.assertTrue(torch.equal(captured[0][0], token_types[:, 96:128]))
        self.assertEqual(captured[0][1][0][:4], (0, 96, 1, 1))
        self.assertIs(captured[0][1][0][4], feature)
        self.assertEqual(captured[0][2], 96)
        output.sum().backward()
        self.assertIsNotNone(vision_anchor.grad)
        self.assertIsNotNone(parameter_anchor.grad)

    def test_disabled_encoder_merges_the_tp_local_image_interval(self):
        """Feature: native visual path with Decoder sequence parallelism.

        Description: Merge a repeated visual record on one TP-local shard.
        Expectation: Token types and image start use the same TP interval as the active path.
        """
        captured = []
        model = SimpleNamespace(
            embed_tokens=lambda _input_ids: torch.ones((1, 32, 8)),
            _collect_image_records=lambda *_args: ["image-record"],
            _merge_image_embeddings=lambda hidden, types, records, start, **_kwargs: (
                captured.append((types, records, start)) or hidden
            ),
        )
        token_types = torch.arange(128).unsqueeze(0)
        image_inputs = {name: None for name in (
            "pixel_values", "image_patch_offsets", "image_vit_grid_hw", "image_llm_grid_hw",
            "image_batch_indices", "image_token_starts",
        )}

        DeepseekV41Model._prepare_image_embeddings(  # pylint: disable=protected-access
            model, input_ids=torch.zeros(1, 128, dtype=torch.long), inputs_embeds=None,
            token_types=token_types, image_inputs=image_inputs,
            image_sequence_start=96, encoder_parallel_plan=None,
        )

        self.assertEqual(len(captured), 1)
        self.assertTrue(torch.equal(captured[0][0], token_types[:, 96:128]))
        self.assertEqual(captured[0][1:], (["image-record"], 96))

    def test_runtime_image_start_follows_sequence_parallel_shard(self):
        """Feature: runtime image insertion coordinate under Decoder SP.

        Description: Build runtime inputs for CP1/TP3 from CP-local position metadata.
        Expectation: The image start points to the TP-local global token interval.
        """
        batch = {
            "input_ids": torch.zeros(1, 128, dtype=torch.long),
            "cu_seq_lens": torch.tensor([0, 256], dtype=torch.int32),
        }
        context = RuntimeInputContext(
            local_input_shape=(1, 128), parallel_ranks={"cp": 1, "tp": 3},
            parallel_sizes={"cp": 2, "tp": 4}, options={"sequence_parallel": True},
        )
        runtime = DeepseekV41Runtime()

        result = runtime.build_runtime_inputs(batch=batch, context=context)

        self.assertEqual(result["image_sequence_start"], 224)
        self.assertEqual(int(result["position_ids"][0, 0]), 128)
        self.assertEqual(result["packed_seq_params"].local_query_start, 128)
        no_sp_context = RuntimeInputContext(
            local_input_shape=(1, 128), parallel_ranks={"cp": 1, "tp": 3},
            parallel_sizes={"cp": 2, "tp": 4}, options={"sequence_parallel": False},
        )
        no_sp = runtime.build_runtime_inputs(batch=batch, context=no_sp_context)
        self.assertEqual(no_sp["image_sequence_start"], 128)

    def test_partial_feature_rows_preserve_merge_and_all_gradients(self):
        """Feature: image features routed as exact row intervals.

        Description: Compare full records with local subsets across marker-only shards.
        Expectation: Embeddings, marker gradients and image gradients match exactly.
        """
        torch.manual_seed(18)
        model = SimpleNamespace(image_start=torch.randn(4, requires_grad=True),
                                image_end=torch.randn(4, requires_grad=True),
                                image_newline=torch.randn(4, requires_grad=True))
        features = (torch.randn(4, 4, requires_grad=True), torch.randn(2, 4, requires_grad=True))
        types = torch.zeros(1, 20, dtype=torch.long)
        types[0, :8] = torch.tensor([IMAGE_START, IMAGE, IMAGE, IMAGE_NEW_LINE,
                                    IMAGE, IMAGE, IMAGE_NEW_LINE, IMAGE_END])
        types[0, 12:17] = torch.tensor([IMAGE_START, IMAGE, IMAGE, IMAGE_NEW_LINE, IMAGE_END])
        records = [(0, 0, 2, 2, features[0]), (0, 12, 1, 2, features[1])]
        markers = (model.image_start, model.image_end, model.image_newline)
        for start in (0, 4, 8, 12, 16):
            with self.subTest(start=start):
                hidden = torch.randn(1, 4, 4, requires_grad=True)
                full = DeepseekV41Model._merge_image_embeddings(  # pylint: disable=protected-access
                    model, hidden, types[:, start:start + 4], records, start)
                partial, row_starts = [], []
                for batch, token, height, width, feature in records:
                    before = max(0, min(height * (width + 1), start - token - 1))
                    after = max(0, min(height * (width + 1), start + 4 - token - 1))
                    first = before // (width + 1) * width + min(before % (width + 1), width)
                    last = after // (width + 1) * width + min(after % (width + 1), width)
                    partial.append((batch, token, height, width, feature[first:last]))
                    row_starts.append(first)
                actual = DeepseekV41Model._merge_image_embeddings(  # pylint: disable=protected-access
                    model, hidden, types[:, start:start + 4], partial, start, row_starts)
                torch.testing.assert_close(actual, full, rtol=0, atol=0)
                expected_grad = torch.autograd.grad(full.square().sum(), (hidden, *features, *markers))
                actual_grad = torch.autograd.grad(actual.square().sum(), (hidden, *features, *markers))
                for result, reference in zip(actual_grad, expected_grad):
                    torch.testing.assert_close(result, reference, rtol=0, atol=0)

    def test_flattened_rows_keep_cross_cp_image_values_and_gradients(self):
        """Compare original B3 image insertion with four contiguous flat CP intervals."""
        model = SimpleNamespace(image_start=torch.ones(4, requires_grad=True),
                                image_end=torch.full((4,), 2.0, requires_grad=True),
                                image_newline=torch.full((4,), 3.0, requires_grad=True))
        features = (torch.arange(16, dtype=torch.float).reshape(4, 4).requires_grad_(),
                    torch.arange(16, 32, dtype=torch.float).reshape(4, 4).requires_grad_())
        markers = (model.image_start, model.image_end, model.image_newline)
        hidden = torch.arange(3 * 16 * 4, dtype=torch.float).reshape(3, 16, 4).requires_grad_()
        types = torch.full((3, 16), -1, dtype=torch.long)
        image_types = torch.tensor([IMAGE_START, IMAGE, IMAGE, IMAGE_NEW_LINE,
                                    IMAGE, IMAGE, IMAGE_NEW_LINE, IMAGE_END])
        types[0, 8:] = image_types
        types[2, :8] = image_types
        original = [(0, 8, 2, 2, features[0]), (2, 0, 2, 2, features[1])]
        expected = DeepseekV41Model._merge_image_embeddings(  # pylint: disable=protected-access
            model, hidden, types, original, 0)
        batch = {"input_ids": torch.zeros(3, 16), "image_batch_indices": torch.tensor([0, 2]),
                 "image_token_starts": torch.tensor([8, 0]), "image_llm_grid_hw": torch.tensor([[2, 2], [2, 2]])}
        prepared = DeepseekV41Runtime().prepare_packed_batch(batch)
        records = [(0, int(start), 2, 2, feature)
                   for start, feature in zip(prepared["image_token_starts"], features)]
        pieces = []
        for start in range(0, 48, 12):
            pieces.append(DeepseekV41Model._merge_image_embeddings(  # pylint: disable=protected-access
                model, hidden.reshape(1, 48, 4)[:, start:start + 12],
                types.reshape(1, 48)[:, start:start + 12], records, start))
        actual = torch.cat(pieces, dim=1)
        torch.testing.assert_close(actual, expected.reshape(1, 48, 4), rtol=0, atol=0)
        expected_grad = torch.autograd.grad(expected.square().sum(), (hidden, *features, *markers), retain_graph=True)
        actual_grad = torch.autograd.grad(actual.square().sum(), (hidden, *features, *markers))
        for result, reference in zip(actual_grad, expected_grad):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
