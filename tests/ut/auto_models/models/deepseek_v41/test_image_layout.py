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
"""Check DeepSeek-V4.1 image inputs for joint graph training."""

import unittest
from types import SimpleNamespace
from unittest.mock import mock_open, patch

import torch
from torch.utils import _pytree

from hyper_parallel.data.batching.runtime_input import RuntimeInputContext
from hyper_parallel.models.deepseek_v41.adapter.data.image_layout import (
    IMAGE_FIELDS, ImageLayout, build_image_layout,
)
from hyper_parallel.models.deepseek_v41.adapter.data.image_processor import image_token_types
from hyper_parallel.models.deepseek_v41.adapter.data.runtime import DeepseekV41Runtime
from hyper_parallel.models.deepseek_v41.adapter.pipeline import _MPipeVision
from hyper_parallel.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41Model, _insert_image_rows
from tests.ut.auto_models.models.deepseek_v41.test_modeling_deepseek_v41 import _config


def _batch(start: int) -> dict:
    types = torch.full((2, 12), -1)
    types[1, start:start + 5] = image_token_types(1, 2)
    types[0, 1:7] = image_token_types(2, 1)
    return {
        "input_ids": torch.zeros_like(types),
        "token_types": types,
        "pixel_values": torch.randn(12, 3, 2, 2, requires_grad=True),
        "image_patch_offsets": torch.tensor([0, 6, 12]),
        "image_vit_grid_hw": torch.tensor([[2, 3], [3, 2]]),
        "image_llm_grid_hw": torch.tensor([[1, 2], [2, 1]]),
        "image_batch_indices": torch.tensor([1, 0]),
        "image_token_starts": torch.tensor([start, 1]),
    }


def _layout(data: dict):
    return build_image_layout(data["token_types"], data["pixel_values"], *(data[key] for key in IMAGE_FIELDS))


class TestImageLayout(unittest.TestCase):
    """Exercise independent images, padded spatial merging and replay metadata."""

    def test_merge_backward(self) -> None:
        """Match eager values and gradients for both images, text and all vision parameters."""
        config = _config()
        config.v41_vision_enabled = True
        config.v41_vision_downsample_ratio = 2
        with patch("hyper_parallel.models.deepseek_v41.modeling_deepseek_v41.Path.open",
                   mock_open(read_data='{"layer_ids": []}')):
            model = DeepseekV41Model(config)
        data = _batch(4)
        embeddings = torch.randn(2, 12, 16, requires_grad=True)
        pixels = data["pixel_values"]
        first = model.aligner(model.vision(pixels[:6], 2, 3), 2, 3)
        second = model.aligner(model.vision(pixels[6:], 3, 2), 3, 2)
        expected = embeddings.clone()
        expected[1, 4:9] = torch.stack((model.image_start, first[0], first[1], model.image_newline, model.image_end))
        expected[0, 1:7] = torch.stack((model.image_start, second[0], model.image_newline,
                                       second[1], model.image_newline, model.image_end))
        owner = _MPipeVision(model.vision, model.aligner, config.hidden_size)
        patches, geometry = owner.take_inputs(dict(data))
        torch.testing.assert_close(owner(patches, geometry), torch.cat((first, second)), rtol=0, atol=0)
        inputs = {key: data[key] for key in (*IMAGE_FIELDS, "pixel_values")}
        kwargs = {
            "input_ids": data["input_ids"],
            "inputs_embeds": embeddings,
            "token_types": data["token_types"],
            "image_inputs": inputs,
            "image_sequence_start": 0,
            "encoder_parallel_plan": None,
        }
        raw = model._prepare_image_embeddings(**kwargs)
        actual = model._prepare_image_embeddings(**kwargs, image_layout=_layout(data))
        torch.testing.assert_close(raw, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        targets = (embeddings, data["pixel_values"], model.image_start, model.image_end, model.image_newline,
                   *model.vision.parameters(), *model.aligner.parameters())
        weights = torch.randn_like(actual)
        reference = torch.autograd.grad(expected, targets, weights)
        gradients = torch.autograd.grad(actual, targets, weights)
        for got, want in zip(gradients, reference, strict=True):
            torch.testing.assert_close(got, want)

    def test_per_image_reduction(self) -> None:
        """Match the original per-image assignment exactly, including marker gradients."""
        cases = [[(2, 2), (2, 2)], [(3, 1), (1, 4), (2, 3)]]
        cases.extend([(1 + i % 3, 1 + i % 4) for i in range(count)] for count in range(1, 9))
        for dtype in (torch.float32, torch.bfloat16):
            for shapes in cases:
                with self.subTest(dtype=dtype, shapes=shapes):
                    self._check_reduction(dtype, shapes)

    def _check_reduction(self, dtype: torch.dtype, shapes: list[tuple[int, int]]) -> None:
        """Compare image rows and marker gradients with per-image assignment."""
        def tensor(rows: int) -> torch.Tensor:
            return torch.randn(rows, 16, dtype=dtype, requires_grad=True)

        markers = [tensor(1).squeeze(0) for _ in range(3)]
        model = SimpleNamespace(image_start=markers[0], image_end=markers[1], image_newline=markers[2])
        grids = tuple((h, w, h, w) for h, w in shapes)
        features = [tensor(h * w) for h, w in shapes]
        types = torch.cat([image_token_types(h, w) for h, w in shapes]).unsqueeze(0)
        embeddings = tensor(types.numel()).unsqueeze(0)
        layout = ImageLayout(grids, torch.arange(types.numel()))
        records = []
        start = 0
        for (h, w), feature in zip(shapes, features, strict=True):
            records.append((0, start, h, w, feature))
            start += h * (w + 1) + 2
        expected = DeepseekV41Model._merge_image_embeddings(model, embeddings, types, records, 0)
        actual = _insert_image_rows(model, embeddings, features, layout)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        weights = torch.randn_like(embeddings)
        if shapes == [(2, 2), (2, 2)]:
            # Cancellation distinguishes per-image reduction from a single scatter-add.
            weights[0, [3, 6, 11, 14], 0] = weights.new_tensor([2**26, 1, -(2**26), 1])
        targets = (embeddings, *features, *markers)
        reference = torch.autograd.grad(expected, targets, weights)
        gradients = torch.autograd.grad(actual, targets, weights)
        for got, want in zip(gradients, reference, strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)

    def test_replay(self) -> None:
        """Keep moved positions as tensors and detect different aspect ratios in the TreeSpec."""
        first, moved, resized = _batch(0), _batch(3), _batch(0)
        resized["image_vit_grid_hw"][0] = torch.tensor([1, 6])
        values, spec = _pytree.tree_flatten(_layout(first))
        moved_values, moved_spec = _pytree.tree_flatten(_layout(moved))
        self.assertEqual(spec, moved_spec)
        self.assertNotEqual(spec, _pytree.tree_structure(_layout(resized)))
        self.assertEqual(values[0][0].item(), 12)
        self.assertEqual(_pytree.tree_unflatten(moved_values, spec).positions[0].item(), 15)

    def test_validation(self) -> None:
        """Reject malformed batches before building a graph."""
        for key in ("image_token_starts", "token_types", "image_patch_offsets", "image_batch_indices"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                batch = _batch(3)
                batch[key].zero_()
                _layout(batch)

    def test_shared_layout(self) -> None:
        """Prepare once for eager and reuse the same layout on the graph boundary."""
        batch = _batch(3)
        batch["cu_seq_lens"] = torch.tensor([0, 12, 24], dtype=torch.int32)
        context = RuntimeInputContext((1, 24), {}, {}, {})
        runtime = DeepseekV41Runtime()
        flat = runtime.prepare_packed_batch(batch)
        for field in ("input_ids", "token_types"):
            flat[field] = flat[field].reshape(1, -1)
        inputs = {**flat, **runtime.build_runtime_inputs(batch=flat, context=context)}
        graph = runtime.prepare_graph_inputs(inputs)
        self.assertIs(inputs["image_layout"], graph["image_layout"])
        self.assertEqual(inputs["image_layout"].positions.tolist(), [15, 16, 17, 18, 19, 1, 2, 3, 4, 5, 6])
        for key in IMAGE_FIELDS:
            self.assertIn(key, inputs)
            self.assertNotIn(key, graph)
        text = {"input_ids": flat["input_ids"], "cu_seq_lens": flat["cu_seq_lens"]}
        self.assertNotIn("image_layout", runtime.build_runtime_inputs(batch=text, context=context))

    def test_sequence_shards_defer_local_coordinates(self) -> None:
        """Keep CP and SP rank zero on the same local merge path as other ranks."""
        batch = _batch(3)
        batch["input_ids"] = batch["input_ids"][:1]
        batch["token_types"] = batch["token_types"][:1]
        runtime = DeepseekV41Runtime()
        for axis in ("tp", "cp"):
            batch["cu_seq_lens"] = torch.tensor([0, 24 if axis == "cp" else 12], dtype=torch.int32)
            context = RuntimeInputContext((1, 12), {}, {axis: 2}, {"sequence_parallel": True})
            inputs = runtime.build_runtime_inputs(batch=batch, context=context)
            self.assertNotIn("image_layout", inputs)
            with self.assertRaisesRegex(ValueError, "complete decoder sequence"):
                runtime.prepare_graph_inputs({**batch, **inputs})
