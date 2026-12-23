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
"""Unit tests for chunked linear cross-entropy."""
# pylint: disable=not-callable

import os
import unittest
from typing import Optional
from unittest.mock import patch

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch  # pylint: disable=wrong-import-position
from torch.nn import functional  # pylint: disable=wrong-import-position

from hyper_parallel.components.losses import (  # pylint: disable=wrong-import-position
    ChunkedCausalLMLoss,
    chunked_cross_entropy,
)
from hyper_parallel.components.losses.chunked_cross_entropy import (  # pylint: disable=wrong-import-position
    _scale_weight_grad,
    _use_transposed_accumulator,
)


def _eager_loss(
    hidden_states: torch.Tensor,
    head_weight: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Return the full-logits FP32 summed cross-entropy reference."""
    logits = functional.linear(hidden_states, head_weight).float()
    return functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )


class TestChunkedCrossEntropy(unittest.TestCase):
    """Compare Chunk Loss with ordinary eager autograd."""

    def test_matches_eager_loss_and_scaled_gradients(self) -> None:
        """Feature: Chunked linear cross-entropy.

        Description: Compare uneven chunks and ignored labels under a non-unit loss scale.
        Expectation: Match the dense loss and the scaled gradients of both inputs.
        """
        torch.manual_seed(7)
        hidden = torch.randn(2, 7, 5, requires_grad=True)
        weight = torch.randn(13, 5, requires_grad=True)
        targets = torch.randint(0, 13, (2, 7))
        targets[0, 2] = -100
        targets[1, 6] = -100

        loss = chunked_cross_entropy(hidden, targets, weight, chunk_size=3)
        (loss * 0.37).backward()
        hidden_grad = hidden.grad.detach().clone()
        weight_grad = weight.grad.detach().clone()

        ref_hidden = hidden.detach().clone().requires_grad_()
        ref_weight = weight.detach().clone().requires_grad_()
        ref_loss = _eager_loss(ref_hidden, ref_weight, targets)
        (ref_loss * 0.37).backward()

        torch.testing.assert_close(loss, ref_loss, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(hidden_grad, ref_hidden.grad, rtol=1e-6, atol=2e-7)
        torch.testing.assert_close(weight_grad, ref_weight.grad, rtol=1e-6, atol=2e-7)

    def test_sliced_weight_matches_original_chunk_order(self) -> None:
        """
        Feature: Ordered chunked weight gradient accumulation.
        Description: Use padded rows, ignored targets and an uneven last chunk.
        Expectation: Loss and scaled gradients preserve the original bytes and strides.
        """
        torch.manual_seed(19)
        hidden = torch.randn(2, 7, 5, requires_grad=True)
        weight = torch.randn(13, 8)[:, :5].requires_grad_()
        targets = torch.randint(0, 13, (2, 7))
        targets[0, 2] = -100
        targets[:, -1] = -100
        scale = 0.375

        # Keep the original zero-initialized, ordered accumulation as the bitwise reference.
        expected_weight = torch.zeros_like(weight)
        expected_loss = torch.zeros(())
        expected_hidden = []
        for inputs, labels in zip(hidden.split(3, dim=1), targets.split(3, dim=1), strict=True):
            chunk_loss = _eager_loss(inputs.reshape(-1, 5), weight, labels)
            dx, dw = torch.autograd.grad(chunk_loss, (inputs, weight))
            expected_hidden.append(dx)
            expected_weight.add_(dw)
            expected_loss.add_(chunk_loss.detach())

        loss = chunked_cross_entropy(hidden, targets, weight, chunk_size=3)
        grad_hidden, grad_weight = torch.autograd.grad(loss * scale, (hidden, weight))
        for actual, expected in (
            (loss, expected_loss),
            (grad_hidden, torch.cat(expected_hidden, dim=1) * scale),
            (grad_weight, expected_weight * scale),
        ):
            self.assertEqual(actual.stride(), expected.stride())
            self.assertEqual(actual.dtype, expected.dtype)
            torch.testing.assert_close(
                actual.detach().reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8),
                rtol=0, atol=0,
            )

    def test_transposed_accumulator_requires_plain_matching_tensors(self) -> None:
        """
        Feature: Transposed gradient accumulation guards.
        Description: Check gradient layouts, dtype mismatches and tensor subclasses.
        Expectation: Only a plain column-major gradient with a matching row-major buffer qualifies.
        """
        buffer = torch.zeros(13, 5)
        grad = torch.randn(5, 13).t()
        self.assertTrue(_use_transposed_accumulator(buffer, grad))
        self.assertFalse(_use_transposed_accumulator(buffer, grad.contiguous()))
        self.assertFalse(_use_transposed_accumulator(torch.zeros_like(grad), grad))
        self.assertFalse(_use_transposed_accumulator(buffer, grad.double()))
        self.assertFalse(_use_transposed_accumulator(buffer, torch.nn.Parameter(grad)))
        self.assertFalse(_use_transposed_accumulator(torch.nn.Parameter(buffer), grad))

    def test_all_ignored_targets_produce_zero_loss_and_gradients(self) -> None:
        """Feature: Fully ignored local targets.

        Description: Backpropagate on a shard with no supervised rows.
        Expectation: Return zero loss and connected zero gradients for both inputs.
        """
        hidden = torch.randn(2, 5, 4, requires_grad=True)
        weight = torch.randn(9, 4, requires_grad=True)
        targets = torch.full((2, 5), -100, dtype=torch.long)

        loss = chunked_cross_entropy(hidden, targets, weight, chunk_size=2)
        loss.backward()

        torch.testing.assert_close(loss, torch.zeros_like(loss))
        torch.testing.assert_close(hidden.grad, torch.zeros_like(hidden))
        torch.testing.assert_close(weight.grad, torch.zeros_like(weight))

    def test_projects_only_supervised_rows_including_empty_shards(self) -> None:
        """Feature: Eager SFT projection compaction.

        Description: Trace actual linear inputs with mixed/all/zero supervision.
        Expectation: Project exactly the supervised rows within the old memory bound.
        """
        hidden = torch.randn(2, 5, 4, requires_grad=True)
        weight = torch.randn(9, 4, requires_grad=True)
        for count in (0, 3, 10):
            with self.subTest(valid_rows=count):
                targets = torch.full((2, 5), -100, dtype=torch.long)
                targets.view(-1)[:count] = 1
                rows = []
                linear = functional.linear

                def record_linear(
                    inputs: torch.Tensor, head: torch.Tensor, bias: Optional[torch.Tensor] = None,
                ) -> torch.Tensor:
                    """Record actual projected rows while retaining the original linear operation."""
                    rows.append(inputs.shape[0])
                    return linear(inputs, head, bias)

                with patch.object(functional, "linear", side_effect=record_linear):
                    loss = chunked_cross_entropy(hidden, targets, weight, chunk_size=2)
                self.assertEqual(sum(rows), count, f"projected rows={rows}, supervised={count}")
                self.assertTrue(all(size <= 4 for size in rows), f"chunk exceeded B * chunk_size: {rows}")
                torch.testing.assert_close(loss, _eager_loss(hidden, weight, targets))

    def test_disabled_compaction_keeps_ignored_rows_out_of_the_loss(self) -> None:
        """Feature: Optional eager row compaction.

        Description: Use partial and empty supervision with compaction disabled.
        Expectation: Project the original slices and preserve the masked objective and both gradients.
        """
        torch.manual_seed(12)
        hidden = torch.randn(1, 7, 4, requires_grad=True)
        weight = torch.randn(9, 4, requires_grad=True)
        for count in (0, 3):
            targets = torch.full((1, 7), -100, dtype=torch.long)
            targets[:, :count] = 1
            with patch.object(functional, "linear", wraps=functional.linear) as linear:
                loss = chunked_cross_entropy(hidden, targets, weight, chunk_size=3, skip_ignored_tokens=False)
            self.assertEqual([call.args[0].size(0) for call in linear.call_args_list], [3, 3, 1])
            expected = _eager_loss(hidden, weight, targets)
            torch.testing.assert_close(loss, expected)
            params = (hidden, weight)
            torch.testing.assert_close(torch.autograd.grad(loss, params), torch.autograd.grad(expected, params))

    def test_compiled_loss_replays_different_supervision_masks(self) -> None:
        """Feature: Chunk Loss with fixed projection shapes during capture.

        Description: Replay one graph with dense, mixed and fully ignored labels.
        Expectation: Loss and both gradients agree with eager selection for each mask.
        """
        torch.manual_seed(13)
        hidden = torch.randn(1, 7, 5, requires_grad=True)
        weight = torch.randn(9, 5, requires_grad=True)
        compiled = torch.compile(chunked_cross_entropy, backend="eager", fullgraph=True)
        for count in (7, 4, 0):
            with self.subTest(valid_rows=count):
                targets = torch.randint(0, 9, (1, 7))
                targets[:, count:] = -100
                actual = compiled(hidden, targets, weight, chunk_size=3)
                expected = chunked_cross_entropy(hidden, targets, weight, chunk_size=3)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, (hidden, weight)),
                    torch.autograd.grad(expected, (hidden, weight)),
                )

    def test_dense_batch_keeps_sequence_chunk_order(self) -> None:
        """Feature: Multi-example gradient accumulation.

        Description: Check the original sequence groups with a partial last chunk and padded weight rows.
        Expectation: Preserve per-chunk order, gradients and layout for dense inputs.
        """
        torch.manual_seed(19)
        hidden = torch.randn(2, 7, 5, requires_grad=True)
        weight = torch.randn(13, 8)[:, :5].requires_grad_()
        labels = torch.randint(0, 13, (2, 7))
        expected_dw = torch.zeros_like(weight)
        parts = []
        for chunk, target in zip(hidden.split(3, dim=1), labels.split(3, dim=1), strict=True):
            loss = _eager_loss(chunk.reshape(-1, 5), weight, target)
            dh, dw = torch.autograd.grad(loss, (chunk, weight))
            expected_dw.add_(dw)
            parts.append(dh)

        loss = chunked_cross_entropy(hidden, labels, weight, chunk_size=3)
        dh, dw = torch.autograd.grad(loss * 0.375, (hidden, weight))
        torch.testing.assert_close(loss, _eager_loss(hidden, weight, labels))
        torch.testing.assert_close(dh, torch.cat(parts, dim=1) * 0.375, rtol=0, atol=0, check_stride=True)
        torch.testing.assert_close(dw, expected_dw * 0.375, rtol=0, atol=0, check_stride=True)

    def test_noncontiguous_inputs_and_frozen_parameters(self) -> None:
        """Feature: Compacted loss autograd contracts.

        Description: Compare strided hidden states with either or both gradients enabled.
        Expectation: Match dense autograd and leave frozen inputs without gradients.
        """
        for need_hidden, need_weight in ((True, False), (False, True), (True, True), (False, False)):
            with self.subTest(hidden_grad=need_hidden, weight_grad=need_weight):
                hidden = torch.randn(2, 4, 5).transpose(1, 2).detach().requires_grad_(need_hidden)
                weight = torch.randn(9, 4, requires_grad=need_weight)
                reference_hidden = hidden.detach().clone().requires_grad_(need_hidden)
                reference_weight = weight.detach().clone().requires_grad_(need_weight)
                targets = torch.tensor([[1, -100, 3, -100, 2], [-100, 2, -100, 4, -100]])
                actual = chunked_cross_entropy(hidden, targets, weight, chunk_size=2)
                expected = _eager_loss(reference_hidden, reference_weight, targets)
                torch.testing.assert_close(actual, expected)
                if need_hidden or need_weight:
                    (actual * 0.3).backward()
                    (expected * 0.3).backward()
                for tensor, reference in ((hidden, reference_hidden), (weight, reference_weight)):
                    if tensor.requires_grad:
                        torch.testing.assert_close(tensor.grad, reference.grad)
                    else:
                        self.assertIsNone(tensor.grad)

    def test_weight_layout_and_repeated_backward(self) -> None:
        """Feature: Project weight gradients directly into their accumulation layout.

        Description: Compare sliced and transposed weights with ordered eager chunk derivatives.
        Expectation: Preserve gradient strides and apply a fresh scale on each backward.
        """
        torch.manual_seed(51)
        hidden = torch.randn(1, 9, 5, requires_grad=True)
        labels = torch.tensor([[1, 2, -7, 4, 0, -7, 3, 5, 2]])
        for weight in (torch.randn(11, 8)[:, :5], torch.randn(5, 11).t(), torch.randn(11, 10)[:, ::2]):
            with self.subTest(stride=weight.stride()):
                weight.requires_grad_()
                valid = labels.ne(-7)
                inputs = hidden[valid]
                expected_dw = torch.zeros_like(weight)
                expected_dh = torch.zeros_like(hidden)
                parts = []
                for chunk, target in zip(inputs.split(3), labels[valid].split(3), strict=True):
                    loss = functional.cross_entropy(functional.linear(chunk, weight), target, reduction="sum")
                    dh, dw = torch.autograd.grad(loss, (chunk, weight))
                    expected_dw.add_(dw)
                    parts.append(dh)
                expected_dh[valid] = torch.cat(parts)
                actual = chunked_cross_entropy(hidden, labels, weight, chunk_size=3, ignore_index=-7)
                for scale in (0.375, -1.25):
                    dh, dw = torch.autograd.grad(actual * scale, (hidden, weight), retain_graph=True)
                    torch.testing.assert_close(dh, expected_dh * scale, rtol=0, atol=0)
                    torch.testing.assert_close(dw, expected_dw * scale, rtol=0, atol=0, check_stride=True)

    def test_tiled_weight_scale_preserves_saved_gradient(self) -> None:
        """Feature: Mixed-dtype gradient scaling.

        Description: Force an uneven tile boundary and repeat with different FP32 scalars.
        Expectation: Match the product cast to BF16 without overwriting the saved FP32 matrix.
        """
        saved = torch.randn(11, 5, dtype=torch.float32)
        original = saved.clone()
        with patch("hyper_parallel.components.losses.chunked_cross_entropy._SCALE_TILE_ELEMENTS", 13):
            for factor in (0.00731, -3.25, 0.0):
                scale = torch.tensor(factor, dtype=torch.float32)
                actual = _scale_weight_grad(saved, scale, torch.bfloat16)
                torch.testing.assert_close(actual, (original * scale).bfloat16(), rtol=0, atol=0)
                torch.testing.assert_close(saved, original, rtol=0, atol=0)

    def test_fp32_accum_keeps_small_contributions_until_scaling(self) -> None:
        """Feature: Optional FP32 accumulation across chunks.

        Description: Each example contributes 256, 0.5 and 0.5 to one BF16 weight entry.
        Expectation: Preserve the two small contributions and scale the sum before rounding.
        """
        for batch in (1, 2):
            with self.subTest(batch=batch):
                hidden = torch.tensor([512, 0, 1, 0, 1], dtype=torch.bfloat16).view(1, 5, 1).repeat(batch, 1, 1)
                labels = torch.zeros(batch, 5, dtype=torch.long)
                weight = torch.zeros(2, 1, dtype=torch.bfloat16, requires_grad=True)
                default = chunked_cross_entropy(hidden, labels, weight, chunk_size=2)
                promoted = chunked_cross_entropy(hidden, labels, weight, chunk_size=2, fp32_accum=True)
                torch.testing.assert_close(default, promoted, rtol=0, atol=0)
                signs = torch.tensor([[-1.0], [1.0]])
                (low,) = torch.autograd.grad(default, weight)
                torch.testing.assert_close(low, (signs * (256 * batch)).bfloat16(), rtol=0, atol=0)
                for scale in (1.25, -0.375, 0.0):
                    (actual,) = torch.autograd.grad(promoted * scale, weight, retain_graph=True)
                    expected = (signs * (257 * batch * scale)).bfloat16()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_fp32_accum_masked_and_empty_shards(self) -> None:
        """Feature: Filtering with FP32 accumulation and bounded scaling.

        Description: Use an uneven tail and vary the number of supervised rows down to zero.
        Expectation: Only multi-chunk weights need FP32 storage; hidden gradients remain unchanged.
        """
        torch.manual_seed(17)
        hidden = torch.randn(1, 9, 5, dtype=torch.float16, requires_grad=True)
        weight = torch.randn(11, 5, dtype=torch.float16, requires_grad=True)
        labels = torch.arange(9).view(1, 9)
        for valid in (7, 2, 0):
            with self.subTest(valid=valid):
                targets = labels.masked_fill(labels >= valid, -100)
                actual = chunked_cross_entropy(hidden, targets, weight, chunk_size=3, fp32_accum=True)
                saved = actual.grad_fn.saved_tensors[1]
                self.assertEqual(saved.dtype, torch.float32 if valid > 3 else weight.dtype)
                reference = chunked_cross_entropy(hidden, targets, weight, chunk_size=3)
                (expected_hidden,) = torch.autograd.grad(reference * 0.37, hidden)
                with patch("hyper_parallel.components.losses.chunked_cross_entropy._SCALE_TILE_ELEMENTS", 13):
                    dh, dw = torch.autograd.grad(actual * 0.37, (hidden, weight))
                torch.testing.assert_close(dh, expected_hidden, rtol=0, atol=0)
                torch.testing.assert_close(dw, (saved * 0.37).to(weight.dtype), rtol=0, atol=0)
                if not valid:
                    torch.testing.assert_close(dw, torch.zeros_like(weight))

    def test_autocast_preserves_linear_backward_dtype(self) -> None:
        """Feature: Mixed precision with FP32 parameters.

        Description: Accumulate uneven chunks under CPU BF16 autocast.
        Expectation: Retain the FP32 gradients of the original autocast linear layer.
        """
        hidden = torch.randn(1, 7, 8, requires_grad=True)
        weight = torch.nn.Parameter(torch.randn(13, 8))
        labels = torch.arange(7).view(1, 7)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = chunked_cross_entropy(hidden, labels, weight, chunk_size=4)
        actual = torch.autograd.grad(loss, (hidden, weight))
        expected_dw = torch.zeros_like(weight)
        parts = []
        for chunk, target in zip(hidden.split(4, dim=1), labels.split(4, dim=1), strict=True):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = _eager_loss(chunk, weight, target)
            dh, dw = torch.autograd.grad(loss, (chunk, weight))
            expected_dw.add_(dw)
            parts.append(dh)
        torch.testing.assert_close(actual[0], torch.cat(parts, dim=1))
        torch.testing.assert_close(actual[1], expected_dw)

    def test_rejects_invalid_core_inputs(self) -> None:
        """Feature: Chunk loss input validation.

        Description: Pass invalid chunk sizes, target shapes and target dtypes.
        Expectation: Reject invalid dimensions and types before output projection.
        """
        hidden = torch.randn(1, 3, 4)
        targets = torch.randint(0, 7, (1, 3))
        weight = torch.randn(7, 4)

        with self.assertRaises(ValueError):
            chunked_cross_entropy(hidden, targets, weight, chunk_size=0)
        with self.assertRaises(ValueError):
            chunked_cross_entropy(hidden, targets[:, :-1], weight)
        with self.assertRaises(TypeError):
            chunked_cross_entropy(hidden, targets.int(), weight)
        with self.assertRaisesRegex(TypeError, "fp32_accum"):
            chunked_cross_entropy(hidden, targets, weight, fp32_accum="false")
        with self.assertRaisesRegex(TypeError, "fp32_accum"):
            ChunkedCausalLMLoss(fp32_accum=1)
        with self.assertRaisesRegex(TypeError, "skip_ignored_tokens"):
            ChunkedCausalLMLoss(skip_ignored_tokens="false")
        with self.assertRaisesRegex(TypeError, "skip_ignored_tokens"):
            chunked_cross_entropy(hidden, targets, weight, skip_ignored_tokens=0)


if __name__ == "__main__":
    unittest.main()
