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
"""Unit tests for model-owned runtime input extensions."""

import unittest
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

from hyper_parallel.data.batching.build_collate_fn import build_online_text_collate_fn
from hyper_parallel.data.batching.get_batch import OmniParallelBatch, TextParallelBatch
from hyper_parallel.data.batching.runtime_input import (
    AttentionRuntime,
    IndexedBoundaryResolver,
    PackedAttentionRuntime,
    RuntimeInputAdapter,
    RuntimeInputContext,
)


class _ModalityRuntimeAdapter(RuntimeInputAdapter):
    """Test adapter proving that runtime inputs are not attention-specific."""

    def runtime_input_fields(self) -> tuple[str, ...]:
        """Declare the fields produced for every batch."""
        return ("runtime_modality_route", "runtime_cp_rank")

    def build_runtime_inputs(
            self,
            *,
            batch: Mapping[str, Any],
            context: RuntimeInputContext,
    ) -> Mapping[str, Any]:
        """Forward a modality route and record generic execution context."""
        return {
            "runtime_modality_route": batch["modality_route"],
            "runtime_cp_rank": context.parallel_ranks["cp"],
        }


class _CollidingRuntimeAdapter(RuntimeInputAdapter):
    """Produce one invalid field already owned by the Omni batch."""

    def build_runtime_inputs(
            self,
            *,
            batch: Mapping[str, Any],
            context: RuntimeInputContext,
    ) -> Mapping[str, Any]:
        """Attempt to replace canonical token IDs."""
        del context
        return {"input_ids": batch["input_ids"]}


class TestIndexedBoundaryResolver(unittest.TestCase):
    """Check global document offsets recovered from Indexed inputs."""

    def test_strided_cpu_ids_avoid_index_range(self) -> None:
        """Keep adjacent EODs, count row ends once and handle rows without EOD."""
        input_ids = torch.tensor(
            [[1, 9, 2, 9, 3, 9, 4], [9, 0, 9, 0, 1, 0, 9], [1, 0, 9, 0, 2, 0, 3]],
            dtype=torch.int64,
            device="cpu",
        )[:, ::2]
        with patch.object(torch, "arange", wraps=torch.arange) as arange:
            actual = IndexedBoundaryResolver(9).resolve({"input_ids": input_ids})

        arange.assert_not_called()
        expected = torch.tensor([0, 4, 5, 6, 8, 10, 12], dtype=torch.int32, device="cpu")
        torch.testing.assert_close(actual, expected)

    def test_other_input_types_keep_masked_indexing(self) -> None:
        """Avoid changing dispatch for INT32 tokens and Tensor subclasses."""
        ids = torch.tensor([[1, 9, 2]], dtype=torch.int64, device="cpu")
        for tokens in (ids.int(), torch.nn.Parameter(ids, requires_grad=False)):
            with self.subTest(dtype=tokens.dtype, cls=type(tokens)):
                with patch.object(torch, "nonzero", wraps=torch.nonzero) as nonzero:
                    actual = IndexedBoundaryResolver(9).resolve({"input_ids": tokens})
                nonzero.assert_not_called()
                self.assertEqual(actual.tolist(), [0, 2, 3])

    def test_disabled_eod_and_explicit_boundaries(self) -> None:
        """Use row ends when EOD is disabled and honor explicit boundaries over EOD."""
        batch = {"input_ids": torch.tensor([[9, 1, 2]], dtype=torch.int64, device="cpu")}
        self.assertEqual(IndexedBoundaryResolver(None).resolve(batch).tolist(), [0, 3])

        batch["cu_seq_lens"] = torch.tensor([0, 2, 3], dtype=torch.int64, device="cpu")
        self.assertEqual(IndexedBoundaryResolver(9).resolve(batch).tolist(), [0, 2, 3])


class TestRuntimeInputAdapter(unittest.TestCase):
    """Generic adapters may add arbitrary non-colliding forward inputs."""

    @staticmethod
    def _parallel_context() -> SimpleNamespace:
        """Build the topology fields consumed by RuntimeInputContext."""
        return SimpleNamespace(
            tp_rank=0,
            tp_world_size=2,
            cp_rank=1,
            cp_world_size=2,
        )

    @staticmethod
    def _omni_batch_runtime(adapter: RuntimeInputAdapter) -> OmniParallelBatch:
        """Build an uninitialized runtime for pure input-contract tests."""
        batch_runtime = OmniParallelBatch.__new__(OmniParallelBatch)
        batch_runtime.runtime_input_adapter = adapter
        batch_runtime.parallel_context = TestRuntimeInputAdapter._parallel_context()
        batch_runtime.sequence_parallel = False
        return batch_runtime

    def test_omni_batch_merges_non_attention_runtime_inputs(self):
        """Exercise a model-owned extension of an Omni batch.

        Feature: Generic runtime-input adapter support.
        Description: Build modality metadata from topology and batch fields.
        Expectation: Non-colliding fields are forwarded without an allowlist.
        """
        batch_runtime = self._omni_batch_runtime(_ModalityRuntimeAdapter())
        parallel_batch = {
            "input_ids": torch.ones(1, 4, dtype=torch.long),
            "labels": torch.ones(1, 4, dtype=torch.long),
            "loss_mask": torch.ones(1, 4, dtype=torch.long),
            "modality_route": torch.tensor([[0, 1, 1, 0]]),
        }

        runtime_inputs = batch_runtime._build_runtime_inputs(  # pylint: disable=protected-access
            parallel_batch
        )
        model_inputs, _ = batch_runtime._split_model_and_loss_inputs(  # pylint: disable=protected-access
            parallel_batch
        )
        model_inputs.update(runtime_inputs)

        torch.testing.assert_close(
            model_inputs["runtime_modality_route"],
            parallel_batch["modality_route"],
        )
        self.assertEqual(model_inputs["runtime_cp_rank"], 1)

    def test_omni_batch_rejects_runtime_field_collision(self):
        """Reject a runtime adapter that replaces encoded Omni fields.

        Feature: Runtime-input field ownership.
        Description: Return ``input_ids`` from a model runtime adapter.
        Expectation: The merge fails before forward.
        """
        batch_runtime = self._omni_batch_runtime(_CollidingRuntimeAdapter())
        parallel_batch = {
            "input_ids": torch.ones(1, 4, dtype=torch.long),
            "labels": torch.ones(1, 4, dtype=torch.long),
        }

        with self.assertRaisesRegex(ValueError, "runtime inputs cannot replace Omni model inputs"):
            batch_runtime._build_runtime_inputs(  # pylint: disable=protected-access
                parallel_batch
            )

    def test_valid_runs_depend_on_physical_padding_only(self):
        """Feature: Physical padding metadata for packed inputs.
        Description: Shard rows with ignored labels and different valid lengths.
        Expectation: Only physical padding is absent from local query ranges.
        """
        samples = [{"input_ids": torch.zeros(n, dtype=torch.long), "labels": torch.full((n,), -100)}
                   for n in (7, 5)]
        default = build_online_text_collate_fn(max_seq_len=8)
        self.assertNotIn("token_valid_mask", default.collate_fixed_batch(samples))
        collate = build_online_text_collate_fn(max_seq_len=8, emit_token_valid_mask=True)
        batch = collate.collate_fixed_batch(samples)
        self.assertEqual(batch["token_valid_mask"].sum(1).tolist(), [7, 5])
        local = {key: value[:, 4:] if value.ndim == 2 else value for key, value in batch.items()}
        runtime = PackedAttentionRuntime()
        self.assertIn("packed_valid_query_ranges", runtime.runtime_input_fields())
        inputs = runtime.build(batch=local, parallel_context=self._parallel_context(),
                               options={"attention_mode": "compressed"})
        self.assertEqual(inputs["packed_valid_query_ranges"], ((0, 3), (4, 5)))
        self.assertEqual(inputs["cu_seq_lens_q"], (0, 7, 8, 13, 16))
        for mask in (torch.ones(2, 4), torch.ones(4, dtype=torch.bool)):
            with self.assertRaisesRegex(ValueError, "token_valid_mask"):
                runtime.build(batch=dict(local, token_valid_mask=mask), parallel_context=self._parallel_context(),
                              options={"attention_mode": "compressed"})

    def test_packed_validity_preserves_short_real_document(self):
        """Feature: Packed validity independent of document length.
        Description: Pad by the length of the final real document.
        Expectation: The final document remains valid.
        """
        samples = [{"input_ids": torch.zeros(n, dtype=torch.long), "labels": torch.full((n,), -100)}
                   for n in (6, 5)]
        batch = build_online_text_collate_fn(max_seq_len=16, emit_token_valid_mask=True)(samples)
        self.assertEqual(batch["cu_seq_lens"].tolist(), [0, 6, 11, 16])
        self.assertEqual(batch["token_valid_mask"].tolist(), [[True] * 11 + [False] * 5])

    def test_mixed_prepacked_validity_preserves_offsets(self) -> None:
        """Feature: Mixed input masks.
        Description: Batch a pre-padded sample with a sample without a mask.
        Expectation: Each sample retains its own validity and malformed masks fail.
        """
        left = {"input_ids": torch.arange(4), "labels": torch.arange(4),
                "token_valid_mask": torch.tensor([True, True, True, False]),
                "cu_seq_lens": torch.tensor([0, 3, 4])}
        right = {"input_ids": torch.arange(2), "labels": torch.tensor([-100, -100])}
        collate = build_online_text_collate_fn(max_seq_len=8, emit_token_valid_mask=True)
        batch = collate.collate_fixed_batch([left, right])
        self.assertEqual(batch["token_valid_mask"].sum(dim=1).tolist(), [3, 2])
        self.assertNotIn("token_valid_mask", right)
        for mask in (torch.ones(4), torch.ones(2, dtype=torch.bool)):
            with self.assertRaisesRegex(ValueError, "token_valid_mask"):
                collate.collate_fixed_batch([dict(left, token_valid_mask=mask), right])

    def test_packed_text_keeps_global_bounds_without_a_dense_mask(self):
        """Feature: Compressed Trainer inputs preserve B2/CP document coordinates.
        Description: Build the real text runtime fields and reject malformed bounds.
        Expectation: Q/K share one host tuple and no dense mask builder runs.
        """
        runtime = TextParallelBatch.__new__(TextParallelBatch)
        runtime.parallel_context = self._parallel_context()
        runtime.runtime_input_adapter = PackedAttentionRuntime()
        runtime.attention_runtime = AttentionRuntime(mode="compressed", create_mask=True,
                                                     reset_mask=True, sliding_window=None)
        runtime.source_type, runtime.causal, runtime.sliding_window = "online", True, None
        batch = {"input_ids": torch.zeros(2, 4, dtype=torch.long), "cu_seq_lens": torch.tensor([0, 3, 8, 10, 16])}
        with patch.object(AttentionRuntime, "_build_dense_attention_masks", side_effect=AssertionError("dense mask")):
            inputs = runtime._build_runtime_inputs(batch)  # pylint: disable=protected-access
        self.assertIsNone(inputs["attention_mask"])
        self.assertEqual(inputs["cu_seq_lens_q"], (0, 3, 8, 10, 16))
        self.assertIs(inputs["cu_seq_lens_q"], inputs["cu_seq_lens_k"])
        for invalid in ([0, 3, 8], [0, 0, 16], [0.0, 16.0]):
            with self.subTest(boundaries=invalid), self.assertRaises(ValueError):
                runtime._build_runtime_inputs(dict(batch, cu_seq_lens=invalid))  # pylint: disable=protected-access

    def test_runtime_context_is_feature_neutral(self):
        """Keep model-specific options opaque to the generic context.

        Feature: Feature-neutral runtime context.
        Description: Construct context with generic topology and one opaque option.
        Expectation: The option survives without adding attention-specific state.
        """
        context = RuntimeInputContext(
            local_input_shape=(1, 8),
            parallel_ranks={"tp": 1, "cp": 0},
            parallel_sizes={"tp": 2, "cp": 1},
            options={"model_feature": "value"},
        )

        self.assertEqual(context.options["model_feature"], "value")
        self.assertFalse(hasattr(context, "attention_mask"))


if __name__ == "__main__":
    unittest.main()
