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
"""Verify document isolation across contiguous context-parallel cuts."""

import unittest

import torch

from hyper_parallel.data.batching.packed_runtime import (
    PackedAttentionRuntime,
    PackedLinearAttentionRuntime,
    pack_documents,
)
from hyper_parallel.data.batching.runtime_input import RuntimeInputContext


class TestPackedRuntime(unittest.TestCase):
    """Exercise the shared adapters without initializing process groups."""

    def test_local_fragments_keep_global_aliases(self) -> None:
        """Feature: Packed document runtime.

        Description: A cut inside a document must not reset the next rank's state.
        Expectation: Global aliases are shared and only interior cuts continue the state.
        """
        batch = {"cu_seq_lens": torch.tensor([0, 3, 12, 16])}
        expected = [
            ((0, 3, 4), False, True),
            ((0, 4), True, True),
            ((0, 4), True, False),
            ((0, 4), False, False),
        ]
        for rank, (local, previous, following) in enumerate(expected):
            context = RuntimeInputContext((1, 4), {"cp": rank}, {"cp": 4}, {"attention_mode": "compressed"})
            for passthrough in (False, True):
                adapter = PackedLinearAttentionRuntime(dense_passthrough=passthrough)
                result = adapter.build_runtime_inputs(batch=batch, context=context)
                info = result["packed_sequence_info"]
                self.assertEqual(info.global_offsets, (0, 3, 12, 16))
                self.assertIs(result["cu_seq_lens_q"], info.global_offsets)
                self.assertIs(result["cu_seq_lens_k"], info.global_offsets)
                self.assertEqual(info.local_offsets, local)
                self.assertEqual((info.continues_previous, info.continues_next), (previous, following))

    def test_dense_passthrough_is_opt_in(self) -> None:
        """Feature: Packed document runtime.

        Description: Dense masks can coexist with a compact linear attention plan.
        Expectation: Only explicit passthrough preserves the original tensors.
        """
        batch = {"cu_seq_lens": torch.tensor([0, 5, 8]), "token_valid_mask": torch.ones(1, 4)}
        context = RuntimeInputContext((1, 4), {"cp": 1}, {"cp": 2}, {"attention_mode": "dense"})
        compact = PackedLinearAttentionRuntime()
        result = compact.build_runtime_inputs(batch=batch, context=context)
        self.assertEqual(tuple(result), compact.runtime_input_fields())
        self.assertEqual(result["packed_sequence_info"].local_offsets, (0, 1, 4))
        dense = PackedLinearAttentionRuntime(dense_passthrough=True)
        result = dense.build_runtime_inputs(batch=batch, context=context)
        self.assertEqual(set(result), set(batch))
        for key, value in batch.items():
            self.assertIs(result[key], value)

    def test_flattened_document_targets(self) -> None:
        """Feature: Packed document runtime.

        Description: Ignore document ends and preserve prior masking before CP sharding.
        Expectation: The target mask excludes document ends and previously masked tokens.
        """
        ids = torch.arange(8).reshape(2, 4)
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[1, 0] = False
        batch = {"input_ids": ids, "labels": ids + 1, "loss_mask": mask}
        packed = pack_documents(batch, torch.tensor([0, 2, 4, 8]), shifted=True)
        expected = torch.tensor([[True, False, True, False, False, True, True, False]])
        torch.testing.assert_close(packed["loss_mask"], expected)
        torch.testing.assert_close(batch["labels"], ids + 1)
        adapter = PackedAttentionRuntime(flattened_documents=True)
        context = RuntimeInputContext((1, 4), {"cp": 1}, {"cp": 2}, {})
        result = adapter.build_runtime_inputs(batch=packed, context=context)
        self.assertEqual(result["cu_seq_lens_q"], (0, 2, 4, 8))
        self.assertIs(result["cu_seq_lens_q"], result["cu_seq_lens_k"])
        with self.assertRaises(ValueError):
            PackedAttentionRuntime().build_runtime_inputs(batch=packed, context=context)

    def test_invalid_physical_layout(self) -> None:
        """Feature: Packed document runtime.

        Description: A flattened stream must cover exactly the declared CP intervals.
        Expectation: Both adapters reject multiple rows or incomplete global coverage.
        """
        for shape in ((2, 2), (1, 3)):
            context = RuntimeInputContext(shape, {"cp": 0}, {"cp": 2}, {"attention_mode": "compressed"})
            for adapter in (PackedLinearAttentionRuntime(), PackedAttentionRuntime(flattened_documents=True)):
                with self.assertRaises(ValueError):
                    adapter.build_runtime_inputs(batch={"cu_seq_lens": torch.tensor([0, 8])}, context=context)

    def test_shared_offset_validation(self) -> None:
        """Feature: Packed attention boundary validation.

        Description: Callers may provide offsets without running document packing.
        Expectation: Both modes reject malformed offsets and share valid Q/K aliases.
        """
        for flattened, options in ((False, {"attention_mode": "compressed"}),
                                   (True, {"attention_mode": "compressed"}), (True, {})):
            context = RuntimeInputContext((1, 8), {"cp": 0}, {"cp": 1}, options)
            adapter = PackedAttentionRuntime(flattened_documents=flattened)
            for offsets in ([0, 5, 3, 8], [1, 8], [0, 0, 8]):
                with self.subTest(flattened=flattened, options=options, offsets=offsets):
                    with self.assertRaises(ValueError):
                        adapter.build_runtime_inputs(batch={"cu_seq_lens": torch.tensor(offsets)}, context=context)
            result = adapter.build_runtime_inputs(batch={"cu_seq_lens": torch.tensor([0, 3, 8])}, context=context)
            self.assertEqual(result["cu_seq_lens_q"], (0, 3, 8))
            self.assertIs(result["cu_seq_lens_q"], result["cu_seq_lens_k"])
