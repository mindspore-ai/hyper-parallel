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
"""Real-token validity across packing, sharding and metadata transport."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hyper_parallel.data.batching.build_collate_fn import TextPackingCollator
from hyper_parallel.data.batching.runtime_input import PackedAttentionRuntime, RuntimeInputContext
from hyper_parallel.data.parallel.batch_parallel import CPBatchSharder, TPBatchBroadcaster
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext


class TestTokenMask(unittest.TestCase):
    """Track physical padding independently of masked prompt labels."""

    def test_packing_and_cp_tp_preserve_prompt_and_padding_distinction(self) -> None:
        """Feature: Data-owned real-token validity.

        Description: Pack prompt-only rows and pre-padded samples, then slice/broadcast.
        Expectation: Padding alone is false; source and receiver retain the same boolean mask.
        """
        samples = [
            {"input_ids": torch.tensor([1, 2, 3]), "labels": torch.tensor([-100, -100, -100])},
            {"input_ids": torch.tensor([4, 5, 0]), "labels": torch.tensor([5, -100, -100]),
             "token_mask": torch.tensor([True, True, False])},
        ]
        batch = TextPackingCollator(pad_to_length=8)(samples)
        torch.testing.assert_close(batch["token_mask"], torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]], dtype=torch.bool))
        source_context = DataLoaderParallelContext(cp_world_size=2, cp_rank=1, tp_world_size=2, tp_group=object())
        local = CPBatchSharder(source_context).shard(batch)
        torch.testing.assert_close(local["token_mask"], torch.tensor([[1, 0, 0, 0]], dtype=torch.bool))
        messages = []
        with patch("hyper_parallel.data.parallel.batch_parallel.dist.broadcast",
                   side_effect=lambda tensor, **kwargs: messages.append(tensor.clone())):
            source = TPBatchBroadcaster(source_context, "cpu").broadcast(local, batch["cu_seq_lens"])
        pending = iter(messages)
        receiver_context = DataLoaderParallelContext(cp_world_size=2, cp_rank=1, tp_rank=1,
                                                     tp_world_size=2, tp_group=source_context.tp_group)
        with patch("hyper_parallel.data.parallel.batch_parallel.dist.broadcast",
                   side_effect=lambda tensor, **kwargs: tensor.copy_(next(pending))):
            receiver = TPBatchBroadcaster(receiver_context, "cpu").broadcast(None)
        self.assertEqual(source.keys(), receiver.keys())
        for name in source:
            torch.testing.assert_close(source[name], receiver[name], rtol=0, atol=0)

    def test_packed_plan_counts_real_tokens_once_and_keeps_cp_physical(self) -> None:
        """Feature: Reusable packed attention selection.

        Description: Build local and CP runtime metadata for the same physical batch.
        Expectation: Local plans remove padding-only segments; CP retains physical coordinates.
        """
        batch = {"input_ids": torch.zeros(1, 8, dtype=torch.long), "labels": torch.zeros(1, 8, dtype=torch.long),
                 "token_mask": torch.tensor([[1, 1, 0, 0, 1, 1, 1, 0]], dtype=torch.bool),
                 "cu_seq_lens": torch.tensor([0, 2, 4, 8])}
        context = RuntimeInputContext((1, 8), {"cp": 0, "tp": 0}, {"cp": 1, "tp": 1},
                                      {"attention_mode": "compressed"})
        runtime = PackedAttentionRuntime()
        inputs = runtime.build_runtime_inputs(batch=batch, context=context)
        selection = inputs["packed_token_selection"]
        self.assertEqual(selection.indices.tolist(), [0, 1, 4, 5, 6])
        self.assertEqual(selection.selected_ends, (2, 5))
        cp_context = RuntimeInputContext((1, 4), {"cp": 0, "tp": 0}, {"cp": 2, "tp": 1}, context.options)
        local = CPBatchSharder(SimpleNamespace(cp_world_size=2, cp_rank=0)).shard(batch)
        local["cu_seq_lens"] = batch["cu_seq_lens"]
        inputs = runtime.build_runtime_inputs(batch=local, context=cp_context)
        self.assertNotIn("packed_token_selection", inputs)
        self.assertEqual(inputs["cu_seq_lens_q"], (0, 2, 4, 8))
