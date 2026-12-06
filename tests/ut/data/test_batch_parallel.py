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
"""Padding validity through packed collation and CP/TP batch transport."""

import unittest
from unittest.mock import patch

import torch

from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.data.batching.build_collate_fn import TextPackingCollator
from hyper_parallel.data.batching.get_batch import OmniParallelBatch
from hyper_parallel.data.batching.packing import SamplePacker
from hyper_parallel.data.parallel.batch_parallel import CPBatchSharder, TPBatchBroadcaster
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.models.deepseek_v41.adapter.data.runtime import DeepseekV41Runtime


class TestTokenValidityTransport(unittest.TestCase):
    """Keep input validity distinct from token ID and CE supervision."""

    def test_padding_mask_reaches_router_on_every_cp_tp_rank(self):
        """Preserve ignored real tokens and exclude padding, including a padding-only owner."""
        for real_length in (3, 11):
            with self.subTest(real_length=real_length):
                batch = TextPackingCollator(pad_to_length=16)([{
                    "input_ids": torch.zeros(real_length, dtype=torch.long),
                    "labels": torch.full((real_length,), -100, dtype=torch.long),
                }])
                for cp_rank in range(2):
                    source = DataLoaderParallelContext(cp_world_size=2, cp_rank=cp_rank,
                                                       tp_world_size=2, tp_rank=0, tp_group=object())
                    local = CPBatchSharder(source).shard(batch)
                    wire = []
                    with patch("hyper_parallel.data.parallel.batch_parallel.dist.broadcast",
                               side_effect=lambda tensor, **_: wire.append(tensor.clone())):
                        sent = TPBatchBroadcaster(source, "cpu").broadcast(local, batch["cu_seq_lens"])
                    receiver = DataLoaderParallelContext(cp_world_size=2, cp_rank=cp_rank,
                                                         tp_world_size=2, tp_rank=1, tp_group=source.tp_group)
                    with patch("hyper_parallel.data.parallel.batch_parallel.dist.broadcast",
                               side_effect=lambda tensor, **_: tensor.copy_(wire.pop(0))):
                        received = TPBatchBroadcaster(receiver, "cpu").broadcast(None)
                    self.assertFalse(wire)
                    expected = (torch.arange(cp_rank * 8, (cp_rank + 1) * 8) < real_length).unsqueeze(0)
                    for transported, context in ((sent, source), (received, receiver)):
                        inputs = DeepseekV41Runtime().build(batch=transported, parallel_context=context)
                        torch.testing.assert_close(inputs["router_token_mask"], expected, rtol=0, atol=0)
                        self.assertEqual(inputs["router_token_mask"].dtype, torch.bool)

    def test_optional_mask_absent_preserves_unpadded_protocol(self):
        """A dataset without padding metadata retains its original behavior."""
        context = DataLoaderParallelContext()
        batch = {"input_ids": torch.zeros(1, 4, dtype=torch.long), "labels": torch.ones(1, 4)}
        local = CPBatchSharder(context).shard(batch)
        transported = TPBatchBroadcaster(context, "cpu").broadcast(local, torch.tensor([0, 4]))
        inputs = DeepseekV41Runtime().build(batch=transported, parallel_context=context)
        self.assertNotIn("router_token_mask", inputs)

    def test_packing_preserves_explicit_validity_and_fills_missing_samples(self):
        """Pre-padded input and unpadded input can coexist in the same packed row."""
        samples = [
            {"input_ids": torch.tensor([2, 2, 2]), "labels": torch.tensor([-100, -100, -100]),
             "token_valid_mask": torch.tensor([True, False, False])},
            {"input_ids": torch.tensor([2, 2]), "labels": torch.tensor([-100, -100])},
        ]
        packed = SamplePacker().pack_selected_samples(samples)
        batch = TextPackingCollator(pad_to_length=8)([packed])
        expected = torch.tensor([[True, False, False, True, True, False, False, False]])
        torch.testing.assert_close(batch["token_valid_mask"], expected, rtol=0, atol=0)
        model_inputs, _ = OmniParallelBatch._split_model_and_loss_inputs(batch)  # pylint: disable=protected-access
        self.assertNotIn("token_valid_mask", model_inputs)

    def test_invalid_mask_fails_before_parallel_transport(self):
        """Reject masks with an ambiguous dtype or incorrect token shape."""
        sharder = CPBatchSharder(DataLoaderParallelContext())
        for invalid in (torch.ones(1, 4), torch.ones(4, dtype=torch.bool)):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                with self.assertRaisesRegex(ValueError, "token_valid_mask"):
                    sharder.shard({"input_ids": torch.zeros(1, 4), "labels": torch.zeros(1, 4),
                                   "token_valid_mask": invalid})

    def test_routed_moe_validity_follows_hidden_token_layout(self):
        """Only routers accepting validity acquire a CP-local-to-SP mask boundary."""
        module = torch.nn.Identity()

        def forward(hidden_states, router_token_mask=None, router_sequence_ids=None):
            del router_token_mask, router_sequence_ids
            return hidden_states

        module.forward = forward
        for token_placement in (Replicate(), Shard(1)):
            with self.subTest(token_placement=token_placement):
                hidden = {"tp": token_placement, "cp": Shard(1)}
                spec = ModuleShardingSpec(in_src={"hidden_states": dict(hidden)},
                                          in_dst={"hidden_states": dict(hidden)})
                ShardingPlanner._declare_router_metadata(spec, module)  # pylint: disable=protected-access
                self.assertEqual(spec.in_src["router_token_mask"], {"tp": Replicate(), "cp": Shard(1)})
                self.assertEqual(spec.in_dst["router_token_mask"], hidden)
                self.assertEqual(spec.in_src["router_sequence_ids"], spec.in_src["router_token_mask"])
                self.assertEqual(spec.in_dst["router_sequence_ids"], hidden)
        spec = ModuleShardingSpec(in_src={}, in_dst={})
        ShardingPlanner._declare_router_metadata(spec, torch.nn.Identity())  # pylint: disable=protected-access
        self.assertEqual(spec.in_src, {})
