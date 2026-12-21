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
"""CPU checks for independent per-image assignment and inverse routing."""

from contextlib import closing
import unittest
from unittest.mock import patch

import torch

from hyper_parallel.data.distributed import (
    DistributedDatasetConfig, SampleKey, SampleMetadata, VisionBalanceConfig, VisionStep,
    build_distributed_dataloader,
)
from hyper_parallel.data.distributed.vision_balance import plan_vision, split_images


class _Mesh:
    mesh_shape = (1,)
    mesh_dim_names = ("dp",)
    rank_list = (0,)


def _sample() -> dict:
    """Construct three independent images with different attention lengths."""
    return {
        "pixel_values": torch.arange(24).reshape(12, 2),
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2], [1, 2, 2]]),
        "input_ids": torch.arange(4),
    }


class TestVisionBalance(unittest.TestCase):
    """Cover gating, patch accounting and decoder ownership."""

    def test_vision_gate_preserves_owner_and_image_order(self) -> None:
        """Feature: Vision gain gate.
        Description: Set the threshold to the exact gain of one third.
        Expectation: Images stay in decoder order and restoration uses the original tensor.
        """
        key = SampleKey(7, 1)
        sample = _sample()
        payloads = {key: sample}
        config = VisionBalanceConfig(min_balance_gain=1 / 3)
        grids = split_images(payloads, config)
        plan = plan_vision(((), (key,)), grids, config)
        self.assertNotIn("pixel_values", payloads[key])
        self.assertEqual(plan.moved, 0)
        self.assertEqual((plan.before, plan.after), (48, 48))
        batch = plan.local_batch(payloads, 1, (3, 7))
        torch.testing.assert_close(batch.pixel_values, sample["pixel_values"])
        values = torch.randn(3, 5, requires_grad=True)
        self.assertIs(batch.route.restore(values), values)
        with self.assertRaisesRegex(ValueError, "merged vision rows"):
            batch.route.restore(values[:2])

    def test_variable_rows_and_temporal_grids(self) -> None:
        """Feature: Inverse image routing.
        Description: Plan temporal and spatial grids with different merged lengths.
        Expectation: Row counts and ordering follow the final decoder owner.
        """
        key = SampleKey(5, 9)
        sample = {"image_grid_thw": torch.tensor([[1, 2, 2], [2, 2, 2], [1, 2, 4]]),
                  "pixel_values": torch.arange(20).reshape(20, 1)}
        payloads = {key: sample}
        config = VisionBalanceConfig()
        grids = split_images(payloads, config)
        plan = plan_vision(((), (key,)), grids, config)
        self.assertEqual((plan.before, plan.after), (112, 64))
        first, second = (plan.local_batch(payloads, rank, (5, 9)) for rank in range(2))
        self.assertEqual(first.route.send_rows, (0, 2))
        self.assertEqual(second.route.recv_rows, (2, 3))
        self.assertEqual(second.route.restore_order, (1, 2, 0))
        self.assertEqual(second.route.image_rows, (2, 1, 2))
        self.assertEqual(first.route.image_rows, ())
        torch.testing.assert_close(first.pixel_values, sample["pixel_values"][12:])
        custom = VisionBalanceConfig(cost_fn=lambda frames, height, width: frames * height * width)
        linear = plan_vision(((), (key,)), grids, custom)
        self.assertEqual((linear.before, linear.after), (20, 12))

    def test_zero_images(self) -> None:
        """Feature: Text-only round.
        Description: Plan a step with no images on either rank.
        Expectation: Both ranks skip vision communication.
        """
        plan = plan_vision(((SampleKey(0, 0),), (SampleKey(1, 0),)), {}, VisionBalanceConfig())
        batch = plan.local_batch({}, 0, (0, 1))
        self.assertIsNone(batch.pixel_values)
        self.assertIsNone(batch.image_grid_thw)
        self.assertFalse(batch.route.needs_exchange)
        self.assertEqual(batch.route.restore(torch.empty(0, 4)).shape, (0, 4))

    def test_invalid_inputs(self) -> None:
        """Feature: Vision input validation.
        Description: Provide incompatible options or malformed image grids.
        Expectation: Invalid inputs raise ValueError.
        """
        for opts in ({"spatial_merge_size": 0}, {"min_balance_gain": 1}, {"cost_fn": 1}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                VisionBalanceConfig(**opts)
        for fields in ({"pixel_values": torch.ones(4, 2)}, {"image_grid_thw": torch.tensor([[1, 3, 4]])},
                       {"pixel_values": None}, {"image_grid_thw": torch.ones(3, 3)}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                split_images({SampleKey(0, 0): {**_sample(), **fields}}, VisionBalanceConfig())
        with self.assertRaisesRegex(ValueError, "external_step_source"):
            build_distributed_dataloader([], _Mesh(), DistributedDatasetConfig(
                seq_len=4, local_batch_size=1, vision_balance=VisionBalanceConfig(),
            ))

    def test_vision_only_respects_source_bins_and_budgets(self) -> None:
        """Feature: Independent source bins.
        Description: Reuse the same sample in two microbatches with decoder balancing off.
        Expectation: The loader keeps both bins and enforces their packing budgets.
        """
        original = _sample()
        config = DistributedDatasetConfig(
            seq_len=4, local_batch_size=2, balance_llm=False, vision_balance=VisionBalanceConfig(),
            use_data_process=False, balance_window_size=2, packing_budgets={"effective": 2},
        )
        with closing(build_distributed_dataloader(
                None, _Mesh(), config, external_step_source=[[[original], [original]]],
                metadata_fn=lambda _: SampleMetadata(4, packing_costs={"effective": 2}), device="cpu",
        )) as loader:
            step = next(loader)
            self.assertIsInstance(step, VisionStep)
            self.assertEqual(len(step.vision), 2)
            for batch in step.vision:
                torch.testing.assert_close(batch.pixel_values, original["pixel_values"])
        with closing(build_distributed_dataloader(
                None, _Mesh(), config, external_step_source=[[[original], [original]]],
                metadata_fn=lambda _: SampleMetadata(4, packing_costs={"effective": 3}), device="cpu",
        )) as loader, self.assertRaises(ValueError):
            next(loader)

    def test_no_stages_keeps_payload_without_collectives(self) -> None:
        """Feature: Disabled balancing.
        Description: Use the original sample without a cost model.
        Expectation: The loader preserves the payload and skips metadata gathering.
        """
        sample = _sample()
        config = DistributedDatasetConfig(seq_len=4, local_batch_size=1, balance_llm=False, use_data_process=False)
        with closing(build_distributed_dataloader(
                None, _Mesh(), config, external_step_source=[[[sample]]],
                metadata_fn=lambda _: SampleMetadata(4), device="cpu",
        )) as loader, patch.object(loader._transport, "all_gather_object") as gather:
            self.assertIs(next(loader)[0][0], sample)
            gather.assert_not_called()
