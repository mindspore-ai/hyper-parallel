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
"""Unit tests for cross-DP image-level load balancing (Encoder-DP rebalance)."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch

from hyper_parallel.components.modules.vision import (
    PerceptionProjectorConfig,
    Siglip2VisionConfig,
    build_siglip2_encoder_parallel_spec,
    build_vision_module,
)
from hyper_parallel.distributed.encoder_parallel import (
    DPEncoderBalanceRuntime,
    DPImageRecord,
    EncoderParallelConfig,
    assign_dp_balance_buckets,
    build_encoder_parallel_runtime,
)
from hyper_parallel.models.adapter_spec import ModelAdapterSpec


class _WrapModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        cfg = Siglip2VisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            patch_size=4,
            position_embedding_size=4,
            attention_backend="sdpa",
            sync_empty_vision_rank=False,
            projector=PerceptionProjectorConfig(
                spatial_merge_size=2,
                mlp_hidden_size=16,
                output_hidden_size=16,
            ),
        )
        self.model = torch.nn.Module()
        self.model.visual = build_vision_module(cfg, llm_hidden_size=16)


class TestDPBalanceSchedulingAndConfig(unittest.TestCase):
    """Verify EncoderParallelConfig dp_balance rules, LPT scheduling, and runtime validation."""

    def test_config_validation(self):
        """Validate mode='dp_balance' constraints while keeping mode='cp_tp' default intact."""
        default_cfg = EncoderParallelConfig()
        self.assertEqual(default_cfg.mode, "cp_tp")
        self.assertIsNone(default_cfg.dp_group_size)

        valid = EncoderParallelConfig.from_mapping({
            "enabled": True,
            "mode": "dp_balance",
            "dp_group_size": 4,
            "encoder_cp_size": 1,
            "packed_attention": True,
            "projector_mode": "leader",
            "overlap": False,
            "balance_cost": "encoder_flops",
        })
        self.assertEqual(valid.mode, "dp_balance")
        self.assertEqual(valid.dp_group_size, 4)

        with self.assertRaises(ValueError):
            EncoderParallelConfig(enabled=True, mode="dp_balance", encoder_cp_size=2)
        with self.assertRaises(ValueError):
            EncoderParallelConfig(enabled=True, mode="dp_balance", packed_attention=True, overlap=True)
        with self.assertRaises(ValueError):
            EncoderParallelConfig(enabled=True, mode="dp_balance", projector_mode="sharded_dispatch")
        with self.assertRaises(ValueError):
            EncoderParallelConfig(enabled=True, mode="unknown")
        with self.assertRaises(ValueError):
            EncoderParallelConfig(enabled=True, mode="dp_balance", dp_group_size=0)

    def test_lpt_rebalance_and_identity_fastpath(self):
        """Verify extreme skew balancing, under-subscribed N<G, and uniform identity fast path."""
        # Uniform load: 1 identical image per rank -> stays 100% local (is_identity=True).
        uniform = [
            DPImageRecord(i, i, 0, 4, 4, 16, 6, 256.0)
            for i in range(4)
        ]
        buckets, is_identity = assign_dp_balance_buckets(uniform, 4)
        self.assertTrue(is_identity)
        for rank in range(4):
            self.assertEqual(len(buckets[rank]), 1)
            self.assertEqual(buckets[rank][0].owner_rank, rank)

        # Extreme skew: rank 0 owns 4 images with costs [400, 300, 200, 100], others own 0.
        skewed = [
            DPImageRecord(0, 0, 0, 10, 4, 40, 15, 400.0),
            DPImageRecord(1, 0, 1, 8, 4, 32, 12, 300.0),
            DPImageRecord(2, 0, 2, 6, 4, 24, 9, 200.0),
            DPImageRecord(3, 0, 3, 4, 4, 16, 6, 100.0),
        ]
        buckets_skew, is_id_skew = assign_dp_balance_buckets(skewed, 4)
        self.assertFalse(is_id_skew)
        self.assertEqual([len(b) for b in buckets_skew], [1, 1, 1, 1])

        # Under-subscribed N=2 < G=4: 2 ranks get 1 image each, 2 ranks stay empty.
        small = skewed[:2]
        buckets_small, is_id_small = assign_dp_balance_buckets(small, 4)
        self.assertFalse(is_id_small)
        self.assertEqual(sorted(len(b) for b in buckets_small), [0, 0, 1, 1])

        # Multi-owner bucket sorting ensures (owner_rank, local_idx) order for contiguous A2A return.
        multi = [
            DPImageRecord(0, 1, 0, 4, 4, 16, 6, 100.0),
            DPImageRecord(1, 0, 0, 4, 4, 16, 6, 90.0),
            DPImageRecord(2, 1, 1, 4, 4, 16, 6, 80.0),
            DPImageRecord(3, 0, 1, 4, 4, 16, 6, 70.0),
        ]
        buckets_multi, _ = assign_dp_balance_buckets(multi, 2)
        for bucket in buckets_multi:
            keys = [(rec.owner_rank, rec.local_idx) for rec in bucket]
            self.assertEqual(keys, sorted(keys))

    def test_runtime_topology_checks_and_builder_dispatch(self):
        """Reject TP/CP/EP/PP > 1 and non-divisible dp_group_size; build cleanly for pure DP."""
        model = _WrapModel()
        adapter_spec = ModelAdapterSpec(
            architecture="TestWrap",
            model_type="test_wrap",
            encoder_parallel=lambda: build_siglip2_encoder_parallel_spec("model.visual"),
        )
        cfg = EncoderParallelConfig(enabled=True, mode="dp_balance", dp_group_size=2)
        good_mesh = SimpleNamespace(dp_size=4, dp_rank=0, tp_size=1, cp_size=1, ep_size=1, pp_size=1, device_mesh=None)
        runtime = build_encoder_parallel_runtime(
            config=cfg,
            mesh_context=good_mesh,
            model=model,
            model_adapter_spec=adapter_spec,
            execution_options={},
        )
        self.assertIsInstance(runtime, DPEncoderBalanceRuntime)
        self.assertEqual(runtime.group_size, 2)

        for bad_axis in ("tp_size", "cp_size", "ep_size", "pp_size"):
            kwargs = {
                "dp_size": 4, "dp_rank": 0, "tp_size": 1, "cp_size": 1,
                "ep_size": 1, "pp_size": 1, "device_mesh": None,
            }
            kwargs[bad_axis] = 2
            with self.assertRaises(ValueError):
                build_encoder_parallel_runtime(
                    config=cfg,
                    mesh_context=SimpleNamespace(**kwargs),
                    model=model,
                    model_adapter_spec=adapter_spec,
                    execution_options={},
                )

        bad_div = EncoderParallelConfig(enabled=True, mode="dp_balance", dp_group_size=3)
        with self.assertRaises(ValueError):
            build_encoder_parallel_runtime(
                config=bad_div,
                mesh_context=good_mesh,
                model=model,
                model_adapter_spec=adapter_spec,
                execution_options={},
            )


if __name__ == "__main__":
    unittest.main()
