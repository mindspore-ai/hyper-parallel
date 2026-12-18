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
"""Lightweight launchers for Ascend NPU SigLIP2 FSDP2 + Encoder-DP rebalance tests."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


_WORKER = str(Path(__file__).with_name("_test_siglip2_dp_balance_npu.py"))


@arg_mark(["platform_ascend910b"], "level1", "allcards", "essential")
def test_single_vs_multicard_dp_balance_fp32_parity():
    """Feature: Single-card vs 4-card FSDP2 + Encoder-DP rebalance FP32 parity.

    Description: Run 3 optimizer steps on heterogeneous AnyRes batches (including a
        pure-text rank) and compare single-card reference vs 4-card FSDP2 + dp_balance.
    Expectation: Per-step loss, full gathered gradients, and post-step weights match.
    """
    torchrun_case(_WORKER, "test_single_vs_multicard_dp_balance_fp32_parity", master_port=29611, num_proc=4)


@arg_mark(["platform_ascend910b"], "level1", "allcards", "essential")
def test_single_vs_multicard_dp_balance_bf16_npu_flash_parity():
    """Feature: Single-card vs 4-card FSDP2 BF16 + NPU TND head_dim=72 + dp_balance parity.

    Description: Run 3 optimizer steps under BF16 mixed precision with NPU TND attention
        (head_dim=72) comparing single-card, 4-card local FSDP2, and 4-card dp_balance.
    Expectation: Loss curves and full gradients stay numerically self-consistent.
    """
    torchrun_case(
        _WORKER, "test_single_vs_multicard_dp_balance_bf16_npu_flash_parity", master_port=29612, num_proc=4
    )


@arg_mark(["platform_ascend910b"], "level1", "allcards", "essential")
def test_extreme_skew_subgroup_and_identity_fastpath():
    """Feature: Extreme skew, under-subscribed N<G, identity fast path, and dp_group_size<dp_size.

    Description: Exercise [4,0,0,0], [2,0,0,0], uniform [1,1,1,1], and dp_group_size=2 on 4 NPUs.
    Expectation: No HCCL/FSDP deadlock and exact gradient parity with single-card reference.
    """
    torchrun_case(
        _WORKER, "test_extreme_skew_subgroup_and_identity_fastpath", master_port=29613, num_proc=4
    )


@arg_mark(["platform_ascend910b"], "level1", "allcards", "essential")
def test_freeze_stages_and_recompute_npu_fsdp2():
    """Feature: 3-way modality freezing and activation checkpointing under NPU FSDP2 + dp_balance.

    Description: Validate Stage 1 (with pure-text batch guard), Stage 2, Stage 3 (recompute
        off vs full), and vision-only ablation on 4 NPUs.
    Expectation: Frozen weights are bitwise unchanged and recompute matches non-recompute.
    """
    torchrun_case(_WORKER, "test_freeze_stages_and_recompute_npu_fsdp2", master_port=29614, num_proc=4)


@arg_mark(["platform_ascend910b"], "level1", "allcards", "essential")
def test_merged_checkpoint_strict_load_npu_fsdp2():
    """Feature: Offline merged single-checkpoint loading into 4-card NPU FSDP2 + dp_balance.

    Description: Merge synthetic LLM + HF SigLIP2 + Projector, load strictly, and verify parity.
    Expectation: Merged single-checkpoint training matches single-card reference.
    """
    torchrun_case(_WORKER, "test_merged_checkpoint_strict_load_npu_fsdp2", master_port=29615, num_proc=4)
