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
"""8-card Ascend NPU launcher for all four MoE load-balancing strategies."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


_WORKER = str(Path(__file__).resolve().parent / "_test_moe_aux_losses_npu.py")


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_npu_all_four_moe_load_balancing_8cards() -> None:
    """Feature: Four MoE load-balancing strategies on 8 Ascend NPUs.
    Description: Verify aux_loss, seq_aux_loss, global_aux_loss, and loss-free
        (with checkpointing, DTensor bias, and coalesced sync)
        across 8-card DP/CP/TP HCCL process groups against single-card oracles.
    Expectation: Forward metrics, gradients, bias updates, and tracker resets match oracles.
    """
    torchrun_case(_WORKER, "test_npu_all_four_moe_load_balancing_8cards", num_proc=8)
