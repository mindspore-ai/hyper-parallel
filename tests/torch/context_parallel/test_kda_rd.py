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
"""Lightweight launchers for cached KDA recursive doubling."""
from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_kda_rd_boundary_cp8():
    """Feature: KDA recursive doubling on CP8 and interleaved DP2/CP4 groups.
    Description: Exercise document resets, autocast and reverse-order backward calls.
    Expectation: States and gradients match serial FP64 recurrences and each call keeps its own compact cache.
    """
    torchrun_case(str(Path(__file__).with_name("_test_kda_rd_boundary.py")), "test_kda_rd_boundary_npu", num_proc=8)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_kda_rd_layer_cp8():
    """Feature: KDA layer outputs and gradients with RD8 and Ulysses2/RD4.
    Description: Compare with P2P and run backward in reverse call order with and without checkpointing.
    Expectation: Each tensor's RMS error stays within 2e-6 plus 2% of the reference RMS.
    """
    torchrun_case(str(Path(__file__).with_name("_test_kda_rd_layer.py")), "test_kda_rd_layer", num_proc=8)
