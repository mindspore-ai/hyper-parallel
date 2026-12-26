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
"""Launch distributed attention checks without importing the framework during collection."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_window_attention_gloo() -> None:
    """Feature: Neighbor exchange on CPU.
    Description: Run packed and padded attention with four ranks and trace a fixed AllToAllV route.
    Expectation: Output and gradients match the full sequence and the compiled exchange reverses its splits.
    """
    torchrun_case(str(Path(__file__).with_name("_test_window_attention.py")), "test_window_attention_gloo", num_proc=4)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_window_attention_npu() -> None:
    """Feature: BF16 window attention.
    Description: Exercise all four attention families and three transports on four NPUs.
    Expectation: Local output, input gradients and reduced parameter gradients match an unsharded layer.
    """
    torchrun_case(str(Path(__file__).with_name("_test_window_attention.py")), "test_window_attention_npu", num_proc=4)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_window_tp_sp_npu() -> None:
    """Feature: Window attention with TP and SP.
    Description: Shard GQA and gated GQA across TP2 and CP4 with checkpointing.
    Expectation: Forward and accumulated gradients agree with an unsharded module.
    """
    torchrun_case(str(Path(__file__).with_name("_test_gqa_family.py")), "test_window_tp_sp_npu", num_proc=8)
