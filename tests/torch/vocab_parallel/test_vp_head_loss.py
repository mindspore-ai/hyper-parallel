# Copyright 2027 Huawei Technologies Co., Ltd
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
"""Standalone VP output head tests."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_vp_head_loss_gloo() -> None:
    """Feature: Disjoint-token output projection.
    Description: Run two independent sources through the VP head over Gloo.
    Expectation: Source-local losses and gradients agree with full CE.
    """
    worker = str(Path(__file__).with_name("_test_vp_head_loss.py"))
    torchrun_case(worker, "test_vp_head_loss_gloo", num_proc=2)
