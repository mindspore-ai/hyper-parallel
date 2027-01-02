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
"""Single-device native DeepSeek smoke launchers; collection stays framework-free."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


WORKER = str(Path(__file__).with_name("_native_deepseek_v32_impl.py"))


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", essential_mark="essential")
def test_native_deepseek_v32_npu() -> None:
    """Feature: Native DeepSeek V3.2 on Ascend
    Description: Train three BF16 steps through CANN DSA and grouped experts.
    Expectation: Loss and gradients for the head, routed and shared experts stay finite and the head updates.
    """
    torchrun_case(WORKER, "test_native_deepseek_v32", num_proc=1)
