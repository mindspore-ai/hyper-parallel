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
"""Launch DeepSeek-V4.1 Chunk MoE acceptance without importing Torch."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


_WORKER = str(Path(__file__).resolve().parent / "_test_chunk_moe.py")


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="allcards",
    essential_mark="essential",
)
def test_deepseek_v41_chunk_moe() -> None:
    """Feature: Pair-scheduled V4.1 expert parallel execution.
    Description: Compare fixed-count/fixed-size chunks with whole-batch EP.
    Expectation: Outputs and all router, expert, input, and shared gradients match.
    """
    torchrun_case(_WORKER, "test_deepseek_v41_chunk_moe_forward_backward", num_proc=2)
