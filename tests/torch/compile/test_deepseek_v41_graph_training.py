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
"""Launch DeepSeek-V4.1 text and multimodal graph training smoke tests."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_deepseek_v41_graph_training() -> None:
    """Train the cropped model with packing, DSA, Muon, and recomputation."""
    worker = Path(__file__).with_name("_test_deepseek_v41_graph_training.py")
    torchrun_case(file_name=str(worker), case_name="test_deepseek_v41_graph_training[1]", num_proc=8)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_deepseek_v41_vlm_graph_training() -> None:
    """Check joint training and replay with an interleaved image pair."""
    worker = Path(__file__).with_name("_test_deepseek_v41_graph_training.py")
    torchrun_case(file_name=str(worker), case_name="test_deepseek_v41_vlm_graph_training", num_proc=2)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="allcards",
    essential_mark="essential",
)
def test_deepseek_v41_cp_training() -> None:
    """Check that both unsharded CP replicas stay synchronized after each update."""
    worker = Path(__file__).with_name("_test_deepseek_v41_graph_training.py")
    torchrun_case(file_name=str(worker), case_name="test_deepseek_v41_graph_training[2]", num_proc=2)
