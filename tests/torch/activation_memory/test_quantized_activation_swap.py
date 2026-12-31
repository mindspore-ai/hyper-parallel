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
"""Launch the physical quantized-activation swap checks on one NPU."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="1card", essential_mark="essential")
def test_quantized_activation_swap() -> None:
    """Run byte-exact data/scale restore checks without importing Torch in the launcher."""
    torchrun_case(
        file_name=str(Path(__file__).with_name("_quantized_activation_swap.py")),
        case_name="test_quantized_activation_round_trip",
        master_port=12511, num_proc=1,
    )
