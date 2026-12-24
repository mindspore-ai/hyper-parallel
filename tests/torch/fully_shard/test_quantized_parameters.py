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
"""Launch real A5 persistent-weight FSDP training; no CPU quantization substitutes."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_persistent_quantized_weights() -> None:
    """Feature: Optimizer-maintained quantized FSDP weights.

    Description: Train and resume MXFP8, QAT, native W4A8 and HiFloat8 on two ranks.
    Expectation: No forward weight quantization; floating checkpoints preserve resume loss.
    """
    torchrun_case(str(Path(__file__).with_name("_test_quantized_parameters.py")),
                  "test_persistent_weights", num_proc=2)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_w4a8_native_gather() -> None:
    """Feature: Native W4A8 scale transport and NZ reconstruction.

    Description: Compare gathered and directly packed expert operands on two NPUs.
    Expectation: Forward and input-gradient GMM outputs and scale layouts agree exactly.
    """
    torchrun_case(str(Path(__file__).with_name("_test_quantized_parameters.py")),
                  "test_w4a8_native_gather", num_proc=2)
