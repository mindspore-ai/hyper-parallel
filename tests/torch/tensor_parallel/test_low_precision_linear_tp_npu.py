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
"""Launch real Ascend A5 LowPrecisionLinear TP/SP/FSDP2 verification tests."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark

_WORKER = str(Path(__file__).with_name("_test_low_precision_linear_tp_npu.py"))


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_low_precision_linear_tp_a5_onecard() -> None:
    """Feature: Real Ascend A5 MXFP8/HiFloat8 LowPrecisionLinear TP shard math and DTensor unwrap.

    Description: Run single-card A5 hardware MXFP8 and HiFloat8 kernels across dynamic and persistent DTensor paths.
    Expectation: High cosine similarity vs BF16, exact TP=2 Colwise/Rowwise equivalence, zero forward re-quantization.
    """
    torchrun_case(_WORKER, "test_a5_single_card_kernels_and_dtensor_unwrap", num_proc=1)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_low_precision_linear_tp_a5_twocard() -> None:
    """Feature: Real Ascend A5 two-card HCCL LowPrecisionLinear TP/SP dual-mode and FSDP2+TP training.

    Description: Train MXFP8 and HiFloat8 SwiGLU MLP under TP=2 (SP=False/True, dual-mode) and FSDP2+TP on A5 HCCL.
    Expectation: Multi-card outputs/gradients match single-card A5 reference; checkpoint reload preserves exact loss.
    """
    torchrun_case(_WORKER, "test_a5_two_card_hccl_tp_sp_and_fsdp2", num_proc=2)
