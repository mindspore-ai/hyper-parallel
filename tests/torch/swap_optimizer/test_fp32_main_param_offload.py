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
"""Launch FP32 main-parameter offload system tests."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark
from tests.common.parallel_case import TorchCase, parallel_run

_WORKER = str(Path(__file__).resolve().with_name("fp32_main_param_offload.py"))


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", essential_mark="essential")
def test_fp32_main_param_offload_single_card() -> None:
    """Run AdamW and Muon FP32 main-parameter offload on one NPU each."""
    parallel_run([
        TorchCase(_WORKER, "test_fp32_main_param_offload_adamw_single_card", None, 1),
        TorchCase(_WORKER, "test_fp32_main_param_offload_muon_single_card", None, 1),
    ])


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_fp32_main_param_offload_multi_card() -> None:
    """Run AdamW and Muon FP32 main-parameter offload on two NPUs in turn."""
    torchrun_case(_WORKER, "test_fp32_main_param_offload_adamw_multi_card", None, 2)
    torchrun_case(_WORKER, "test_fp32_main_param_offload_muon_multi_card", None, 2)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_fp32_main_param_offload_muon_8_card() -> None:
    """Run Muon FP32 main-parameter offload across eight NPUs."""
    torchrun_case(_WORKER, "test_fp32_main_param_offload_muon_8_card", None, 8)
