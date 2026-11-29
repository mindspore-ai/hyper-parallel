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
"""Launch CPU-only two-rank FSDP structured-storage regression tests."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_mxfp8_gloo_training_and_resume() -> None:
    """
    Feature: Persistent MXFP8 weights with FSDP.
    Description: Gather every physical payload and preserve first-loss and next-update parity.
    Expectation: Both ranks preserve exact resumed first loss and next parameter update.
    """
    torchrun_case(
        str(Path(__file__).with_name("_test_mxfp8_parameters.py")),
        "test_mxfp8_gloo_training_and_resume", num_proc=2,
    )
    torchrun_case(
        str(Path(__file__).with_name("_test_hsdp_param.py")),
        "test_mxfp8_parameter_storage_contract", num_proc=2,
    )
