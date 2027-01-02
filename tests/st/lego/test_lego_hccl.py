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
"""Launch Ascend audio and FSDP stage tests without importing the framework on the parent."""
from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_audio_encoder_parallel():
    """Compare whole-clip DP and window CP with the unpartitioned audio tower on Ascend."""
    worker = Path(__file__).with_name("_test_omni_parallel.py")
    torchrun_case(file_name=str(worker), case_name="test_audio_hccl", num_proc=2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_lego_fsdp_stages():
    """Compare trainable and frozen stages with a monolithic model on two Ascend devices."""
    worker = Path(__file__).with_name("_test_stage_fsdp.py")
    torchrun_case(file_name=str(worker), case_name="test_stage_gradients", num_proc=2)
