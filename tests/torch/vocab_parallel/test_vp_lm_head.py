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
"""Launch the four-rank Trainer comparison of dense and vocabulary-sharded heads."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_vp_lm_head() -> None:
    """Check vocabulary sharding during training.

    Feature: Independent VP with FSDP on an untied Qwen3 output projection.
    Description: Replay two optimizer steps with uneven supervision using native and any installed Ascend C backend.
    Expectation: Both replicated and sharded VP2 weights match FSDP4 loss, norm, dX, dW and optimizer updates.
    """
    worker = Path(__file__).with_name("_test_vp_lm_head.py")
    torchrun_case(str(worker), "test_vp_lm_head", num_proc=4)
