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
"""Launch autograd checks in one worker group per required world size."""
from pathlib import Path

import pytest

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark

# Bound each launcher including torchrun startup and worker collection.
pytestmark = pytest.mark.timeout(420)

_WORKER = str(Path(__file__).with_name("_test_fully_shard_auto_grad.py"))


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_fully_shard_auto_grad() -> None:
    """Feature: Two-rank FSDP and HSDP backward.
    Description: Reuse two workers for fused and unfused chunk loss and HSDP forward-forward-backward-backward.
    Expectation: Dense loss and gradient parity hold and reduce-scatter storage is released on time.
    """
    torchrun_case(_WORKER, ("test_fsdp_transformer_chunkloss_ga_mem", "test_hsdp_ffbb_autograd_parity"),
                  num_proc=2)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="onecard", essential_mark="essential")
def test_single_rank_fully_shard_auto_grad() -> None:
    """Feature: Single-rank FSDP and HSDP backward.
    Description: Exercise both mesh shapes in a real world of size one.
    Expectation: Both outputs and accumulated gradients match standalone training.
    """
    torchrun_case(_WORKER, ("test_single_rank_fsdp_autograd_parity", "test_single_rank_hsdp_autograd_parity"),
                  num_proc=1)
