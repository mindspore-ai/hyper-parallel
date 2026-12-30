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
"""Four-rank Ascend 950 global RNG validation."""
from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


_WORKER = str(Path(__file__).with_name("_npu_global_rng.py"))


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_global_rng_matrix():
    """
    Feature: Ascend 950 global DTensor RNG
    Description: Compare all shard axes for one- through five-dimensional tensors.
    Expectation: Every bit and the next generator state match the native draw.
    """
    torchrun_case(_WORKER, "test_global_rng_matrix", num_proc=4)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level2", card_mark="allcards", essential_mark="essential")
def test_global_rng_large():
    """
    Feature: Ascend 950 global DTensor RNG
    Description: Compare large single-device draws to every shard, including native splits.
    Expectation: All shards and the next draw match at up to 16 GiB.
    """
    torchrun_case(_WORKER, "test_global_rng_large", num_proc=4)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_global_rng_api():
    """
    Feature: Ascend 950 global DTensor RNG
    Description: Test Philox coordinates, factories, empty shards and a meta Linear reset.
    Expectation: Explicit draws preserve the default generator and gathered parameters match.
    """
    torchrun_case(_WORKER, "test_global_rng_api", num_proc=4)
