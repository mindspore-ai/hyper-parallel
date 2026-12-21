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
"""Lightweight launchers for the native ragged EP regression."""

from pathlib import Path

import pytest

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_ragged_joint_graph(dtype):
    """
    Feature: Native variable-split EP graph capture.
    Description: Change expert loads, including empty ranks, within one joint graph.
    Expectation: Ten updates and two accumulated microbatches match eager training.
    """
    worker = str(Path(__file__).with_name("_test_ragged_graph_ep.py"))
    torchrun_case(file_name=worker, case_name=f"test_ragged_joint_graph[{dtype}]", num_proc=2)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_ragged_fsdp_joint_graph(dtype):
    """
    Feature: Native EP with graph FSDP.
    Description: Use four dense shards and two expert data-parallel shards.
    Expectation: Every gradient and updated shard matches eager training.
    """
    worker = str(Path(__file__).with_name("_test_ragged_graph_ep.py"))
    torchrun_case(file_name=worker, case_name=f"test_ragged_fsdp_joint_graph[{dtype}]", num_proc=4)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="allcards",
    essential_mark="essential",
)
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_ragged_tp_ep_fsdp_joint_graph(dtype):
    """
    Feature: Native EP+TP graph FSDP with TP != EP.
    Description: Run DP(4)+TP(2)+EP(4) with two EDP shards and a shared dp*cp*tp divisor.
    Expectation: Expert and dense gradients still match eager training.
    """
    worker = str(Path(__file__).with_name("_test_ragged_graph_ep.py"))
    torchrun_case(
        file_name=worker,
        case_name=f"test_ragged_tp_ep_fsdp_joint_graph[{dtype}]",
        num_proc=8,
    )


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
@pytest.mark.parametrize("schedule", ["gpipe", "1f1b"])
@pytest.mark.parametrize("layout, ranks", [("single", 4), ("shard", 8), ("replicate", 8)])
def test_pipeline_ragged_ep(schedule: str, layout: str, ranks: int) -> None:
    """
    Feature: Graph PP with stage-local expert parallelism.
    Description: Replay uneven and empty routes with single, sharded or replicated expert weights.
    Expectation: Stage gradients, SGD updates and loss match eager EP.
    """
    worker = str(Path(__file__).with_name("_test_ragged_graph_ep.py"))
    torchrun_case(file_name=worker, case_name=f"test_pipeline_ragged_ep[{layout}-{schedule}]", num_proc=ranks)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_pipeline_mixed_ep() -> None:
    """
    Feature: Graph PP with EP, 1F1B and full recomputation.
    Description: Check BF16 compute and FP32 reduction with sharded experts.
    Expectation: Loss, gradients and SGD updates match eager execution.
    """
    worker = str(Path(__file__).with_name("_test_ragged_graph_ep.py"))
    torchrun_case(file_name=worker, case_name="test_pipeline_mixed_ep", num_proc=8)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_pipeline_main_grad_ep() -> None:
    """
    Feature: Graph PP with EP, 1F1B and full recomputation.
    Description: Check BF16 reductions accumulated into FP32 main gradients and BF16 weight updates.
    Expectation: Loss, gradients and SGD updates match eager execution.
    """
    worker = str(Path(__file__).with_name("_test_ragged_graph_ep.py"))
    torchrun_case(file_name=worker, case_name="test_pipeline_main_grad_ep", num_proc=4)
