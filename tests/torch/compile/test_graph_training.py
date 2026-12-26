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
"""Launch graph training regressions for synthetic language models."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark

_WORKER = str(Path(__file__).with_name("_test_graph_training.py"))


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="allcards",
    essential_mark="unessential",
)
def test_pipeline_parallel() -> None:
    """Feature: Interleaved 1F1B with two virtual stages per rank.

    Description: Train the YAML-configured model for five steps on 2 ranks.
    Expectation: Each rank observes finite metrics and a local weight update.
    """
    torchrun_case(file_name=_WORKER, case_name="test_pipeline_parallel", num_proc=2)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="allcards",
    essential_mark="unessential",
)
def test_simple_model_fsdp2() -> None:
    """Feature: Two-way FSDP with full recomputation.

    Description: Train the YAML-configured model for five steps on 2 ranks.
    Expectation: Each rank observes finite metrics and a local weight update.
    """
    torchrun_case(file_name=_WORKER, case_name="test_simple_model_fsdp2", num_proc=2)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="allcards",
    essential_mark="unessential",
)
def test_simple_model_fsdp8() -> None:
    """Feature: Eight-way FSDP with full recomputation.

    Description: Train the YAML-configured model for five steps on 8 ranks.
    Expectation: Each rank observes finite metrics and a local weight update.
    """
    torchrun_case(file_name=_WORKER, case_name="test_simple_model_fsdp8", num_proc=8)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="allcards",
    essential_mark="unessential",
)
def test_fsdp_accumulated_inputs_training() -> None:
    """Feature: FSDP accumulation with two positional user tensors.

    Description: Compare per-microbatch and deferred reduction over two SGD updates on two NPUs.
    Expectation: Losses, reduced gradient shards and weights match the FP32 reference exactly.
    """
    torchrun_case(file_name=_WORKER, case_name="test_fsdp_accumulated_inputs_training", num_proc=2)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="allcards",
    essential_mark="unessential",
)
def test_fsdp_saved_view_training() -> None:
    """Feature: Saved FSDP views under deferred gradient reduction.

    Description: Reshard twice per microbatch and replay both variants on two NPUs.
    Expectation: Saved views and read-only operands produce exact losses, gradients and SGD updates.
    """
    torchrun_case(file_name=_WORKER, case_name="test_fsdp_saved_view_training", num_proc=2)
