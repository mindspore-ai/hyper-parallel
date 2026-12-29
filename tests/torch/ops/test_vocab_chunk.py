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
"""Launch TP precision tests on two Ascend devices."""
from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_vocab_chunk():
    """Feature: Vocabulary-parallel chunk loss.
    Description: Exercise both replicated and sequence-sharded activations on two ranks.
    Expectation: Loss and gradients match the dense reference for dense and sparse labels.
    """
    worker = str(Path(__file__).with_name("_test_vocab_chunk.py"))
    torchrun_case(file_name=worker, case_name="test_vocab_chunk", num_proc=2)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_vocab_trainer():
    """Feature: Qwen3 training with TP, SP and FSDP.
    Description: Compare each microbatch against a dense reference on four ranks.
    Expectation: The loss agrees and both optimizer steps have finite gradient norms.
    """
    worker = str(Path(__file__).with_name("_test_vocab_trainer.py"))
    torchrun_case(file_name=worker, case_name="test_vocab_trainer", num_proc=4)
