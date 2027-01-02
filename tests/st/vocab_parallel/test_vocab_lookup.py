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
"""Launch standalone vocabulary routing and error-alignment system tests."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark

_WORKER = str(Path(__file__).with_name("_test_vocab_lookup.py"))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_vocab_lookup_gloo():
    """Check independent lookup, empty requests and exact owner gradients on two CPU ranks."""
    torchrun_case(_WORKER, "test_vocab_lookup_gloo", num_proc=2)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_vocab_validation_gloo():
    """Check validation across both VP groups of a four-rank stage."""
    torchrun_case(_WORKER, "test_vocab_validation_gloo", num_proc=4)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_vocab_lookup_hccl():
    """Check the routing and invalid-input paths with unequal HCCL splits."""
    torchrun_case(_WORKER, "test_vocab_lookup_hccl", num_proc=4)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0", card_mark="allcards", essential_mark="essential")
def test_vocab_mesh_orthogonality_hccl():
    """Compare the real VP, storage and expert groups on one eight-rank stage."""
    torchrun_case(_WORKER, "test_vocab_mesh_orthogonality_hccl", num_proc=8)
