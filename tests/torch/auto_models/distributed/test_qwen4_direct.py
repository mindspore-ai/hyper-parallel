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
"""Lightweight launchers for Qwen4 direct-construction numerical acceptance."""

from importlib.util import find_spec
from pathlib import Path

import pytest

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark

# Inspect the optional architecture without importing Transformers or Torch in the launcher.
_transformers = find_spec("transformers")
pytestmark = pytest.mark.skipif(
    _transformers is None or not (Path(_transformers.origin).parent / "models" / "qwen4_exp").is_dir(),
    reason="Requires Transformers with Qwen4 Exp support",
)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_qwen4_direct_cpu() -> None:
    """Feature: Compare CP2, EP2 and combined outputs and gradients against the dense model.
    Description: Exercise the stated contract with independent inputs or reference outputs.
    Expectation: All numerical and structural assertions pass.
    """
    torchrun_case(__file__.replace("test_qwen4_direct", "_test_qwen4_direct"), "test_qwen4_direct_cpu", num_proc=2)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_qwen4_direct_npu() -> None:
    """Feature: Exercise the same direct component tree with HCCL and NPU expert kernels.
    Description: Exercise the stated contract with independent inputs or reference outputs.
    Expectation: All numerical and structural assertions pass.
    """
    torchrun_case(__file__.replace("test_qwen4_direct", "_test_qwen4_direct"), "test_qwen4_direct_npu", num_proc=2)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_qwen4_direct_npu_text() -> None:
    """Feature: Check text CP/EP separately so vision backend failures remain distinguishable.
    Description: Exercise the stated contract with independent inputs or reference outputs.
    Expectation: All numerical and structural assertions pass.
    """
    torchrun_case(__file__.replace("test_qwen4_direct", "_test_qwen4_direct"), "test_qwen4_direct_npu_text", num_proc=2)
