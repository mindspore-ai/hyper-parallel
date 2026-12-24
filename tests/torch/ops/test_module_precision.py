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
"""Lightweight launcher for basic/expert module backend precision acceptance."""

import importlib.util
from pathlib import Path

import pytest

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark
from tests.torch.multicore._integration import activate_multicore_environment

_WORKER = str(Path(__file__).with_name("_test_module_precision.py"))


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
def test_module_backend_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    """Share kernel initialization across explicit, automatic and functional dispatch."""
    if importlib.util.find_spec("hyper_multicore") is not None:
        activate_multicore_environment(monkeypatch)
    cases = ("test_module_backend_precision", "test_module_auto_precision", "test_functional_backend_precision")
    torchrun_case(file_name=_WORKER, case_name=cases, num_proc=1)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
def test_module_position_precision() -> None:
    """Check GQA/MLA position adapters and RoPE rounding against the FP32 oracle."""
    cases = ("test_module_position_precision", "test_rope_bf16_fp32_diagnostic")
    torchrun_case(file_name=_WORKER, case_name=cases, num_proc=1)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
def test_packed_dsa_backends() -> None:
    """Exercise DeepSeek V3.2 warm-up and sparse attention with packed documents."""
    torchrun_case(file_name=_WORKER, case_name="test_packed_dsa_backends", num_proc=1)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
def test_module_native_precision() -> None:
    """Validate module native execution against independent formulas on Ascend."""
    torchrun_case(file_name=_WORKER, case_name="test_module_native_precision", num_proc=1)
