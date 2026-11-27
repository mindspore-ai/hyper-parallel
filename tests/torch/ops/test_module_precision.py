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


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
def test_module_backend_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run real module forward, backward, recompute, checkpoint and optimizer comparisons."""
    if importlib.util.find_spec("hyper_multicore") is not None:
        activate_multicore_environment(monkeypatch)
    worker = str(Path(__file__).with_name("_test_module_precision.py"))
    torchrun_case(file_name=worker, case_name="test_module_backend_precision", num_proc=1)


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
def test_module_position_precision() -> None:
    """Run the actual GQA/MLA position adapters with the explicit fused RoPE backend."""
    worker = str(Path(__file__).with_name("_test_module_precision.py"))
    torchrun_case(file_name=worker, case_name="test_module_position_precision", num_proc=1)
