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
"""Framework-free launchers for VeOmni training and adapter integration tests."""

from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import pytest

from tests.common.mark_utils import arg_mark


pytestmark = pytest.mark.skipif(
    find_spec("veomni") is None, reason="Optional VeOmni integration dependency is required",
)
_WORKER = "tests.torch.integration.veomni._test_veomni_adapter"


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
    framework_mark="veomni",
)
def test_hyper_patch_bindings() -> None:
    """Verify that the real VeOmni bindings are installed and restored."""
    import_module(_WORKER).check_patch_bindings()


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
    framework_mark="veomni",
)
def test_hyper_fsdp_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare two-NPU training and checkpoint resume against the upstream baselines."""
    import_module(_WORKER).check_fsdp_training(tmp_path, monkeypatch)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
    framework_mark="veomni",
)
def test_hyper_muon_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that two-NPU training uses the Hyper Muon optimizer."""
    import_module(_WORKER).check_muon_training(tmp_path, monkeypatch)
