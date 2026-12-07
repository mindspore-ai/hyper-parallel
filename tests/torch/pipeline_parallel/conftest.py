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
"""Keep CPU trainer workers independent of the NPU normalization extension."""

from collections.abc import Iterator
from importlib import import_module
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def _cpu_trainer_rms_norm(request: pytest.FixtureRequest) -> Iterator[None]:
    """Replace the norm kernel only inside the CPU trainer pipeline worker."""
    if request.path.name != "trainer_pipeline_worker.py":
        yield
        return
    # Launcher collection must not import Torch or HyperParallel; load the
    # differentiable stand-in only when a CPU worker actually executes a case.
    reference = import_module("tests.common.rms_norm_reference").rms_norm_reference
    with patch("hyper_parallel.components.modules.common.rms_norm._rms_norm", side_effect=reference):
        yield
