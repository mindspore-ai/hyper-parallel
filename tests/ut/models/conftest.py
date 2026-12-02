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
"""CPU kernel references for model expert and pipeline contract tests."""

import pytest

from tests.common.rms_norm_reference import rms_norm_reference


@pytest.fixture(autouse=True)
def _cpu_model_rms_norm(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep CPU model parity tests at the common RMSNorm kernel boundary."""
    if request.path.name in ("test_deepseek_v41_experts.py", "test_pipeline.py"):
        monkeypatch.setattr(
            "hyper_parallel.components.modules.common.rms_norm._rms_norm",
            rms_norm_reference,
        )
