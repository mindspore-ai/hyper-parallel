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
"""Eight-rank native auto-offload training launcher."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1",
          card_mark="allcards", essential_mark="essential")
def test_joint_auto_offload() -> None:
    """Compare eager and native FX training on eight Ascend devices."""
    worker = str(Path(__file__).with_name("_test_joint_auto_offload.py"))
    # torchrun_case retains worker stdout in rank logs on success. Also surface
    # the measurements in the launcher output for per-rank comparisons.
    with TemporaryDirectory() as directory, patch.dict(os.environ, JOINT_OBSERVATIONS=directory):
        cases = ("test_joint_auto_offload", "test_empty_plan_shared_pool", "test_protected", "test_interrupted",
                 "test_mixed_admission")
        torchrun_case(file_name=worker, case_name=cases, num_proc=8)
        for rank in range(8):
            records = (Path(directory) / str(rank)).read_text(encoding="utf-8")
            assert records.count("stats=") == 26
            assert "mixed interrupted" in records and "mixed released=0 busy=0" in records
            assert "restart loss=" in records
            assert "shared_pool owner=" in records
            assert "interrupted launches=" in records
            print(records, flush=True)
