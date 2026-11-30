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
"""Lightweight launchers for independent-expert whole-region replay."""
import subprocess
import sys
from pathlib import Path

import pytest

from tests.common.mark_utils import arg_mark
from tests.common.port_utils import allocate_port


@pytest.mark.parametrize(
    'variant,depth', [('nf', 1), ('dedup', 1), ('chunk', 1), ('megakernel', 1)]
)
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='allcards', essential_mark='essential')
def test_multi_expert_checkpoint(variant, depth, tmp_path):
    """Feature: MoonEP execution and replay.
    Description: Compare exact gradients and two real SGD updates with split/whole replay.
    Expectation: The asserted numerical, ordering, ownership and admission contracts hold.
    """
    worker = Path(__file__).with_name('_test_moonep_multi_checkpoint.py')
    for layout in ('split', 'whole'):
        subprocess.run(
            [
                sys.executable,
                '-m',
                'torch.distributed.run',
                '--nproc-per-node=4',
                '--master_addr=127.0.0.1',
                f'--master_port={allocate_port()}',
                str(worker),
                '--variant',
                variant,
                '--depth',
                str(depth),
                '--layout',
                layout,
                '--output',
                str(tmp_path),
            ],
            check=True,
        )
