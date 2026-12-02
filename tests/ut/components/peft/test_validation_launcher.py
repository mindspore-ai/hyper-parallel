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
"""ST collection must not import model or accelerator runtimes."""

import subprocess
import sys
import unittest


class TestValidationLauncher(unittest.TestCase):
    """Verify the launcher boundary in a fresh interpreter."""

    def test_collection_stays_lightweight(self):
        """Importing a launcher must leave Torch and Hyper unloaded."""
        program = ("import runpy,sys; runpy.run_path('tests/torch/peft/test_qwen3_moe_lora.py'); "
                   "assert 'torch' not in sys.modules; assert 'hyper_parallel' not in sys.modules")
        subprocess.run([sys.executable, "-c", program], check=True)
