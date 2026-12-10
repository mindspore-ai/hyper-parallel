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
import tempfile
import textwrap
import unittest
from pathlib import Path


class TestValidationLauncher(unittest.TestCase):
    """Verify the launcher boundary in a fresh interpreter."""

    def test_collection_stays_lightweight(self):
        """The UT-distributed launch module imports without ST files or frameworks."""
        tests_root = Path(__file__).resolve().parents[3]
        program = ("import sys; import tests.common.lora_launcher; "
                   "assert 'torch' not in sys.modules; assert 'hyper_parallel' not in sys.modules")
        subprocess.run([sys.executable, "-c", program], cwd=tests_root.parent, check=True)

    def test_worker_paths_survive_changed_working_directory(self):
        """Shared launch logic resolves a fixture worker from all CI working directories."""
        tests_root = Path(__file__).resolve().parents[3]
        program = textwrap.dedent("""
            import os
            import sys
            from pathlib import Path
            from types import SimpleNamespace
            from unittest.mock import patch
            from tests.common import distributed_launcher
            from tests.common.lora_launcher import run_lora_case

            launcher = Path(sys.argv[1])
            expected = launcher.with_name('_test_qwen3_moe_lora.py')
            os.chdir(sys.argv[2])
            cases = [('test_fp32', 2), ('test_bf16', 2), ('test_facade_bf16', 2), ('test_ep2_fp32', 2),
                     ('test_ep2_bf16', 4), ('test_ep4_bf16', 4), ('test_ep2_bf16_recompute', 2)]
            with patch.object(distributed_launcher.subprocess, 'run',
                              return_value=SimpleNamespace(returncode=0)) as spawn:
                for case_name, ranks in cases:
                    run_lora_case(str(launcher), case_name, num_proc=ranks)
                    command = spawn.call_args.args[0]
                    assert command[-1] == f'{expected}::{case_name}', f'Unexpected worker command: {command}'
                    assert f'--nproc-per-node={ranks}' in command, f'Incorrect rank count: {command}'
                    assert expected.is_file(), f'Worker fixture is missing: {expected}'
                assert spawn.call_count == len(cases), f'Expected {len(cases)} launches, got {spawn.call_count}'
            assert 'torch' not in sys.modules, 'Launcher unexpectedly imported torch'
            assert 'hyper_parallel' not in sys.modules, 'Launcher unexpectedly imported hyper_parallel'
        """)
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary)
            launcher = bundle / "tests" / "torch" / "peft" / "test_qwen3_moe_lora.py"
            launcher.parent.mkdir(parents=True)
            launcher.with_name("_test_qwen3_moe_lora.py").write_text("# Worker path fixture.\n", encoding="utf-8")
            for directory in (bundle, bundle / "tests", launcher.parent):
                with self.subTest(directory=str(directory)):
                    subprocess.run([sys.executable, "-c", program, str(launcher), str(directory)],
                                   cwd=tests_root.parent, check=True)
