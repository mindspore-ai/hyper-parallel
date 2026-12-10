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
"""Framework-free LoRA worker launch logic shared by UT and ST bundles."""

from pathlib import Path

from tests.common.distributed_launcher import torchrun_case


def run_lora_case(launcher_file: str, case_name: str, num_proc: int) -> None:
    """Launch a LoRA worker beside its ST entry, independently of the current directory.

    Args:
        launcher_file: ST entry's own ``__file__`` path.
        case_name: Pytest function to execute in the worker.
        num_proc: Number of distributed worker processes.
    """
    worker = Path(launcher_file).resolve().with_name("_test_qwen3_moe_lora.py")
    torchrun_case(str(worker), case_name, num_proc=num_proc)
