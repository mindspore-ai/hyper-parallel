#!/usr/bin/env python3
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
"""Record versions without importing device runtimes or changing the environment."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys


def record(repo: Path) -> dict:
    """Capture protected versions and the installed framework overlay."""
    versions = {"python": platform.python_version(), "executable": sys.executable}
    for package in ("torch", "torch-npu", "torchvision", "lerobot", "datasets", "pyarrow", "pandas",
                    "transformers", "peft", "safetensors"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "absent"
    cann = Path("/usr/local/Ascend/cann-8.5.0/aarch64-linux/ascend_toolkit_install.info")
    versions["cann_install_info"] = cann.read_text() if cann.exists() else "unavailable"
    versions["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=repo)
    versions["tracked_diff_sha256"] = hashlib.sha256(diff).hexdigest()
    return versions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(record(args.repo), indent=2))
