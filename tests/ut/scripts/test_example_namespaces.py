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
"""Check the installed public model example from outside the checkout."""

from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class TestExampleNamespaces(unittest.TestCase):
    """Verify that the installed package exposes its public example namespace."""

    def test_installed_module_family_example(self) -> None:
        """Run the example forward pass from a fresh interpreter."""
        # CI installs the wheel and stages tests separately.
        package_spec = find_spec("hyper_parallel")
        if package_spec is None or package_spec.origin is None:
            self.fail("hyper_parallel must be importable as a regular package")
        package_root = Path(package_spec.origin).resolve().parent
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(package_root.parent), environment.get("PYTHONPATH")))
        )
        program = """
import torch

from examples.torch.module_family import DecoderConfig, FamilyDecoder

model = FamilyDecoder(DecoderConfig())
assert model(torch.ones(1, 2, 8)).shape == (1, 2, 8)
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", program], cwd=directory,
                capture_output=True, text=True, check=False, timeout=120,
                env=environment,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
