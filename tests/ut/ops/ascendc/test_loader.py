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
"""Unit tests for loading an optional Ascend 950 RNG extension without NPU hardware."""
import os
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hyper_parallel.ops.ascendc import _loader
from hyper_parallel.ops.ascendc._build.cache import cached_library
from hyper_parallel.ops.ascendc.philox.api import PHILOX


class TestKernelLoader(unittest.TestCase):
    """Check the supported loading routes and fail closed on incompatible inputs."""

    def setUp(self) -> None:
        """Isolate each test from installed extensions and vendor search paths."""
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.spec = replace(PHILOX, root=self.root)
        env = patch.dict(os.environ, {"HYPER_PARALLEL_RNG_LIBRARY": "", "ASCEND_CUSTOM_OPP_PATH": ""})
        env.start()
        self.addCleanup(env.stop)

    def test_vendor_priority(self):
        """
        Feature: Prebuilt Ascend RNG extension
        Description: Search a list of vendor roots and then provide an explicit PyTorch extension.
        Expectation: Ignore ordinary ACLNN libraries and prefer the user's explicit library.
        """
        vendor = self.root / "vendor"
        lib = vendor / "op_api" / "lib"
        lib.mkdir(parents=True)
        (lib / "libcust_opapi.so").touch()
        os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join([str(self.root / "missing"), str(vendor)])
        self.assertIsNone(_loader._prebuilt(self.spec))
        bridge = lib / "libhp_rng_torch.so"
        bridge.touch()
        self.assertEqual(_loader._prebuilt(self.spec), bridge)
        explicit = self.root / "example.so"
        os.environ["HYPER_PARALLEL_RNG_LIBRARY"] = str(explicit)
        with self.assertRaises(FileNotFoundError):
            _loader._prebuilt(self.spec)
        explicit.touch()
        self.assertEqual(_loader._prebuilt(self.spec), explicit)

    @patch.object(_loader, "runtime_abi", return_value={"torch": "test"})
    @patch.object(_loader, "build")
    @patch.object(_loader, "torch")
    def test_packaged_library(self, torch_mock, jit, runtime_abi):
        """
        Feature: Precompiled Ascend C wheel
        Description: Load a staged binary, change its ABI and then corrupt its contents.
        Expectation: Only the matching library loads, with no JIT fallback on either failure.
        """
        torch_mock.ops.hyper_parallel = SimpleNamespace()
        with patch.dict(os.environ, {"TORCH_EXTENSIONS_DIR": str(self.root)}):
            library = cached_library("op", self.spec.library, "key", runtime_abi.return_value,
                                     lambda output: output.write_bytes(b"built"))
        packaged = self.root / "lib"
        packaged.mkdir()
        for path in (library, library.with_suffix(".json")):
            shutil.copy2(path, packaged)
        self.assertEqual(_loader._prebuilt(self.spec), packaged / self.spec.library)
        runtime_abi.return_value = {"torch": "another"}
        with self.assertRaisesRegex(RuntimeError, "ABI mismatch"):
            _loader.load_kernel(self.spec)
        runtime_abi.return_value = {"torch": "test"}
        (packaged / self.spec.library).write_bytes(b"corrupted")
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            _loader.load_kernel(self.spec)
        jit.assert_not_called()
        torch_mock.ops.load_library.assert_not_called()

    @patch.object(_loader, "build")
    @patch.object(_loader, "torch")
    def test_concurrent_registration(self, torch_mock, jit):
        """
        Feature: Lazy Ascend RNG registration
        Description: Several threads request the same op followed by a second use.
        Expectation: The first request loads the extension once and all other requests reuse the op.
        """
        ops = torch_mock.ops
        ops.hyper_parallel = SimpleNamespace()
        ops.load_library.side_effect = lambda _: setattr(ops.hyper_parallel, self.spec.operator, Mock())
        jit.return_value = self.root / "jit.so"
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: _loader.load_kernel(self.spec), range(16)))
        _loader.load_kernel(self.spec)
        jit.assert_called_once_with(self.spec)
        ops.load_library.assert_called_once_with(str(jit.return_value))

    @patch.object(_loader, "build")
    @patch.object(_loader, "torch")
    def test_missing_registration(self, torch_mock, jit):
        """
        Feature: Prebuilt extension validation
        Description: Load an explicit extension that does not register the expected op.
        Expectation: Fail without falling back to JIT or the default NPU random operators.
        """
        torch_mock.ops.hyper_parallel = SimpleNamespace()
        library = self.root / "unrelated.so"
        library.touch()
        os.environ["HYPER_PARALLEL_RNG_LIBRARY"] = str(library)
        with self.assertRaisesRegex(RuntimeError, "did not register"):
            _loader.load_kernel(self.spec)
        jit.assert_not_called()
