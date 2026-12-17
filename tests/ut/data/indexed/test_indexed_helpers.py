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
"""Unit tests for indexed helper discovery and source-mode compilation."""

from __future__ import annotations

import builtins
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from typing import Any
import unittest
from unittest.mock import Mock, patch

from hyper_parallel.data import offline
from hyper_parallel.data.offline.blended_dataset import BlendedDataset
from hyper_parallel.tools.dryrun.simulation import simulate_device_runtime


_CPP_MODULE_NAME = "hyper_parallel.data.offline._indexed_helpers_cpp"
_HELPER_SOURCE = Path(offline.__file__).with_name("helpers.py")
_REPO_ROOT = Path(__file__).resolve().parents[4]
_EXPECTED_LIBRARY = _HELPER_SOURCE.parent / "_indexed_helpers_cpp.test.so"
_EXPECTED_COMMAND = [
    "make",
    "-B",
    "-C",
    str(_HELPER_SOURCE.parent / "csrc"),
    f"PYTHON={sys.executable}",
    f"OUTPUT={_EXPECTED_LIBRARY}.tmp",
]


class _MissingThenAvailableImporter:
    """Raise for the first helper import, then return a fake built module."""

    def __init__(self, cpp_module: ModuleType) -> None:
        """Initialize the importer with the module returned after compilation."""
        self.cpp_module = cpp_module
        self.calls = 0
        self._original_import = builtins.__import__

    def __call__(
        self,
        name: str,
        globals_: dict[str, Any] | None = None,
        locals_: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        """Delegate ordinary imports and simulate one missing native helper."""
        if name == _CPP_MODULE_NAME:
            self.calls += 1
            if self.calls == 1:
                raise ImportError("indexed helper is not built")
            return self.cpp_module
        return self._original_import(name, globals_, locals_, fromlist, level)


def _make_cpp_module():
    """Create a fake native helper module with the required exports."""
    cpp_module = ModuleType(_CPP_MODULE_NAME)
    cpp_module.build_blending_indices = Mock(name="build_blending_indices")
    cpp_module.build_sample_index_int32 = Mock(name="build_sample_index_int32")
    cpp_module.build_sample_index_int64 = Mock(name="build_sample_index_int64")
    return cpp_module


def _execute_helper_module(importer):
    """Execute helpers.py under an isolated module name."""
    spec = importlib.util.spec_from_file_location("_helpers_under_test", _HELPER_SOURCE)
    module = importlib.util.module_from_spec(spec)
    with patch("builtins.__import__", side_effect=importer):
        spec.loader.exec_module(module)
    return module


class TestIndexedPackagePath(unittest.TestCase):
    """Verify source builds expose their staged native helper directory."""

    def test_extend_native_path_appends_existing_payload_once(self):
        """Verify source payload discovery does not duplicate package paths.

        Feature: Indexed helper source delivery.
        Description: Create a repository-shaped temporary payload and extend the package path twice.
        Expectation: The staged native directory is appended exactly once.
        """
        with tempfile.TemporaryDirectory() as temporary_directory:
            repository = Path(temporary_directory)
            package_file = repository / "hyper_parallel/data/offline/__init__.py"
            package_file.parent.mkdir(parents=True)
            package_file.touch()
            (repository / "setup.py").touch()
            native = repository / "build/native/payload/hyper_parallel/data/offline"
            native.mkdir(parents=True)
            package_path = []

            offline._extend_native_path(str(package_file), package_path)
            offline._extend_native_path(str(package_file), package_path)

        self.assertEqual(package_path, [str(native)])


class TestIndexedHelperCompilation(unittest.TestCase):
    """Verify indexed helper source compilation without invoking a compiler."""

    def setUp(self) -> None:
        """Disable simulation before each test and restore it afterwards."""
        simulate_device_runtime(False)
        self.addCleanup(simulate_device_runtime, False)

    def test_rank_zero_builds_and_loads_helper(self):
        """Verify rank zero builds and atomically publishes the native helper.

        Feature: Indexed helper JIT compilation.
        Description: Simulate a missing extension on local rank zero with compiler calls mocked.
        Expectation: Make writes a temporary library that is atomically published and imported.
        """
        cpp_module = _make_cpp_module()
        importer = _MissingThenAvailableImporter(cpp_module)

        with patch.dict(os.environ, {"LOCAL_RANK": "0"}), \
                patch("sysconfig.get_config_var", return_value=".test.so"), \
                patch("subprocess.run") as mock_run, \
                patch("os.replace") as mock_replace, \
                patch("time.monotonic", side_effect=[10.0, 12.5]), \
                patch("importlib.invalidate_caches") as mock_invalidate:
            module = _execute_helper_module(importer)

        mock_run.assert_called_once_with(_EXPECTED_COMMAND, check=True)
        mock_replace.assert_called_once_with(f"{_EXPECTED_LIBRARY}.tmp", _EXPECTED_LIBRARY)
        mock_invalidate.assert_called_once_with()
        self.assertEqual(importer.calls, 2)
        self.assertIs(getattr(module, "build_sample_index_int32"), getattr(cpp_module, "build_sample_index_int32"))

    def test_simulated_nonzero_rank_builds_helper(self):
        """Verify the selected simulation rank builds without local rank zero.

        Feature: Indexed helper JIT compilation under dry-run simulation.
        Description: Enable simulation on local rank five with no published helper.
        Expectation: The current rank runs make, publishes atomically and imports the helper.
        """
        cpp_module = _make_cpp_module()
        importer = _MissingThenAvailableImporter(cpp_module)

        with patch.dict(os.environ, {"LOCAL_RANK": "5"}), \
                patch("sysconfig.get_config_var", return_value=".test.so"), \
                patch("subprocess.run") as mock_run, \
                patch("os.replace") as mock_replace, \
                patch("time.monotonic", side_effect=[10.0, 12.5]), \
                patch("time.sleep") as mock_sleep, \
                patch("importlib.invalidate_caches") as mock_invalidate:
            simulate_device_runtime(True)
            module = _execute_helper_module(importer)

        mock_run.assert_called_once_with(_EXPECTED_COMMAND, check=True)
        mock_replace.assert_called_once_with(f"{_EXPECTED_LIBRARY}.tmp", _EXPECTED_LIBRARY)
        mock_sleep.assert_not_called()
        mock_invalidate.assert_called_once_with()
        self.assertEqual(importer.calls, 2)
        self.assertIs(getattr(module, "build_sample_index_int64"), getattr(cpp_module, "build_sample_index_int64"))

    def test_simulated_nonzero_rank_rebuilds_existing_helper(self):
        """Verify a published but unloadable helper is rebuilt under simulation.

        Feature: Indexed helper JIT compilation under dry-run simulation.
        Description: Simulate an existing library that still fails to import on local rank five.
        Expectation: The current rank compiles again instead of skipping the build.
        """
        cpp_module = _make_cpp_module()
        importer = _MissingThenAvailableImporter(cpp_module)

        with patch.dict(os.environ, {"LOCAL_RANK": "5"}), \
                patch("sysconfig.get_config_var", return_value=".test.so"), \
                patch("pathlib.Path.is_file", return_value=True), \
                patch("subprocess.run") as mock_run, \
                patch("os.replace") as mock_replace, \
                patch("time.monotonic", side_effect=[10.0, 12.5]), \
                patch("time.sleep") as mock_sleep:
            simulate_device_runtime(True)
            module = _execute_helper_module(importer)

        mock_run.assert_called_once_with(_EXPECTED_COMMAND, check=True)
        mock_replace.assert_called_once_with(f"{_EXPECTED_LIBRARY}.tmp", _EXPECTED_LIBRARY)
        mock_sleep.assert_not_called()
        self.assertEqual(importer.calls, 2)
        self.assertIs(getattr(module, "build_sample_index_int32"), getattr(cpp_module, "build_sample_index_int32"))

    def test_nonzero_rank_waits_for_rank_zero_output(self):
        """Verify nonzero ranks poll until the rank-zero helper appears.

        Feature: Indexed helper JIT coordination.
        Description: Simulate the shared library appearing after two polling intervals.
        Expectation: The nonzero rank sleeps twice without compiling and then imports the helper.
        """
        cpp_module = _make_cpp_module()
        importer = _MissingThenAvailableImporter(cpp_module)

        with patch.dict(os.environ, {"LOCAL_RANK": "1"}), \
                patch("sysconfig.get_config_var", return_value=".test.so"), \
                patch("pathlib.Path.is_file", side_effect=[False, False, True]), \
                patch("time.monotonic", side_effect=[10.0, 11.0, 12.0]), \
                patch("time.sleep") as mock_sleep, \
                patch("subprocess.run") as mock_run, \
                patch("importlib.invalidate_caches") as mock_invalidate:
            module = _execute_helper_module(importer)

        self.assertEqual(mock_sleep.call_count, 2)
        mock_sleep.assert_called_with(0.1)
        mock_run.assert_not_called()
        mock_invalidate.assert_called_once_with()
        self.assertEqual(importer.calls, 2)
        self.assertIs(getattr(module, "build_sample_index_int64"), getattr(cpp_module, "build_sample_index_int64"))

    def test_nonzero_rank_times_out_waiting_for_helper(self):
        """Verify nonzero-rank waiting has a bounded failure.

        Feature: Indexed helper JIT timeout.
        Description: Simulate rank zero never publishing the shared helper library.
        Expectation: The waiting rank raises the original import failure after 300 seconds.
        """
        importer = _MissingThenAvailableImporter(_make_cpp_module())

        with patch.dict(os.environ, {"LOCAL_RANK": "1"}), \
                patch("sysconfig.get_config_var", return_value=".test.so"), \
                patch("pathlib.Path.is_file", return_value=False), \
                patch("time.monotonic", side_effect=[10.0, 311.0]), \
                patch("time.sleep") as mock_sleep, \
                patch("importlib.invalidate_caches") as mock_invalidate:
            with self.assertRaisesRegex(ImportError, "Timed out waiting for rank 0"):
                _execute_helper_module(importer)

        mock_sleep.assert_not_called()
        mock_invalidate.assert_not_called()
        self.assertEqual(importer.calls, 1)


class TestHelperImportBoundary(unittest.TestCase):
    """Verify dataset builders only load the native helper when building indices."""

    def test_importing_dataset_builders_does_not_import_helpers(self):
        """Verify online and offline builders leave the native helper module unloaded.

        Feature: Lazy helper import.
        Description: Import the public text and blended dataset modules in a fresh interpreter.
        Expectation: sys.modules contains no offline helpers module and no build is attempted.
        """
        probe = (
            "import sys\n"
            "import hyper_parallel.data.offline.blended_dataset\n"
            "import hyper_parallel.data.text.build_dataset\n"
            "loaded = [name for name in sys.modules\n"
            "          if name.startswith('hyper_parallel.data.offline.helpers')]\n"
            "assert not loaded, loaded\n"
            "print('HELPERS_NOT_LOADED')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True, text=True, cwd=_REPO_ROOT, timeout=300, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("HELPERS_NOT_LOADED", result.stdout)

    def test_blended_dataset_loads_helper_when_building_indices(self):
        """Verify in-memory blend indices import the helper at call time.

        Feature: Lazy helper import.
        Description: Build indices for a cache-free blended view with a fake helper module.
        Expectation: The helper runs once with the requested weights and fills the index arrays.
        """
        helper_module = ModuleType("hyper_parallel.data.offline.helpers")

        def fake_build_blending_indices(dataset_index, dataset_sample_index, weights):
            """Assign every requested sample to source zero."""
            del dataset_sample_index, weights
            dataset_index[:] = 0

        helper_module.build_blending_indices = Mock(side_effect=fake_build_blending_indices)
        owner = SimpleNamespace(size=3, weights=[0.5, 0.5], datasets=[[0, 1, 2], [3, 4, 5]])
        with patch.dict(sys.modules, {"hyper_parallel.data.offline.helpers": helper_module}):
            dataset_index, sample_index = BlendedDataset._build_indices_in_memory(owner)

        helper_module.build_blending_indices.assert_called_once_with(
            dataset_index=dataset_index,
            dataset_sample_index=sample_index,
            weights=[0.5, 0.5],
        )
        self.assertEqual(dataset_index.tolist(), [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
