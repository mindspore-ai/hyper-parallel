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
# =====================================================================
"""Check isolation of the native V4.1 parity validator."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from hyper_parallel.models.deepseek_v41.adapter.validation import native_module_parity as parity


class TestNativeModuleParity(unittest.TestCase):
    """Keep released inference imports scoped to the selected repository."""

    def test_probe_checks_only_the_requested_kernel(self) -> None:
        """A namesake on PYTHONPATH cannot mask a broken kernel under safe-path mode."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            inference = root / "inference"
            inference.mkdir()
            (root / "kernel.py").write_text("value = 1\n", encoding="utf-8")
            kernel = inference / "kernel.py"
            with patch.dict(os.environ, {"PYTHONPATH": tmpdir, "PYTHONSAFEPATH": "1"}):
                kernel.write_text("raise ImportError('native dependency missing')\n", encoding="utf-8")
                result = parity._probe_native_kernel_import(root)
                self.assertEqual(result["status"], "unsupported")
                self.assertIn("native dependency missing", result["reason"])
                kernel.write_text("import kernel\n", encoding="utf-8")
                self.assertEqual(parity._probe_native_kernel_import(root)["status"], "pass")

    def test_unused_vision_dependency_is_not_imported(self) -> None:
        """A text-only model need not install dependencies of unused siblings."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            inference = root / "inference"
            inference.mkdir()
            (inference / "engram.py").write_text("value = 7\n", encoding="utf-8")
            (inference / "vision.py").write_text("raise ImportError('optional vision')\n", encoding="utf-8")
            (inference / "model.py").write_text("from engram import value\n", encoding="utf-8")
            native, _ = parity._load_native_modules(root)
            self.assertEqual(native.value, 7)

    def test_load_native_modules_restores_siblings(self) -> None:
        """Resolve sibling files even with cached names and restore the cache on failure."""
        names = ("kernel", "engram", "vision", "image_processor", "deepseek_v41_native_model")
        cached = {name: ModuleType(name) for name in names}
        search_path = list(sys.path)
        with tempfile.TemporaryDirectory() as tmpdir, patch.dict(sys.modules, cached):
            root = Path(tmpdir)
            inference = root / "inference"
            inference.mkdir()
            for name in ("engram", "vision", "image_processor"):
                (inference / f"{name}.py").write_text("value = 3\n", encoding="utf-8")
            model = inference / "model.py"
            model.write_text(
                "import sys, kernel, engram, vision, image_processor\n"
                "search_path = list(sys.path)\n"
                "result = kernel.act_quant(engram.value + vision.value + image_processor.value)\n",
                encoding="utf-8",
            )
            native, engram = parity._load_native_modules(root)
            self.assertEqual(native.search_path, search_path)
            self.assertEqual(native.result, 9)
            self.assertIs(native.engram, engram)
            for name, module in cached.items():
                self.assertIs(sys.modules[name], module)

            model.write_text("raise RuntimeError('broken model')\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "broken model"):
                parity._load_native_modules(root)
            self.assertEqual(sys.path, search_path)
            for name, module in cached.items():
                self.assertIs(sys.modules[name], module)
