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
"""Check package metadata and source-defined operator interfaces."""

import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.metadata import distribution
from pathlib import Path

from hyper_parallel.components import ops as operators

OPS_DIR = Path(operators.__file__).resolve().parent
ROOT = OPS_DIR.parents[2]


class TestOperatorPackaging(unittest.TestCase):
    """Preserve source interfaces and the typing marker in metadata and Python builds."""

    def test_build_packages_source_interfaces_without_generating_stubs(self) -> None:
        """Packaging works with no generator script and leaves source declarations untouched."""
        if not (ROOT / "setup.py").is_file():
            # Wheel gates ship tests separately from sources; verify the actual build payload there.
            self._check_installed_interfaces()
            return
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("setup.py", "README.md", "requirements.txt"):
                shutil.copyfile(ROOT / name, root / name)
            target = root / "hyper_parallel/components/ops"
            shutil.copytree(OPS_DIR, target, ignore=shutil.ignore_patterns("__pycache__"))
            for package in (target.parent, target.parent.parent):
                (package / "__init__.py").touch()
            source = target / "__init__.py"
            before = source.read_bytes(), source.stat().st_mtime_ns
            metadata = subprocess.run(
                [sys.executable, "setup.py", "egg_info"], cwd=root,
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(metadata.returncode, 0, metadata.stdout + metadata.stderr)
            output = root / "build/lib"
            built = subprocess.run(
                [sys.executable, "setup.py", "build_py", "--build-lib", str(output)],
                cwd=root, capture_output=True, text=True, check=False,
            )
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            built_ops = output / "hyper_parallel/components/ops"
            self.assertEqual((built_ops / "__init__.py").read_bytes(), source.read_bytes())
            self.assertEqual((built_ops / "impl/swiglu.py").read_bytes(), (target / "impl/swiglu.py").read_bytes())
            self.assertTrue((built_ops / "py.typed").is_file())
            self.assertFalse(list(built_ops.glob("*.pyi")))
            self.assertEqual((source.read_bytes(), source.stat().st_mtime_ns), before)

    def _check_installed_interfaces(self) -> None:
        """Check source interfaces and the typing marker in the installed distribution manifest."""
        package = distribution("hyper_parallel")
        entries = {str(entry): entry for entry in package.files or ()}
        prefix = "hyper_parallel/components/ops/"
        for relative in ("__init__.py", "impl/swiglu.py", "py.typed"):
            self.assertIn(prefix + relative, entries)
            installed = package.locate_file(entries[prefix + relative])
            self.assertEqual(installed.read_bytes(), (OPS_DIR / relative).read_bytes())
        self.assertFalse(any(name.startswith(prefix) and name.endswith(".pyi") for name in entries))


class TestPackageReadme(unittest.TestCase):
    """Verify README links in a source build or the installed wheel."""

    def test_pypi_links(self) -> None:
        """Resolve files, directories and images without changing README examples or external links."""
        project = "mindspore-ai/hyper-parallel"
        repo = f"https://github.com/{project}"
        raw_repo = f"https://raw.githubusercontent.com/{project}"
        setup_file = ROOT / "setup.py"
        if not setup_file.is_file():
            # Wheel jobs run outside the source tree. Inspect the published metadata format directly.
            metadata = distribution("hyper_parallel").read_text("METADATA")
            self.assertIsNotNone(metadata)
            revision = (ROOT / "hyper_parallel" / ".commit_id").read_text(encoding="utf-8").splitlines()[-1]
            ref = revision if len(revision) == 40 else "master"
            self.assertIn(f'src="{raw_repo}/{ref}/docs/images/', metadata)
            self.assertIn(f'href="{repo}/blob/{ref}/docs/', metadata)
            return

        raw = f"{raw_repo}/master"
        readme = (
            '<source srcset="docs/dark.svg 1x, ./docs/large.svg 2x">\n'
            '<img src="./docs/logo.svg">\n'
            '<a href="README.zh.md">中文</a> [Guide](./docs/index.md#training) [Models](models)\n'
            '[![Badge](https://example.org/badge)](docs/index.md) ![QR](docs/qr.png)\n'
            '![Logo][brand] [More][docs]\n\n'
            '[brand]: ./images/brand.png\n[docs]: docs/start.md "Guide"\n'
            '[Top](#top) `[Example](local.md)`\n'
            '~~~md\n[Example](local.md)\n~~~\n'
        )
        get_readme_content = runpy.run_path(str(setup_file))["get_readme_content"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "models").mkdir()
            source = root / "README.md"
            source.write_text(readme, encoding="utf-8")
            description = get_readme_content(root)
            commit = "a" * 40
            pinned = get_readme_content(root, revision=commit)
            self.assertEqual(pinned, description.replace("/master/", f"/{commit}/"))
            self.assertEqual(source.read_text(encoding="utf-8"), readme)

        self.assertEqual(description, (
            f'<source srcset="{raw}/docs/dark.svg 1x, {raw}/docs/large.svg 2x">\n'
            f'<img src="{raw}/docs/logo.svg">\n'
            f'<a href="{repo}/blob/master/README.zh.md">中文</a> '
            f'[Guide]({repo}/blob/master/docs/index.md#training) [Models]({repo}/tree/master/models)\n'
            f'[![Badge](https://example.org/badge)]({repo}/blob/master/docs/index.md) ![QR]({raw}/docs/qr.png)\n'
            '![Logo][brand] [More][docs]\n\n'
            f'[brand]: {raw}/images/brand.png\n[docs]: {repo}/blob/master/docs/start.md "Guide"\n'
            '[Top](#top) `[Example](local.md)`\n'
            '~~~md\n[Example](local.md)\n~~~\n'
        ))
