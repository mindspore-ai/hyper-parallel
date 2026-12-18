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
"""Check README destinations passed to the package builder."""

import runpy
import tempfile
import unittest
from pathlib import Path


class TestPackageReadme(unittest.TestCase):
    """Exercise the build without importing the runtime package."""

    def test_pypi_links(self) -> None:
        """Resolve files, directories and images without changing README examples or external links."""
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
        setup_file = Path(__file__).resolve().parents[2] / "setup.py"
        get_readme_content = runpy.run_path(str(setup_file))["get_readme_content"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "models").mkdir()
            source = root / "README.md"
            source.write_text(readme, encoding="utf-8")
            description = get_readme_content(root)
            self.assertEqual(source.read_text(encoding="utf-8"), readme)

        repo = "https://github.com/mindspore-ai/hyper-parallel"
        raw = "https://raw.githubusercontent.com/mindspore-ai/hyper-parallel/master"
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
