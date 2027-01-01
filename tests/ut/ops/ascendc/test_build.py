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
"""Check the shared Ascend C build path with synthetic compiler inputs."""

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from hyper_parallel.ops.ascendc._build import builder, cache
from hyper_parallel.ops.ascendc._build.patch import snapshot


class TestBuild(unittest.TestCase):
    """Exercise patching, invalidation and publication without a CANN installation."""

    def setUp(self) -> None:
        """Create a local operator and an independent synthetic CANN installation."""
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        env = patch.dict(os.environ, {"TORCH_EXTENSIONS_DIR": str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        self.op = self.root / "example"
        self.op.mkdir()
        self.header = self.root / "installed" / "source.h"
        self.header.parent.mkdir()
        self.header.write_bytes(b"old\n")
        self.diff = self.op / "source.patch"
        self.diff.write_bytes(b"--- a/source.h\n+++ b/source.h\n@@ -1 +1 @@\n-old\n+new\n")
        manifest = {
            "source": "installed",
            "headers": {self.header.name: hashlib.sha256(self.header.read_bytes()).hexdigest()},
            "patches": {self.diff.name: hashlib.sha256(self.diff.read_bytes()).hexdigest()},
        }
        (self.op / "cann.lock.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_source_mismatch(self):
        """
        Feature: Source verification
        Description: Modify a pinned header or patch before taking the snapshot.
        Expectation: Reject both changes before a compiler runs.
        """
        for path in (self.header, self.diff):
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_bytes(b"unknown")
                with self.assertRaisesRegex(RuntimeError, path.name):
                    snapshot(self.op, self.root)
                path.write_bytes(original)

    @unittest.skipUnless(shutil.which("patch"), "requires patch")
    def test_private_copy(self):
        """
        Feature: Private include tree
        Description: Stage a verified snapshot after the installed header changes.
        Expectation: The private tree uses the original bytes and the installation stays untouched.
        """
        inputs = snapshot(self.op, self.root)
        self.header.write_bytes(b"changed\n")
        private = self.root / "private"
        inputs.stage(private)
        self.assertEqual(self.header.read_bytes(), b"changed\n")
        self.assertEqual((private / self.header.name).read_bytes(), b"new\n")

    def test_invalidation(self):
        """
        Feature: Build cache identity
        Description: Change the source, target ABI and pinned input manifest separately.
        Expectation: Each change selects a distinct cache entry.
        """
        spec = builder.Extension(self.op, "example", "example.so", "EXAMPLE_LIBRARY", "dav-3510")
        inputs = snapshot(self.op, self.root)
        key = builder._fingerprint(spec, {}, (), inputs)
        self.assertNotEqual(key, builder._fingerprint(spec, {"torch": "changed"}, (), inputs))
        source = self.op / "example.asc"
        source.write_bytes(b"new")
        self.assertNotEqual(key, builder._fingerprint(spec, {}, (), inputs))
        source.unlink()
        manifest = self.op / "cann.lock.json"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        self.assertNotEqual(key, builder._fingerprint(spec, {}, (), snapshot(self.op, self.root)))

    def test_cache(self):
        """
        Feature: Shared library cache
        Description: Compete for one output and then overwrite the resulting binary.
        Expectation: Build once initially and rebuild only after corruption.
        """
        compile_fn = Mock(side_effect=lambda output: output.write_bytes(b"complete"))

        def _request(_):
            return cache.cached_library("example", "example.so", "key", {}, compile_fn)

        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(_request, range(8)))
        self.assertEqual(len(set(outputs)), 1)
        compile_fn.assert_called_once()
        outputs[0].write_bytes(b"partial")
        self.assertEqual(_request(0).read_bytes(), b"complete")
        self.assertEqual(compile_fn.call_count, 2)

    def test_failed_compile(self):
        """
        Feature: Failure recovery
        Description: Fail after writing a partial library and retry with a working compiler.
        Expectation: No partial output is visible and the next request succeeds.
        """
        def _fail(output):
            output.write_bytes(b"partial")
            raise RuntimeError("failed compilation")

        with self.assertRaisesRegex(RuntimeError, "failed compilation"):
            cache.cached_library("example", "example.so", "key", {}, _fail)
        self.assertFalse(list(self.root.rglob("*.so")))
        library = cache.cached_library("example", "example.so", "key", {}, lambda output: output.write_bytes(b"ok"))
        self.assertEqual(library.read_bytes(), b"ok")
