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
"""Snapshot CANN inputs and apply pinned diffs in an isolated include directory."""

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


def _read_checked(root, hashes):
    contents = {}
    for name, expected in hashes.items():
        path = root / name
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"CANN input checksum mismatch at {path}. Check the toolkit or use a prebuilt library.")
        contents[name] = data
    return contents


@dataclass(frozen=True)
class Sources:
    """Verified headers and patches for one operator."""

    root: Path
    headers: dict[str, bytes]
    patches: dict[str, bytes]
    manifest_digest: str

    def stage(self, target: Path) -> None:
        """Materialize verified bytes before compilation.

        Args:
            target: Private include directory in the temporary build tree.
        """
        target.mkdir()
        for name, data in self.headers.items():
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if not self.patches:
            return
        executable = shutil.which("patch")
        if not executable:
            raise RuntimeError("Patching CANN sources requires the patch utility")
        for diff in self.patches.values():
            subprocess.run([executable, "-p1", "--batch", "--fuzz=0", "--forward", "--quiet"],
                           cwd=target, input=diff, check=True)


def snapshot(root: Path, impl: Path) -> Sources:
    """Read the CANN files and local diffs once, before looking up the build cache.

    Args:
        root: Operator source directory containing cann.lock.json.
        impl: Installed CANN implementation directory.
    """
    data = (root / "cann.lock.json").read_bytes()
    manifest = json.loads(data)
    source = impl / manifest["source"]
    return Sources(source, _read_checked(source, manifest["headers"]), _read_checked(root, manifest["patches"]),
                   hashlib.sha256(data).hexdigest())
