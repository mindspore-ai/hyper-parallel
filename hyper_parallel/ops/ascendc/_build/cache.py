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
"""Share compiled extensions across ranks and check packaged binaries before loading."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Callable

from filelock import FileLock


def _metadata(library, abi):
    return {"abi": abi, "sha256": hashlib.sha256(library.read_bytes()).hexdigest()}


def verify(library: Path, abi: dict) -> None:
    """Reject incomplete, corrupt or incompatible build outputs.

    Args:
        library: Shared object with an adjacent build manifest.
        abi: Current runtime versions and ABI.
    """
    manifest = library.with_suffix(".json")
    if json.loads(manifest.read_text(encoding="utf-8")) != _metadata(library, abi):
        raise RuntimeError(f"Ascend C library checksum or runtime ABI mismatch at {library}. Rebuild for this runtime.")


def cached_library(name: str, library: str, key: str, abi: dict, compile_fn: Callable[[Path], None]) -> Path:
    """Build once per fingerprint and publish only complete outputs under a per-key lock.

    Args:
        name: Operator directory name.
        library: Shared object filename.
        key: Fingerprint of inputs, toolchain and flags.
        abi: Runtime compatibility metadata.
        compile_fn: Function writing a shared object in a private directory.
    """
    root = Path(os.getenv("TORCH_EXTENSIONS_DIR", Path.home() / ".cache/torch_extensions"))
    dest = root.resolve() / "hp_ascendc" / name / key / library
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with FileLock(str(dest) + ".lock"):
        try:
            verify(dest, abi)
        except (FileNotFoundError, json.JSONDecodeError, RuntimeError):
            with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                output = Path(temp) / library
                compile_fn(output)
                metadata = json.dumps(_metadata(output, abi), sort_keys=True)
                output.with_suffix(".json").write_text(metadata, encoding="utf-8")
                output.replace(dest)
                output.with_suffix(".json").replace(dest.with_suffix(".json"))
    return dest
