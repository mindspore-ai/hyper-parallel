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
"""Resolve an Ascend C extension only when its operator is first used."""

import os
import threading
from pathlib import Path
from typing import Optional

import torch

from ._build.builder import Extension, build, runtime_abi
from ._build.cache import verify

_LOCK = threading.Lock()


def _prebuilt(spec: Extension) -> Optional[Path]:
    explicit = os.getenv(spec.override)
    if explicit:
        path = Path(explicit).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"Expected a PyTorch operator library at {path}")
        return path
    for directory in os.getenv("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep):
        if directory and Path(directory).is_absolute():
            path = Path(directory) / "op_api" / "lib" / spec.library
            if path.is_file():
                return path
    packaged = spec.root / "lib" / spec.library
    if packaged.exists() or packaged.with_suffix(".json").exists():
        verify(packaged, runtime_abi(spec))
        return packaged
    return None


def load_kernel(spec: Extension) -> None:
    """Load once per process and confirm that the bridge registered its operator.

    Args:
        spec: Operator to resolve or build.
    """
    with _LOCK:
        if hasattr(torch.ops.hyper_parallel, spec.operator):
            return
        library = _prebuilt(spec) or build(spec)
        torch.ops.load_library(str(library))
        if not hasattr(torch.ops.hyper_parallel, spec.operator):
            raise RuntimeError(f"{library} did not register hyper_parallel::{spec.operator}")
