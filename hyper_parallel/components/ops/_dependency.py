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
"""Load optional kernel dependencies and check symbols before selecting an adapter."""

from functools import lru_cache
from importlib import import_module
from threading import RLock, get_ident
from types import ModuleType
from typing import Callable, Optional

import torch

from .registry import ImplementationUnavailable
from .spec import Fn


_FLA_IMPORT_LOCK = RLock()


def require_package(name: str, *, loader: Optional[Callable[[str], ModuleType]] = None) -> ModuleType:
    """Import an optional package, preserving failures in its own imports.

    Args:
        name: Fully qualified package name.
        loader: Optional dependency-specific compatibility loader.
    """
    try:
        return (loader or import_module)(name)
    except ModuleNotFoundError as exc:
        if exc.name is not None and (exc.name == name or name.startswith(f"{exc.name}.")):
            raise ImplementationUnavailable(f"missing optional package {name}") from exc
        raise


def require_symbol(module: object, name: str) -> None:
    """Reject a candidate if the optional operator is not registered."""
    if not callable(getattr(module, name, None)):
        raise ImplementationUnavailable(f"missing operator {name}")


def load_cann(kernel: Fn, *symbols: str) -> Fn:
    """Return a CANN adapter after checking its required operator symbols."""
    package = require_package("cann_ops_transformer")
    for symbol in symbols:
        require_symbol(package, symbol)
    return kernel


@lru_cache(maxsize=None)
def import_fla_module(name: str) -> ModuleType:
    """Import FLA using its explicit Triton configurations and complete cache keys.

    Triton-Ascend's runtime replaces ``triton.autotune`` with an automatic-tiling
    tuner. Older releases interpret even explicit-config cache keys as at most
    six tiling axes. FLA imports unrelated kernels with more keys, so merely
    loading ShortConv can fail before any convolution runs.

    Keep the standard tuner during dependency registration only. Restore the
    caller's tuner even on import failure; do not patch dependency files or
    change the selected kernels, their configurations, or their cache keys.

    Args:
        name: FLA module to load lazily.

    Returns:
        The imported module.
    """
    # Both packages are optional; importing Hyper must not initialize either.
    import triton  # pylint: disable=import-outside-toplevel
    from triton.runtime.autotuner import autotune  # pylint: disable=import-outside-toplevel

    with _FLA_IMPORT_LOCK:
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            return import_module(name)
        # Finish the runtime's one-time replacement before binding FLA's tuner.
        import_module("triton.backends.ascend.runtime")
        previous = triton.autotune
        importing_thread = get_ident()

        def _scoped_autotune(*args, **kwargs):
            # Unrelated threads must retain the caller's original tuner.
            tuner = autotune if get_ident() == importing_thread else previous
            return tuner(*args, **kwargs)

        try:
            triton.autotune = _scoped_autotune
            return import_module(name)
        finally:
            triton.autotune = previous
