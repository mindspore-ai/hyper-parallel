# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Optional native CPU compiler for the fixed 8x16 MoonEP counts table."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import torch


@lru_cache(maxsize=1)
def _compiler():
    payload = os.environ.get("HYPER_PARALLEL_NATIVE_OUTPUT_ROOT")
    directory = Path(__file__).parent
    if payload:
        directory = Path(payload) / "distributed/expert_parallel/moonep/routing"
    path = directory / "libhp_moonep_host.so"
    if not path.is_file():
        return None
    library = ctypes.CDLL(str(path))
    compile_fn = library.compile_ep8
    compile_fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
                           ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    compile_fn.restype = ctypes.c_int
    compile_fn.policy = getattr(library, "compile_ep8_policy", None)
    if compile_fn.policy is not None:
        compile_fn.policy.argtypes = [*compile_fn.argtypes, ctypes.c_int64]
        compile_fn.policy.restype = ctypes.c_int
    return compile_fn


def supports_traffic_policy():
    """Require the same host compiler capability on all participating ranks."""
    compiler = _compiler()
    return compiler is not None and compiler.policy is not None


def compile_host_ep8(counts, rank, capacity, *, receive_limit=None):
    """Return packed descriptor, physical counts, ordered splits and migration flag."""
    if (counts.shape != (8, 16) or counts.device.type != "cpu" or counts.dtype != torch.int64
            or counts.stride(1) != 1 or counts.stride(0) < 16 or capacity != 2 or not 0 <= rank < 8):
        return None
    compiler = _compiler()
    if compiler is None:
        return None
    control = np.empty(16 * 17 + 16, dtype=np.int64)
    table = np.empty((8, 32), dtype=np.int32)
    splits = np.empty((4, 8), dtype=np.int64)
    with torch.profiler.record_function("MoonEP.host_ep8"):
        args = (counts.data_ptr(), counts.stride(0), rank, control.ctypes.data, table.ctypes.data, splits.ctypes.data)
        if receive_limit is None:
            status = compiler(*args)
        else:
            if compiler.policy is None or type(receive_limit) is not int or not 0 <= receive_limit <= 2**31 - 1:
                raise ValueError("Traffic-aware EP8 requires a supported compiler and a valid receive limit")
            status = compiler.policy(*args, receive_limit)
    if status < 0:
        return None
    sizes = splits.tolist()
    return control[:16 * 17 + sum(sizes[2])], table, sizes, bool(status)
