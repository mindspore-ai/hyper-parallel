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
"""Build the optional Ascend 950 Philox extension on first use."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch
from filelock import FileLock


_SRC = Path(__file__).resolve().parent


def _compile(dest, cann, opp, npu):
    compiler = shutil.which("bisheng")
    host = shutil.which(os.getenv("CXX", "c++"))
    if not compiler or not host:
        raise RuntimeError("Ascend Philox requires bisheng and a C++20 compiler")
    kernels = opp / "built-in/op_impl/ai_core/tbe/impl/ops_math/ascendc"
    pytorch = Path(torch.__file__).resolve().parent
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        obj = Path(temp) / "host.o"
        device = Path(temp) / "device.o"
        lib = Path(temp) / dest.name
        subprocess.run([
            host, "-std=c++20", "-O2", "-fPIC", "-c", _SRC / "philox.cpp", "-o", obj,
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
            f"-I{_SRC.parent}", f"-I{pytorch}/include", f"-I{npu}/include", f"-I{cann}/include",
        ], check=True)
        subprocess.run([
            compiler, "--npu-arch=dav-3510", "-std=c++17", "-O3", "-fPIC", "-c", "-xasc",
            f"-I{kernels}", f"-I{kernels}/common", f"-I{cann}/include/op_common",
            _SRC / "philox.asc", "-o", device,
        ], check=True)
        subprocess.run([
            compiler, "--npu-arch=dav-3510", "-shared", obj, device, "-o", lib,
            f"-L{pytorch}/lib", f"-L{npu}/lib", f"-L{cann}/lib64",
            "-ltorch_cpu", "-lc10", "-ltorch_npu", "-lascendcl", "-lruntime", "-lopapi_math", "-lstdc++",
        ], check=True)
        lib.replace(dest)


@lru_cache(maxsize=1)
def load_kernel() -> None:
    """Load the extension once per process and serialize builds across ranks."""
    # CPU and CUDA imports must not depend on torch_npu.
    import torch_npu  # pylint: disable=import-outside-toplevel

    if not os.getenv("ASCEND_HOME_PATH") or not os.getenv("ASCEND_OPP_PATH"):
        raise RuntimeError("Source the CANN toolkit set_env.sh before using Ascend Philox")
    cann = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    opp = Path(os.environ["ASCEND_OPP_PATH"]).resolve()
    npu = Path(torch_npu.__file__).resolve().parent
    versions = (torch.__version__, torch_npu.__version__, torch.compiled_with_cxx11_abi(), cann, opp, npu)
    digest = hashlib.sha256(repr(versions).encode())
    for path in (Path(__file__), _SRC / "philox.cpp", _SRC / "philox.h", _SRC / "philox.asc", opp / "version.info"):
        digest.update(path.read_bytes())
    cache = Path(os.getenv("TORCH_EXTENSIONS_DIR", Path.home() / ".cache/torch_extensions")) / "hp_philox"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = cache / f"philox_{digest.hexdigest()[:20]}.so"
    with FileLock(str(dest) + ".lock"):
        if not dest.is_file():
            _compile(dest, cann, opp, npu)
    torch.ops.load_library(str(dest))
