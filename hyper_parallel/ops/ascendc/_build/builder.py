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
"""Shared JIT and wheel builder for PyTorch Ascend C extensions."""

import hashlib
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import torch

from . import cache, patch


@dataclass(frozen=True)
class Extension:
    """One op_host/<name>.cpp and op_kernel/<name>.asc pair under the operator root."""

    root: Path
    operator: str
    library: str
    override: str
    architecture: str
    libraries: tuple[str, ...] = ()


def _toolkit(variable):
    if not os.getenv(variable):
        raise RuntimeError(f"Missing {variable}. Source the CANN toolkit set_env.sh first.")
    return Path(os.environ[variable]).resolve()


def runtime_abi(spec: Extension) -> dict:
    """Identify the runtime without requiring headers or compilers.

    Args:
        spec: Target extension.
    """
    import torch_npu  # pylint: disable=import-outside-toplevel

    version = _toolkit("ASCEND_OPP_PATH") / "version.info"
    return {
        "architecture": spec.architecture, "machine": platform.machine(),
        "torch": str(torch.__version__), "torch_npu": str(torch_npu.__version__),
        "cxx11_abi": torch.compiled_with_cxx11_abi(), "opp": hashlib.sha256(version.read_bytes()).hexdigest(),
    }


def _fingerprint(spec, abi, paths, sources):
    digest = hashlib.sha256(repr((spec, abi, paths, sources.manifest_digest, os.getenv("CXX"))).encode())
    for path in (Path(__file__), Path(patch.__file__)):
        digest.update(path.read_bytes())
    for path in sorted(spec.root.rglob("*")):
        if path.suffix in (".cpp", ".asc", ".h", ".hpp"):
            digest.update(path.relative_to(spec.root).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _compile(spec, output, sources, paths):
    compiler = shutil.which("bisheng")
    host = shutil.which(os.getenv("CXX", "c++"))
    if not compiler or not host:
        raise RuntimeError("Building Ascend C extensions requires bisheng and a C++20 compiler")
    cann, pytorch, npu = paths
    private = output.parent / "ascendc"
    sources.stage(private)
    obj = output.parent / "host.o"
    device = output.parent / "device.o"
    arch = f"--npu-arch={spec.architecture}"
    name = spec.root.name
    subprocess.run([
        host, "-std=c++20", "-O2", "-fPIC", "-c", spec.root / "op_host" / f"{name}.cpp", "-o", obj,
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
        f"-I{spec.root.parent}", f"-I{pytorch}/include", f"-I{npu}/include", f"-I{cann}/include",
    ], check=True)
    subprocess.run([
        compiler, arch, "-std=c++17", "-O3", "-fPIC", "-c", "-xasc",
        f"-I{private}", f"-I{spec.root.parent}", f"-I{sources.root}/common", f"-I{cann}/include/op_common",
        spec.root / "op_kernel" / f"{name}.asc", "-o", device,
    ], check=True)
    subprocess.run([
        compiler, arch, "-shared", obj, device, "-o", output,
        f"-L{pytorch}/lib", f"-L{npu}/lib", f"-L{cann}/lib64",
        "-ltorch_cpu", "-lc10", "-ltorch_npu", "-lascendcl", "-lruntime",
        *(f"-l{lib}" for lib in spec.libraries), "-lstdc++",
    ], check=True)


def build(spec: Extension) -> Path:
    """Build or reuse an operator for the current installation.

    Args:
        spec: Operator source layout and linkage.
    """
    import torch_npu  # pylint: disable=import-outside-toplevel

    abi = runtime_abi(spec)
    impl = _toolkit("ASCEND_OPP_PATH") / "built-in/op_impl/ai_core/tbe/impl"
    sources = patch.snapshot(spec.root, impl)
    paths = (_toolkit("ASCEND_HOME_PATH"), Path(torch.__file__).resolve().parent,
             Path(torch_npu.__file__).resolve().parent)
    key = _fingerprint(spec, abi, paths, sources)
    return cache.cached_library(spec.root.name, spec.library, key, abi,
                                lambda output: _compile(spec, output, sources, paths))
