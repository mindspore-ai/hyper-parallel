# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Build the optional A3 MoonEP routing extension with CANN and torch_npu."""

import argparse
import os
import platform
import shlex
import subprocess
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    """Stage the two routing shared libraries in a HyperParallel native payload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload_root", type=Path, help="root of the HyperParallel native payload")
    args = parser.parse_args()
    import torch  # pylint: disable=import-outside-toplevel
    import torch_npu  # pylint: disable=import-outside-toplevel

    cann = Path(os.environ["ASCEND_HOME_PATH"])
    source = Path(__file__).resolve().parent / "csrc"
    torch_root = Path(torch.__file__).resolve().parent
    npu_root = Path(torch_npu.__file__).resolve().parent
    output = args.payload_root / "distributed" / "expert_parallel" / "moonep" / "routing"
    output.mkdir(parents=True, exist_ok=True)
    cann_headers = (
        "include", "include/runtime", "pkg_inc", "pkg_inc/runtime",
        "asc/include", "asc/include/interface", "asc/include/utils", "asc/impl",
        "compiler/tikcpp", "compiler/tikcpp/tikcfw", "compiler/tikcpp/tikcfw/impl",
        "compiler/tikcpp/tikcfw/interface", f"{platform.machine()}-linux/include",
    )
    includes = [f"-I{cann / name}" for name in cann_headers if (cann / name).is_dir()]
    hardening = "-Wl,-z,relro,-z,now,-z,noexecstack"
    kernel_library = "libhp_moonep_plan.so"
    extension = f"_moonep_plan{sysconfig.get_config_var('EXT_SUFFIX')}"
    with TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        subprocess.run([
            "bisheng", "-x", "asc", "--npu-arch=dav-2201", "--cce-auto-sync=off", "--cce-fatobj-link",
            "-shared", "-fPIC", "-O2", "-std=c++17", hardening, str(source / "plan.asc"),
            "-o", str(stage / kernel_library), f"-Wl,-soname,{kernel_library}",
            *includes, f"-L{cann / 'lib64'}", "-lascendcl", "-lruntime", "-ldl",
        ], check=True)
        host_includes = [torch_root / "include", torch_root / "include/torch/csrc/api/include",
                         npu_root / "include", Path(sysconfig.get_path("include"))]
        subprocess.run([
            *shlex.split(os.environ.get("CXX", "g++")), "-shared", "-fPIC", "-O2", "-std=c++20", hardening,
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
            str(source / "plan_bridge.cpp"), "-o", str(stage / extension), *includes,
            *(f"-I{path}" for path in host_includes), "-Wl,-rpath,$ORIGIN",
            *(f"-L{path}" for path in (stage, torch_root / "lib", npu_root / "lib", cann / "lib64")),
            "-lhp_moonep_plan", "-ltorch_npu", "-ltorch", "-ltorch_cpu", "-lc10", "-ltorch_python", "-lascendcl",
        ], check=True)
        (stage / kernel_library).replace(output / kernel_library)
        (stage / extension).replace(output / extension)


if __name__ == "__main__":
    main()
