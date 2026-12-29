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
"""Build the optional Ascend C library against the active PyTorch environment."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CMakeBuild(build_ext):
    """Keep Ascend compilation separate from the main HyperParallel build."""

    def build_extension(self, ext: Extension) -> None:
        """Build and stage a dispatcher library in the platform-specific wheel.

        Args:
            ext: Setuptools extension describing the output library.
        """
        home = os.environ.get("ASCEND_HOME_PATH")
        if not home:
            raise RuntimeError("Source the CANN toolkit set_env.sh before building ascendc_cce")
        source = Path(__file__).resolve().parent / "csrc"
        build = Path(self.build_temp).resolve() / "ascendc_cce"
        destination = Path(self.get_ext_fullpath(ext.name)).resolve()
        # The installed torch and torch_npu modules load their shared libraries
        # before registration. Do not embed absolute build-host search paths.
        subprocess.run(
            [
                "cmake", "-S", str(source), "-B", str(build),
                "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_SKIP_RPATH=ON",
                f"-DPython3_EXECUTABLE={sys.executable}", f"-DASC_DIR={home}/lib64/cmake",
            ],
            env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
            check=True,
        )
        subprocess.run(["cmake", "--build", str(build), "--parallel", str(self.parallel or 3)], check=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(build / "libascendc_cce.so", destination)


setup(
    ext_modules=[Extension("ascendc_cce._ops", sources=[])],
    cmdclass={"build_ext": CMakeBuild},
)
