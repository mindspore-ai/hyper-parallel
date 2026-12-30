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
"""Stage optional Ascend C extensions in the native wheel payload."""

import argparse
import shutil
from pathlib import Path

from hyper_parallel.ops.ascendc.philox.api import PHILOX
from .builder import build


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", type=Path)
    args = parser.parse_args()
    for spec in (PHILOX,):
        library = build(spec)
        target = args.payload / "ops" / "ascendc" / spec.root.name / "lib"
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(library, target)
        shutil.copy2(library.with_suffix(".json"), target)


if __name__ == "__main__":
    _main()
