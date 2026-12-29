#!/usr/bin/env python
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
"""Isolated torchrun entry with TaskD's deployment-time import and no custom Agent."""

import json
import os
from pathlib import Path
import sys

from taskd.python.adaptor import patch as taskd_patch
from torch.distributed.elastic.agent.server.api import SimpleElasticAgent
from torch.distributed.run import main

from external_static import register


if __name__ == "__main__":
    implementation = SimpleElasticAgent._invoke_run
    if implementation.__module__ != "taskd.python.adaptor.patch.torch_patch":
        raise RuntimeError("TaskD did not replace the launcher Agent's _invoke_run")
    evidence_path = os.environ.get("HP_STANDARD_LAUNCHER_EVIDENCE")
    if evidence_path:
        evidence = {
            "pid": os.getpid(),
            "python": sys.executable,
            "argv": sys.argv,
            "patch_module": taskd_patch.__file__,
            "invoke_run": f"{implementation.__module__}.{implementation.__name__}",
        }
        Path(evidence_path).write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    register()
    main()
