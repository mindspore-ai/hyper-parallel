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
"""torchrun PYTHON_EXEC wrapper. Bind this PID before exec of the training interpreter."""

import logging
import os
import subprocess
import sys
from pathlib import Path

# Import only the standalone affinity package. Importing hyper_parallel here
# would load the training framework before the worker's CPU mask exists.
__package__ = __package__ or __name__
__path__ = [str(Path(__file__).resolve().parent)]

from .cpu_affinity_initialization import autonomous, manual_plan, record_launch_plan
from .host_affinity_configuration import affinity_from_env
from .manual_cpu_affinity import load_manual
from .rank_cpu_affinity_planner import plan_worker

_LOG = logging.getLogger(__name__)


def bind_before_exec() -> None:
    """Use taskset only for HP-managed rank budgets, preserving native launcher policies."""
    os.environ.pop("_HP_LAUNCH_AFFINITY", None)
    mode = affinity_from_env(os.environ).cpu_mode
    if not autonomous(mode):
        return
    original = os.sched_getaffinity(0)
    plan = None
    try:
        if mode == "manual":
            plan = manual_plan(load_manual(os.environ))
        else:
            plan = plan_worker(os.environ, mode=mode, phase="launch")
        if not plan.cpus or not plan.cpus <= original:
            raise ValueError("Rank budget exceeds the launch mask")
        mask = ",".join(map(str, sorted(plan.cpus)))
        subprocess.run(["taskset", "-pc", mask, str(os.getpid())], check=True,
                       stdout=subprocess.DEVNULL, timeout=10)
        if os.sched_getaffinity(0) != plan.cpus:
            raise ValueError("taskset did not apply the complete rank budget")
        print(f"HP taskset local_rank={plan.rank} pid={os.getpid()} cpus={mask}", file=sys.stderr)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if os.sched_getaffinity(0) != original:
            os.sched_setaffinity(0, original)
        if mode == "manual" and isinstance(error, ValueError):
            raise
        _LOG.warning("Early CPU placement unavailable, deferring to Trainer: %s", error)
    # A worker missing taskset can still use the agreed plan in Trainer.
    # Never enter a second peer exchange with siblings that already succeeded.
    if plan is not None and mode != "manual":
        record_launch_plan(mode, plan)


if __name__ == "__main__":
    os.environ.pop("PYTHON_EXEC", None)
    bind_before_exec()
    python = os.environ.pop("HP_WORKER_PYTHON", sys.executable)
    os.execvp(python, [python, *sys.argv[1:]])
