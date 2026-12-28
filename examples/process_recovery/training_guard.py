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
"""Protect B77 before committing either optimizer replica."""
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist

from fault_policy import classify, report


def install(trainer, inject=None) -> None:
    """Report local failures before TTP and collectively veto nonfinite updates."""
    base = trainer.base
    root = Path(os.environ["RUN"])
    rank = int(base.global_rank)
    prepare = base.prepare_optimizer_step
    phase = ["forward_backward"]

    def guarded_prepare(*args, **kwargs):
        phase[0] = "pre_update"
        loss, norm = prepare(*args, **kwargs)
        step = int(base.state.global_step) + 1
        if inject is not None:
            loss = inject(rank, step, loss)
        finite = math.isfinite(float(loss)) and math.isfinite(float(norm))
        if not finite:
            report(root, rank, step, phase[0], "nonfinite", f"loss={loss} grad_norm={norm}")
        flag = torch.tensor([int(not finite)], device=base.device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag.item():
            raise FloatingPointError("B77 global nonfinite veto")
        phase[0] = "update"
        return loss, norm

    def notify(error):
        if str(error) != "B77 global nonfinite veto":
            report(root, rank, int(base.state.global_step) + 1, phase[0], classify(error), str(error))

    begin = trainer.on_step_begin

    def reset(*args, **kwargs):
        phase[0] = "forward_backward"
        return begin(*args, **kwargs)

    trainer.on_step_begin = reset
    base.prepare_optimizer_step = guarded_prepare
    base.recovery.failure_observer = notify
