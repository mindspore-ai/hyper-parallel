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
"""Check both DCP save modes and fresh Swap Muon load targets on NPU."""
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
import torch_npu

from hyper_parallel.components.checkpoint.dcp_checkpointer import DistributedCheckpointer
from hyper_parallel.core.optimizer import SwapOptimizerConfig, swap_optimizer
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer


def build(initialized: bool) -> tuple:
    """Use known moments so stale, missing or aliased checkpoint state is visible."""
    model = torch.nn.Linear(32, 32, bias=False, device="npu")
    model.weight.detach().fill_(2 if initialized else 0)
    optimizer = Muon(model.parameters(), lr=0.01)
    if initialized:
        optimizer.state[model.weight]["momentum_buffer"] = torch.full_like(model.weight, 7)
        optimizer.param_groups[0]["step"] = 3
    leaf = swap_optimizer(optimizer, SwapOptimizerConfig(swap_times=2, min_numel=1, packed_swap=not initialized))
    return model, leaf, ChainedOptimizer(model, {"muon": leaf}, flatten=True)


def run(root: Path, asynchronous: bool) -> None:
    """Persist one generation and check it after modifying the original storage."""
    model, leaf, chain = build(True)
    io = DistributedCheckpointer()
    path = str(root / ("async" if asynchronous else "sync") / "step_3")
    with chain.checkpoint_state_dict_scope():
        payload = {"model": model.state_dict(), "optimizer": chain.state_dict(),
                   "extra_state": {"global_step": 3, "cursor": dist.get_rank() + 100}}
        io.save(path, payload, global_step=3, save_async=asynchronous)
    model.weight.detach().zero_()
    for slot in leaf.adapter.all_slots():
        if slot.cpu_tensor is not None:
            slot.cpu_tensor.zero_()
    io.maybe_wait_for_async_save()
    fresh, target, restored = build(False)
    with target.host_momentum_targets():
        state = {"model": fresh.state_dict(), "optimizer": restored.state_dict()}
    assert not target.state
    destination = state["optimizer"]["state.weight.momentum_buffer"]
    assert destination.is_pinned()
    loaded = io.load(path, state, extra_state_skeleton={"cursor": 0})
    fresh.load_state_dict(loaded["model"])
    restored.load_state_dict(loaded["optimizer"])
    torch.testing.assert_close(fresh.weight, torch.full_like(fresh.weight, 2), rtol=0, atol=0)
    assert target.runtime._host_buffers[torch.float32].data_ptr() == destination.data_ptr()
    values = restored.state_dict()
    moments = [v for key, v in values.items() if key.endswith(".momentum_buffer")]
    assert len(moments) == 1, tuple(values)
    assert target.param_groups[0]["step"] == 3, target.param_groups[0]["step"]
    torch.testing.assert_close(moments[0], torch.full_like(moments[0], 7), rtol=0, atol=0)
    assert loaded["extra_state"]["cursor"] == dist.get_rank() + 100
    print("PASS", dist.get_rank(), "async" if asynchronous else "sync", flush=True)


if __name__ == "__main__":
    torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        for mode in (False, True):
            run(Path(sys.argv[1]), mode)
    finally:
        dist.destroy_process_group()
