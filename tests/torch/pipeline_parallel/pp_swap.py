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
"""Distributed coverage for activation swap under fully sharded GPipe."""

import gc

import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel import PipelineStage, fully_shard, init_device_mesh
from hyper_parallel.core.activation_memory import swap_wrapper
from hyper_parallel.core.activation_memory.swap import SwapManager
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.core.pipeline_parallel.scheduler import ScheduleGPipe
from hyper_parallel.core.tensor_parallel import ColwiseParallel, RowwiseParallel, parallelize_module
from tests.torch.pipeline_parallel.hsdp_overlap import initialize_device


class _MLP(nn.Module):
    """Apply column- and row-parallel projections with a replicated output."""

    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(width, width * 2, bias=False)
        self.down = nn.Linear(width * 2, width, bias=False)

    def forward(self, inputs):
        return self.down(torch.nn.functional.gelu(self.up(inputs)))


class _ScaledMLP(_MLP):
    """Save a detached alias of a frozen parameter alongside swappable activations."""

    def __init__(self, width):
        super().__init__(width)
        self.scale = nn.Parameter(torch.full((width,), 1.125), requires_grad=False)

    def forward(self, inputs):
        return super().forward(inputs) * self.scale.detach()


def _parallelize_mlp(model, mesh):
    """Apply the same TP plan to all MLPs."""
    parallelize_module(model, mesh, {"up": ColwiseParallel(), "down": RowwiseParallel()})


def _snapshot_local_tensors(tensors):
    """Copy local shards to host before the next phase reuses the accelerator."""
    return [to_local_if_dtensor(tensor).detach().cpu().clone() for tensor in tensors]


def _run_activation_phase(mesh, device, batch, enable_swap):
    """Run ZeRO3 GPipe twice and capture local gradients and peak allocated memory."""
    torch.manual_seed(81)
    width = batch.shape[-1]
    model = nn.Sequential(_ScaledMLP(width), _MLP(width), _MLP(width)).to(device)
    for layer in model:
        _parallelize_mlp(layer, mesh["tp"])
    fully_shard(model, mesh=mesh["dp"])
    if enable_swap:
        for index, layer in enumerate(model):
            model[index] = swap_wrapper(layer)
    pp_mesh = mesh["pp"]
    stage = PipelineStage(model, pp_mesh.get_local_rank(), pp_mesh.size(), mesh=pp_mesh, device=device)
    schedule = ScheduleGPipe([stage], micro_batch_num=16, swap=enable_swap)
    if enable_swap:
        assert schedule._swap_keys

    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.SGD(params, lr=1e-5)
    torch.npu.reset_peak_memory_stats()
    outputs = []
    gradients = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        losses = schedule.run(batch) if stage.is_first_stage else schedule.run()
        outputs.append(_snapshot_local_tensors(losses))
        gradients.append(_snapshot_local_tensors(param.grad for param in params))
        optimizer.step()
    torch.npu.synchronize()
    peak = torch.npu.max_memory_allocated()
    assert SwapManager().active_group_count() == 0
    return outputs, gradients, _snapshot_local_tensors(params), peak


def test_gpipe_fully_sharded_activation_swap():
    """Compare swap against a ZeRO3 baseline on PP2 × DP2 × TP2."""
    device = initialize_device()
    mesh = init_device_mesh("npu", (2, 2, 2), mesh_dim_names=("pp", "dp", "tp"))
    generator = torch.Generator().manual_seed(19 + mesh["dp"].get_local_rank())
    batch = torch.randn(16384, 128, generator=generator).to(device)
    baseline_outputs, baseline_grads, baseline_params, baseline_peak = _run_activation_phase(
        mesh, device, batch, enable_swap=False,
    )
    gc.collect()
    torch.npu.empty_cache()
    swap_outputs, swap_grads, swap_params, swap_peak = _run_activation_phase(
        mesh, device, batch, enable_swap=True,
    )

    torch.testing.assert_close(swap_outputs, baseline_outputs)
    torch.testing.assert_close(swap_grads, baseline_grads)
    torch.testing.assert_close(swap_params, baseline_params)
    print(f"rank {dist.get_rank()} activation swap peak: {baseline_peak} -> {swap_peak} bytes", flush=True)
    assert swap_peak < baseline_peak
