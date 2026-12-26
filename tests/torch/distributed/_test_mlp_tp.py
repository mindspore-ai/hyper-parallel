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
"""Real SiTU TP/SP forward and backward parity with the unsharded model."""

from __future__ import annotations

import os
from datetime import timedelta
from itertools import product
from types import SimpleNamespace

import torch
import torch.distributed as dist

from hyper_parallel.components.modules import MLP
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.apply import apply_sharding_plan
from hyper_parallel.distributed.mesh import MeshContext


def _local(tensor: torch.Tensor) -> torch.Tensor:
    """Return the local tensor backing a distributed value."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _token_shard(tensor: torch.Tensor, mesh: MeshContext) -> torch.Tensor:
    """Select the local sequence slice when sequence parallelism is enabled."""
    if mesh.sequence_parallel:
        tensor = tensor.chunk(mesh.tp_size, dim=1)[mesh.device_mesh["tp"].get_local_rank()]
    return tensor


def _loss_gradient(full: torch.Tensor, mesh: MeshContext) -> torch.Tensor:
    """Count each global output once, including when non-SP outputs are replicated."""
    if mesh.sequence_parallel:
        return _token_shard(full, mesh)
    rank = mesh.device_mesh["tp"].get_local_rank()
    gradient = torch.zeros_like(full)
    gradient.chunk(mesh.tp_size, dim=1)[rank].copy_(full.chunk(mesh.tp_size, dim=1)[rank])
    return gradient


def _check_gradients(model, reference, layout, inputs, full_inputs, mesh, tolerance, case):
    """Compare sharded gradients after summing contributions of replicated leaves."""
    input_gradient = inputs.grad.float().clone()
    if not mesh.sequence_parallel:
        dist.all_reduce(input_gradient, group=mesh.device_mesh["tp"].get_group())
    torch.testing.assert_close(input_gradient, _token_shard(full_inputs.grad, mesh).float(),
                               **tolerance, msg=lambda message: f"{case} input gradient: {message}")
    for name, parameter in model.named_parameters():
        gradient = _local(parameter.grad).float().clone()
        expected = reference.get_parameter(name).grad.float()
        # Replicated parameters retain per-rank contributions until gradient synchronization.
        # Aggregate those contributions without changing the model's stored gradients.
        placement = layout.params[name].get("tp", Replicate())
        if isinstance(placement, Shard):
            expected = expected.chunk(mesh.tp_size, dim=placement.dim)[mesh.device_mesh["tp"].get_local_rank()]
        else:
            dist.all_reduce(gradient, group=mesh.device_mesh["tp"].get_group())
        torch.testing.assert_close(gradient, expected, **tolerance,
                                   msg=lambda message, name=name: f"{case} {name} gradient: {message}")


def _check_case(mesh, device, state_layout, bias, dtype, validate_mode):
    """Compare one distributed SiTU configuration with its unsharded reference."""
    case = (state_layout, bias, dtype, validate_mode, mesh.sequence_parallel, mesh.cp_size)
    config = SimpleNamespace(hidden_size=8, intermediate_size=12, hidden_act="situ", mlp_bias=bias,
                             activation_situ_beta=1.5, activation_situ_linear_beta=0.7 if bias else None,
                             mlp_state_layout=state_layout)
    torch.manual_seed(42)
    reference = MLP(config=config).to(device=device, dtype=dtype)
    model = MLP(config=config,
                context={"tp_size": mesh.tp_size, "cp_size": mesh.cp_size}).to(device=device, dtype=dtype)
    model.load_state_dict(reference.state_dict())
    plan = ShardingPlanner().plan(model, mesh.device_mesh, tp_size=mesh.tp_size, cp_size=mesh.cp_size,
                                  sequence_parallel=mesh.sequence_parallel)
    layout = plan.modules[""]
    model, _ = apply_sharding_plan(model, plan, mesh, validate_mode=validate_mode)
    full_inputs = torch.linspace(-1.2, 1.1, 256).reshape(2, 16, 8).to(device=device, dtype=dtype).requires_grad_()
    inputs = _token_shard(full_inputs.detach(), mesh).clone().requires_grad_()
    upstream = torch.linspace(-0.8, 1.3, 256).reshape(2, 16, 8).to(device=device, dtype=dtype)
    expected = reference(full_inputs)
    # Exercise both supported input aliases through the real boundary wrappers.
    actual = model(x=inputs) if validate_mode else model(hidden_states=inputs)
    tolerance = {"rtol": 4e-2, "atol": 5e-3} if dtype == torch.bfloat16 else {"rtol": 3e-4, "atol": 5e-5}
    torch.testing.assert_close(_local(actual), _token_shard(expected, mesh), **tolerance,
                               msg=lambda message: f"{case} output: {message}")
    _local(actual).backward(_loss_gradient(upstream, mesh))
    expected.backward(upstream)
    _check_gradients(model, reference, layout, inputs, full_inputs, mesh, tolerance, case)


def _run() -> None:
    """Run the SiTU parity matrix on two NPUs using HCCL."""
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    try:
        for sequence_parallel in (False, True):
            mesh = MeshContext(tp_size=2, sequence_parallel=sequence_parallel)
            mesh.build_meshs("npu", dist.get_world_size())
            for state_layout, bias, dtype, validate_mode in product(
                ("gate_up_down", "w1_w3_w2"), (False, True),
                (torch.float32, torch.bfloat16), (False, True),
            ):
                _check_case(mesh, device, state_layout, bias, dtype, validate_mode)
    finally:
        dist.destroy_process_group()


def test_mlp_tp_hccl() -> None:
    """Feature: SiTU TP/SP device parity.
    Description: Run both layouts, bias modes, dtypes and boundary modes on two NPUs.
    Expectation: Forward and synchronized backward results match the unsharded model.
    """
    _run()
