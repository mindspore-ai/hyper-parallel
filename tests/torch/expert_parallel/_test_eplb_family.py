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
"""Real EP relocation parity, optimizer-state migration and checkpoint resume."""

from __future__ import annotations

from contextlib import ExitStack
from io import BytesIO
from itertools import product
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import DefaultDeviceType, checkpoint

from hyper_parallel.components.modules import GroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.modules.engram.host_optimizer import HostSparseOptimizerCoordinator
from hyper_parallel.components.optim import Sinkhorn as SinkhornBuilder
from hyper_parallel.components.optim.mixed_precision_optimizer import Float16OptimizerWithFloat16Params
from hyper_parallel.core.activation_memory import checkpoint as hyper_checkpoint
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.distributed.expert_parallel.ep_context import EPContext
from hyper_parallel.distributed.expert_parallel.eplb_context import EPLBContext
from hyper_parallel.trainer.callbacks.expert_migrate_callback import (
    ExpertMigrateCallback, _optimizer_leaves, _parameter_state,
)
from tests.common.grouped_experts_family import (
    cpu_grouped_matmul, cpu_swiglu, cpu_token_permute, cpu_token_unpermute,
)


def _logical_rows(tensor, context=None):
    """Gather full physical storage and expose rows in canonical logical order."""
    rows = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(rows, tensor.contiguous())
    result = torch.cat(rows)
    return result if context is None else result[context.expert_mapping]


def _optimizer_rows(member, optimizer):
    """Expose model/main/state rows in the same order for ordinary EP and relocation."""
    leaves, main_params = _optimizer_leaves(optimizer)
    states = [_parameter_state(parameter, leaves, main_params) for parameter in member.parameters()]
    return [row for rows, _ in states for row in rows], tuple(metadata for _, metadata in states)


def _compare_parameters(ordinary, balanced, optimizers, tolerance, gradients=False):
    """Compare canonical weights/gradients and each optimizer's row-shaped state."""
    if gradients:
        for actual, expected in zip(balanced.parameters(), ordinary.parameters()):
            torch.testing.assert_close(_logical_rows(actual.grad, balanced.ep_context),
                                       _logical_rows(expected.grad), **tolerance)
        return
    actual_rows, actual_meta = _optimizer_rows(balanced, optimizers[1])
    expected_rows, expected_meta = _optimizer_rows(ordinary, optimizers[0])
    assert actual_meta == expected_meta
    for actual, expected in zip(actual_rows, expected_rows):
        torch.testing.assert_close(_logical_rows(actual, balanced.ep_context), _logical_rows(expected), **tolerance)


def _build_member(config, mesh, device, dtype, relocate, kind):
    """Materialize an EP shard with deterministic logical weights and an actual optimizer."""
    size, rank = mesh.size(), mesh.get_local_rank()
    member = GroupedExperts(config=config, context={"ep_size": size}, enable_expert_relocation=relocate,
                            expert_relocation_initial_iteration=1, expert_relocation_freq=2).to(device, dtype)
    generator = torch.Generator().manual_seed(31)
    gate = torch.randn(size * 2, 128, 32, generator=generator)
    down = torch.randn(size * 2, 32, 64, generator=generator)
    member.gate_up_proj = nn.Parameter(gate[rank * 2:rank * 2 + 2].to(device=device, dtype=dtype) * .02)
    member.down_proj = nn.Parameter(down[rank * 2:rank * 2 + 2].to(device=device, dtype=dtype) * .02)
    context_type = EPLBContext if relocate else EPContext
    context = context_type(mesh, **member.parallel_module_spec().options)
    member.bind_parallel(SimpleNamespace(mesh_binding=None, ep_context=context))
    optimizer_type = torch.optim.AdamW if kind == "adamw" else Muon
    optimizer = optimizer_type(member.parameters(), lr=.001)
    if kind == "sinkhorn_host":
        model = nn.Module()
        model.experts = member
        model.lm_head = nn.Linear(32, 64, bias=False, device=device, dtype=dtype)
        model.embed = nn.Embedding(8, 32, sparse=True)
        chain = SinkhornBuilder({}, {"lr": .001}, {}, model,
                                excluded_param_ids=[id(model.embed.weight)]).get_optimizer()
        dense = Float16OptimizerWithFloat16Params(chain, model)
        optimizer = HostSparseOptimizerCoordinator(dense, torch.optim.SparseAdam(model.embed.parameters()), {})
    if kind == "muon_fp32_main":
        optimizer = Float16OptimizerWithFloat16Params(ChainedOptimizer(member, {"muon": optimizer}), member)
    return member, optimizer


def _checkpoint_roundtrip(balanced, optimizer, callback, config, mesh, device, dtype, kind):
    """Save canonical storage and resume in a fresh member, including logical history/cadence."""
    callback.restore_expert_placement()
    payload = BytesIO()
    torch.save({"model": balanced.state_dict(), "optimizer": optimizer.state_dict(),
                "relocation": callback.state_dict()}, payload)
    payload.seek(0)
    saved = torch.load(payload, weights_only=True)
    resumed, resumed_optimizer = _build_member(config, mesh, device, dtype, True, kind)
    resumed.load_state_dict(saved["model"])
    resumed_optimizer.load_state_dict(saved["optimizer"])
    resumed_callback = ExpertMigrateCallback(resumed, resumed_optimizer)
    resumed_callback.load_state_dict(saved["relocation"])
    assert resumed_callback.last_step == 2
    assert resumed.ep_context.expert_load_history_cnt == balanced.ep_context.expert_load_history_cnt
    torch.testing.assert_close(resumed.ep_context.expert_load_history, balanced.ep_context.expert_load_history)
    return resumed, resumed_optimizer, resumed_callback


def _forward(member, hidden, ids, weights, replay):
    """Select complete recomputation for scopes containing EP collectives."""
    if replay is None:
        return member(hidden, ids, weights)
    if replay is True:
        return checkpoint(member, hidden, ids, weights, use_reentrant=True)
    return hyper_checkpoint(member, hidden, ids, weights, early_stop=replay != "full")


def _case(device: torch.device, mode: str, replay: bool | str | None, kind: str) -> None:
    """Train through changing hotspots, live microbatches, recomputation and checkpoint resume."""
    rank, size = dist.get_rank(), dist.get_world_size()
    low_precision = device.type == "npu" or kind in ("muon_fp32_main", "sinkhorn_host")
    dtype = torch.bfloat16 if low_precision else torch.float32
    config = GroupedExpertsConfig(size * 2, 32, 64, num_layers=2, routing_weight_mode=mode)
    mesh = SimpleNamespace(ndim=1, size=lambda: size, get_local_rank=lambda: rank, get_group=lambda: dist.group.WORLD)
    ordinary, ref_optimizer = _build_member(config, mesh, device, dtype, False, kind)
    balanced, optimizer = _build_member(config, mesh, device, dtype, True, kind)
    callback = ExpertMigrateCallback(balanced, optimizer)
    tolerance = {"rtol": .03, "atol": .003} if low_precision else {"rtol": 1e-4, "atol": 1e-6}
    generator = torch.Generator()
    for step in range(1, 5):
        pending = []
        expected_counts = torch.zeros(size * 2, device=device, dtype=torch.int64)
        for microbatch in range(2):
            tokens = 0 if (microbatch == 1 and (rank == 0 or step == 3)) else 5 + rank
            generator.manual_seed(101 + rank + step * 7 + microbatch)
            hidden = torch.randn(tokens, 32, generator=generator).to(device=device, dtype=dtype).requires_grad_()
            weights = torch.randn(tokens, 2, generator=generator).softmax(-1).to(device=device).requires_grad_()
            ref_hidden = hidden.detach().clone().requires_grad_()
            ref_weights = weights.detach().clone().requires_grad_()
            ids = torch.tensor([0, 1], device=device).expand(tokens, 2)
            if step in (2, 3):
                ids = ids + size * 2 - 2
            expected_counts.scatter_add_(0, ids.reshape(-1), torch.ones_like(ids.reshape(-1)))
            actual = _forward(balanced, hidden, ids, weights, replay)
            expected = ordinary(ref_hidden, ids, ref_weights)
            torch.testing.assert_close(actual, expected, **tolerance)
            pending.append((actual, expected, hidden, ref_hidden, weights, ref_weights))
        for actual, expected, hidden, ref_hidden, weights, ref_weights in reversed(pending):
            actual.square().sum().backward()
            expected.square().sum().backward()
            torch.testing.assert_close(hidden.grad, ref_hidden.grad, **tolerance)
            torch.testing.assert_close(weights.grad, ref_weights.grad, **tolerance)
        assert balanced.ep_context.pending_forwards == 0
        torch.testing.assert_close(balanced.ep_context.num_tokens_per_expert, expected_counts)
        optimizers = [ref_optimizer, optimizer]
        _compare_parameters(ordinary, balanced, optimizers, tolerance, gradients=True)
        for current in optimizers:
            if isinstance(current, HostSparseOptimizerCoordinator):
                head = current.dense.model.lm_head.weight
                head.grad = torch.full_like(head, .001)
                current.state = "PREPARED"
            current.step()
            current.zero_grad(set_to_none=True)
        callback.on_step_end(step)
        _compare_parameters(ordinary, balanced, optimizers, tolerance)
        if step == 1:
            assert balanced.ep_context.relocated
        if step == 2:
            balanced, optimizer, callback = _checkpoint_roundtrip(
                balanced, optimizer, callback, config, mesh, device, dtype, kind,
            )
    callback.restore_expert_placement()
    _compare_parameters(ordinary, balanced, [ref_optimizer, optimizer], tolerance)
    dist.barrier()


def _validation_failure(device):
    """Require uniform errors and unchanged storage when only one rank has invalid state."""
    rank, size = dist.get_rank(), dist.get_world_size()
    mesh = SimpleNamespace(ndim=1, size=lambda: size, get_local_rank=lambda: rank, get_group=lambda: dist.group.WORLD)
    member, optimizer = _build_member(GroupedExpertsConfig(size * 2, 32, 64, num_layers=2),
                                      mesh, device, torch.float32, True, "adamw")
    context = member.ep_context
    context.map_experts(torch.arange(size * 2, device=device))
    original = [parameter.detach().clone() for parameter in member.parameters()]
    if rank == 0:
        optimizer.state[member.gate_up_proj]["exp_avg"] = torch.zeros_like(member.gate_up_proj)
    callback = ExpertMigrateCallback(member, optimizer)
    try:
        callback.on_step_end(1)
    except ValueError as failure:
        assert "complete supported optimizer state" in str(failure)
    else:
        raise AssertionError("one-rank invalid state must fail on every rank")
    for parameter, expected in zip(member.parameters(), original):
        torch.testing.assert_close(parameter, expected)
    assert not context.relocated
    context.pending_forwards = int(rank == 0)
    try:
        callback.restore_expert_placement()
    except ValueError as failure:
        assert "finish expert backward" in str(failure)
    else:
        raise AssertionError("one-rank pending backward must fail on every rank")


def test_collective_eplb_family() -> None:
    """Run both routing modes, optimizers and checkpoint variants on actual EP groups."""
    device_type = os.environ.get("HP_EPLB_TEST_DEVICE", "npu")
    DefaultDeviceType.set_device_type(device_type)
    device = torch.device(device_type, int(os.environ["LOCAL_RANK"])) if device_type == "npu" else torch.device("cpu")
    if device_type == "npu":
        torch.npu.set_device(device)
    dist.init_process_group("hccl" if device_type == "npu" else "gloo",
                            init_method=os.environ.get("HP_EPLB_TEST_INIT_METHOD", "env://"),
                            rank=int(os.environ["RANK"]), world_size=int(os.environ["WORLD_SIZE"]))
    try:
        with ExitStack() as stack:
            if device_type == "cpu":
                target = "hyper_parallel.components.modules.moe.grouped_experts.grouped_experts."
                for name, replacement in (("moe_token_permute", cpu_token_permute),
                                          ("moe_token_unpermute", cpu_token_unpermute),
                                          ("grouped_matmul", cpu_grouped_matmul), ("npu_swiglu", cpu_swiglu)):
                    stack.enter_context(patch(target + name, replacement))
            for mode, replay, kind in product(("output", "before_fc2"), (None, False, True, "full"),
                                              ("adamw", "muon", "muon_fp32_main", "sinkhorn_host")):
                _case(device, mode, replay, kind)
            _validation_failure(device)
    finally:
        dist.destroy_process_group()
