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
"""Eight-rank activation transfer, FSDP view and optimizer regression."""

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from hyper_parallel.auto_parallel.auto_offload.api.config import AutoOffloadConfig
from hyper_parallel.auto_parallel.auto_offload.compilation import joint
from hyper_parallel.auto_parallel.auto_offload.compilation.transfers import (
    GRAPH_OFFLOAD, GRAPH_PREFETCH, GRAPH_RELEASE_HOST, GRAPH_RETIRE, GRAPH_WAIT,
)
from hyper_parallel.compile import GraphCompiler, PassConfig
from tests.torch.compile._test_ragged_graph_ep import _install_reference_sync


_LIBRARY = torch.library.Library("joint_regression", "DEF")
_LIBRARY.define("view_like(Tensor(a) weight, Tensor shape_source) -> Tensor(a)")


@torch.library.impl(_LIBRARY, "view_like", "CompositeExplicitAutograd")
def _view_like(weight, shape_source):
    return weight.view(shape_source.shape)


class _ViewLike(torch.autograd.Function):
    """Identity with a view whose shape depends on another sharded parameter."""

    @staticmethod
    def forward(ctx: Any, weight: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
        """Keep both parameter inputs in the traced view."""
        return torch.ops.joint_regression.view_like.default(weight, other)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple:
        """Both parameters have identical shape."""
        return grad, None


class _Penalty(torch.autograd.Function):
    """A unit-seeded quadratic loss returns the saved weight itself as gradient."""

    @staticmethod
    def forward(ctx: Any, weight: torch.Tensor) -> torch.Tensor:
        """Save a view across the forward reshard."""
        ctx.save_for_backward(weight.view(-1))
        return weight.float().square().sum() * 0.5

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:
        """The scalar loss is always differentiated with seed one."""
        return ctx.saved_tensors[0]


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.full((256,), 0.75))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Keep two consumers of a shared activation storage."""
        value = x * self.scale
        return value.square() + value.t().square().t() * 0.25


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.gradient_checkpointing = False
        self.layers = nn.ModuleList([_Block() for _ in range(3)])
        self.weight = nn.Parameter(torch.full((256,), 0.75))
        self.bias = nn.Parameter(torch.full((256,), 0.25))
        self.penalty = nn.Parameter(torch.full((256,), 0.0625))
        self.unused = nn.Parameter(torch.ones(256))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Cross the block boundaries before consuming shared weight views."""
        for layer in self.layers:
            x = layer(x)
        weight = _ViewLike.apply(self.weight, self.bias)
        return x * weight + x.square() * weight.view(1, -1) + self.bias


def _loss(model, x, target):
    out = model(x)
    mse = (out.float() - target).square().mean()
    return mse + _Penalty.apply(model.penalty), {"mse": mse.detach()}


class _Observe(TorchDispatchMode):
    """Record real launches and compare every restored activation after its wait."""

    def __init__(self):
        super().__init__()
        self.events = []
        self.hosts = {}
        self.restored = {}
        self.payload = 0
        self.transfers = []
        self.launches = {}
        self.waits = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if str(func).startswith("_c10d_functional."):
            if "wait_tensor" in str(func):
                self.waits.append((self.launches.pop(args[0].untyped_storage()), len(self.events)))
            else:
                self.launches[result.untyped_storage()] = len(self.events)
            self.events.append((str(func), tuple(args[0].shape), str(args[0].dtype)))
        if func in (GRAPH_OFFLOAD, GRAPH_RETIRE, GRAPH_PREFETCH, GRAPH_RELEASE_HOST, GRAPH_WAIT):
            self.transfers.append(func)
        if func == GRAPH_OFFLOAD:
            assert result.is_pinned()
            self.hosts[result.data_ptr()] = args[0].clone()
            self.payload += args[0].nbytes
        elif func == GRAPH_PREFETCH:
            self.restored[result.data_ptr()] = self.hosts.pop(args[0].data_ptr())
        elif func == GRAPH_WAIT:
            torch.testing.assert_close(args[0], self.restored.pop(args[0].data_ptr()), rtol=0, atol=0)
        return result


@pytest.fixture(scope="module", autouse=True)
def _world():
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    assert dist.get_world_size() == 8
    yield
    dist.destroy_process_group()


def _record(message):
    print(message, flush=True)
    if directory := os.environ.get("JOINT_OBSERVATIONS"):
        with (Path(directory) / str(dist.get_rank())).open("a", encoding="utf-8") as output:
            print(message, file=output)


def _check_models(models, gradients, dtype):
    tol = (1e-5, 1e-6) if dtype == torch.float32 else (1e-2, 1e-3)
    for entries in zip(*(model.named_parameters() for model in models)):
        name = entries[0][0]
        ref, baseline, actual = [p.grad if gradients else p.detach() for _, p in entries]
        if ref is None:
            assert actual is None and baseline is None
            continue
        expected = ref.chunk(8, dim=0)[dist.get_rank()] if actual.shape != ref.shape else ref
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0, msg=lambda msg: f"{name}: {msg}")
        torch.testing.assert_close(actual, expected, rtol=tol[0], atol=tol[1], msg=lambda msg: f"{name}: {msg}")


def _communication_order(compiler):
    """Identify the launch, intervening work and first consumer of every wait."""
    nodes = list(compiler.joint_graph.graph_module.graph.nodes)
    position = {node: i for i, node in enumerate(nodes)}
    order = []
    for wait in nodes:
        if "wait_tensor" not in str(wait.target):
            continue
        launch = wait.args[0]
        assert position[launch] < position[wait]
        work = tuple(str(n.target) for n in nodes[position[launch] + 1:position[wait]]
                     if n.target != joint.check_transfers and "auto_offload" not in str(n.target))
        first = min(wait.users, key=position.get, default=None)
        if first is not None:
            assert position[wait] < position[first]
        order.append((launch.meta.get("param_name"), str(launch.target), work,
                      str(first.target) if first is not None else None))
    return order


def _check_graph(compiler, mode):
    graph = compiler.joint_graph.graph_module.graph
    graph.lint()
    nodes = list(graph.nodes)
    copies = [n for n in nodes if n.target == GRAPH_OFFLOAD]
    assert copies and all(n.args[0].target in (torch.ops.aten.mul.Tensor, torch.ops.aten.add.Tensor,
                                              torch.ops.aten.pow.Tensor_Scalar, torch.ops.aten.sub.Tensor)
                          for n in copies)
    for host in copies:
        restore = next(n for n in host.users if n.target == GRAPH_PREFETCH)
        retire = next(n for n in host.users if n.target == GRAPH_RETIRE)
        wait = next(n for n in restore.users if n.target == GRAPH_WAIT)
        readers = [n for n in restore.users if n.target not in (GRAPH_WAIT, GRAPH_RELEASE_HOST)]
        assert readers and nodes.index(host) < nodes.index(retire) < nodes.index(restore) < nodes.index(wait)
        assert all(nodes.index(wait) < nodes.index(reader) for reader in readers)
        pending = [host.args[0]]
        while pending:
            for user in pending.pop().users:
                assert nodes.index(user) <= nodes.index(host)
                if user.target in (torch.ops.aten.t.default, torch.ops.aten.view.default, torch.ops.aten.detach.default):
                    pending.append(user)
    for op in (GRAPH_PREFETCH, GRAPH_RELEASE_HOST, GRAPH_RETIRE, GRAPH_WAIT):
        assert sum(n.target == op for n in nodes) == len(copies)
    assert any(n.meta.get("ac_recomputed") for n in nodes) == (mode == "full")
    view = next(n for n in nodes if n.target == torch.ops.joint_regression.view_like.default
                and n.meta.get("autograd_backward"))
    assert [arg.args[0].meta.get("param_name") for arg in view.args] == ["weight", "bias"]
    for arg in view.args:
        assert "wait_tensor" in str(arg.target)
        assert arg.args[0].meta["comm_type"] == "fsdp_all_gather_backward"
        assert nodes.index(arg) < nodes.index(view)
    for free in nodes:
        if free.meta.get("comm_type") not in ("fsdp_reshard_free", "fsdp_reshard_free_backward"):
            continue
        pending = [free.args[0]]
        while pending:
            reader = pending.pop()
            for user in reader.users:
                if user is free:
                    continue
                assert nodes.index(user) < nodes.index(free)
                if user.target in (torch.ops.joint_regression.view_like.default, torch.ops.aten.view.default):
                    pending.append(user)
    comm = [(n.meta["comm_type"], n.meta.get("param_name")) for n in nodes if "comm_type" in n.meta]
    assert ("fsdp_all_gather_backward", "weight") in comm
    assert ("fsdp_reshard_free", "weight") in comm
    assert ("fsdp_reduce_scatter", "penalty") in comm
    frees = [i for i, n in enumerate(nodes) if n.meta.get("param_name") == "weight"
             and "free" in str(n.meta.get("comm_type"))]
    _record(f"rank={dist.get_rank()} graph={id(graph)} view_like={nodes.index(view)} "
            f"weight_bias_waits={[nodes.index(arg) for arg in view.args]} "
            f"weight_frees={frees}")
    _record(f"rank={dist.get_rank()} graph={id(graph)} communication={comm}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["off", "full"])
def test_joint_auto_offload(dtype: torch.dtype, mode: str) -> None:
    """Train a fixed model across one single and two double microbatch windows."""
    _train(dtype, mode, mixed=False)


def test_mixed_admission() -> None:
    """Keep empty ranks in the same communication protocol as copying ranks."""
    _train(torch.float32, "off", mixed=True)


def _train(dtype, mode, mixed):
    active = not mixed or dist.get_rank() % 2 == 0
    budget = (128 if active else 1) if mixed else 32
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    eager = _Model().to(device=device, dtype=dtype)
    models = [eager, deepcopy(eager), deepcopy(eager)]
    _install_reference_sync(eager, None)
    compilers = []
    x = torch.full((2304, 256), 0.75, device=device, dtype=dtype)
    target = torch.zeros_like(x, dtype=torch.float32)
    for model, enable in zip(models[1:], (False, True)):
        config = PassConfig(fsdp_enabled=True, enable_overlap=False, fsdp_allgather_prefetch=False,
                            fsdp_overlap_grad_reduce=False, ac_mode=mode,
                            auto_offload=AutoOffloadConfig(enable=enable, max_resident_activation_mb=1,
                                                          max_offload_activation_mb=budget))
        compiler = GraphCompiler(model, _loss, config, device=device)
        compiler.compile(x=x, target=target)
        compilers.append(compiler)
    if active:
        _check_graph(compilers[1], mode)
    nodes = list(compilers[1].joint_graph.graph_module.graph.nodes)
    transfers = (GRAPH_OFFLOAD, GRAPH_RETIRE, GRAPH_PREFETCH, GRAPH_RELEASE_HOST, GRAPH_WAIT)
    counts = [sum(n.target == op for n in nodes) for op in transfers]
    assert len(set(counts)) == 1 and bool(counts[0]) == active
    guards = [i for i, n in enumerate(nodes) if n.target == joint.check_transfers]
    assert guards and compilers[1].joint_graph.auto_offload_plan.consensus is not None
    _record(f"rank={dist.get_rank()} mixed={mixed} budget_mb={budget} graph={id(compilers[1].joint_graph)} "
            f"offload_retire_prefetch_release_wait={counts} guards={guards}")
    order = _communication_order(compilers[1])
    assert order == _communication_order(compilers[0])
    assert len(order) == (21 if mode == "full" else 20)
    _record(f"rank={dist.get_rank()} launch_work_consumer={order}")
    graphs = [compiler.joint_graph for compiler in compilers]
    optimizers = [torch.optim.SGD(model.parameters(), lr=0.125) for model in models]
    peak = None
    for step, count in enumerate((1, 2, 2)):
        previous = models[-1].penalty.detach().clone()
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
            assert all(p.grad is None for group in optimizer.param_groups for p in group["params"])
        for micro in range(count):
            x.fill_(0.75 + (step * 2 + micro + dist.get_rank()) / 128)
            target.fill_((step + micro) / 16)
            expected, details = _loss(eager, x, target)
            expected.backward()
            observations = []
            results = []
            for compiler, graph in zip(compilers, graphs):
                with _Observe() as observer:
                    loss, metrics = compiler.forward_backward(x=x, target=target)
                observations.append(observer)
                results.append((loss, metrics))
                assert compiler.joint_graph is graph
                torch.testing.assert_close(loss, expected.detach(), rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(metrics["mse"], details["mse"], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
            assert observations[0].events == observations[1].events
            assert observations[0].waits == observer.waits and len(observer.waits) == len(order)
            assert not any(item.launches for item in observations)
            # FSDP reduces the zero placeholder for the unused parameter too.
            assert sum("reduce_scatter" in e[0] for e in observer.events) == 7
            assert sum("all_gather" in e[0] for e in observer.events) == (14 if mode == "full" else 13)
            assert sum("wait_tensor" in e[0] for e in observer.events) == (21 if mode == "full" else 20)
            assert not observer.hosts and not observer.restored
            stats = compiler.auto_offload_stats
            assert stats["selected"] == stats["d2h"] == stats["h2d"] == counts[0]
            assert [observer.transfers.count(op) for op in transfers] == counts
            assert stats["planned_bytes"] == stats["d2h_bytes"] == stats["h2d_bytes"] == observer.payload
            assert bool(observer.payload) == active
            assert stats["in_flight"] == 0
            assert bool(stats["host_peak"]) == active and stats["host_peak"] <= budget << 20
            if peak is None:
                peak = stats["host_peak"]
            assert stats["host_peak"] == peak
            _check_models(models, True, dtype)
            norm = torch.linalg.vector_norm(torch.stack([p.grad.float().norm() for p in models[-1].parameters()
                                                          if p.grad is not None]))
            global_square = norm.square()
            dist.all_reduce(global_square)
            missing = [name for name, param in models[-1].named_parameters() if param.grad is None]
            assert missing == ["unused"]
            _record(f"rank={dist.get_rank()} mixed={mixed} graph={id(graph)} device={device} "
                    f"dtype={dtype} ac={mode} step={step} micro={micro} "
                    f"x={x[0, 0].item()} target={target[0, 0].item()} loss={loss.item()} stats={stats} "
                    f"grad_norm={global_square.sqrt().item()} missing={missing} mse={metrics['mse'].item()}")
            _record(f"rank={dist.get_rank()} step={step} micro={micro} waits={observer.waits} events={observer.events}")
        for optimizer in optimizers:
            optimizer.step()
        _check_models(models, False, dtype)
        assert not torch.equal(previous, models[-1].penalty)
        _record(f"rank={dist.get_rank()} update={step} penalty={models[-1].penalty.norm().item()}")
    if mixed:
        _mixed_failure(compilers[1], x, target, observer.events, active)
        _restart(x, target, observer.events)
    for compiler in compilers:
        compiler.close()
    if mixed:
        assert joint._allocated(device) == 0 and not joint._BUSY
        _record(f"rank={dist.get_rank()} mixed released={joint._allocated(device)} busy={len(joint._BUSY)}")


def test_empty_plan_shared_pool() -> None:
    """Measure the same pinned pool from graphs requiring different bucket sizes."""
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))

    def build():
        config = PassConfig(fsdp_enabled=False, enable_overlap=False, fsdp_allgather_prefetch=False,
                            fsdp_overlap_grad_reduce=False,
                            auto_offload=AutoOffloadConfig(enable=True, max_resident_activation_mb=1,
                                                          max_offload_activation_mb=8))
        return GraphCompiler(_Model().to(device), _loss, config, device=device)

    owner, other = build(), build()
    try:
        x = torch.full((1152, 256), 0.25, device=device)
        owner.compile(x=x, target=torch.zeros_like(x))
        with _Observe() as copies:
            owner.forward_backward(x=x, target=torch.zeros_like(x))
        occupied = owner.auto_offload_stats
        assert occupied["host_peak"] == 8 << 20
        assert occupied["d2h"] == occupied["h2d"] == 4
        assert copies.payload == 4 * x.nbytes and not copies.hosts and not copies.restored

        x = torch.full((2304, 256), 0.25, device=device)
        target = torch.zeros_like(x)
        other.compile(x=x, target=target)
        graph = other.joint_graph
        with _Observe() as copies:
            before = other.forward_backward(x=x, target=target)
        snapshot = other.auto_offload_stats
        assert copies.payload == 0
        assert snapshot["host_peak"] == occupied["host_peak"]
        for key in ("selected", "planned_bytes", "d2h", "h2d", "d2h_bytes", "h2d_bytes", "in_flight"):
            assert snapshot[key] == 0

        owner.close()
        after = other.forward_backward(x=x, target=target)
        assert other.joint_graph is graph
        torch.testing.assert_close(after, before, rtol=0, atol=0)
        assert set(other.auto_offload_stats.values()) == {0}
        _record(f"rank={dist.get_rank()} shared_pool owner={occupied} empty={snapshot} "
                f"after_close={other.auto_offload_stats} loss={after[0].item()}")
    finally:
        owner.close()
        other.close()


def test_protected() -> None:
    """A write through a view and a metric alias leave no offloadable owner."""
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    model = _Block().to(device)
    reference = deepcopy(model)

    def loss(module, x):
        value = x * module.scale
        value.view(-1).add_(1)
        metric = value.square()
        return metric.square().mean(), {"saved": metric.detach()}

    config = PassConfig(fsdp_enabled=False, enable_overlap=False, fsdp_allgather_prefetch=False,
                        fsdp_overlap_grad_reduce=False,
                        auto_offload=AutoOffloadConfig(enable=True, max_resident_activation_mb=1))
    compiler = GraphCompiler(model, loss, config, device=device)
    x = torch.full((2304, 256), 0.25, device=device)
    expected, details = loss(reference, x)
    expected.backward()
    actual, metrics = compiler.forward_backward(x=x)
    torch.testing.assert_close(actual, expected.detach(), rtol=0, atol=0)
    torch.testing.assert_close(metrics, details, rtol=0, atol=0)
    torch.testing.assert_close(model.scale.grad, reference.scale.grad, rtol=0, atol=0)
    assert set(compiler.auto_offload_stats.values()) == {0}
    assert not any(n.target == GRAPH_OFFLOAD for n in compiler.joint_graph.graph_module.graph.nodes)
    _record(f"rank={dist.get_rank()} protected loss={actual.item()} stats={compiler.auto_offload_stats}")
    compiler.close()


class _Interrupt(TorchDispatchMode):
    """Inject one rank-local failure after a real copy submission."""

    def __init__(self):
        super().__init__()
        self.launches = 0
        self.sequence = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if str(func).startswith("_c10d_functional.") and "wait_tensor" not in str(func):
            self.launches += 1
            self.sequence.append(str(func))
        if func == GRAPH_OFFLOAD and dist.get_rank() == 0:
            raise RuntimeError("injected offload interruption")
        return result


def test_interrupted() -> None:
    """All peers must stop before the collective following an interrupted transfer."""
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    config = PassConfig(fsdp_enabled=True, enable_overlap=False, fsdp_allgather_prefetch=False,
                        fsdp_overlap_grad_reduce=False,
                        auto_offload=AutoOffloadConfig(enable=True, max_resident_activation_mb=1))
    compiler = GraphCompiler(_Model().to(device), _loss, config, device=device)
    x = torch.full((2304, 256), 0.75, device=device)
    target = torch.zeros_like(x)
    compiler.compile(x=x, target=target)
    nodes = list(compiler.joint_graph.graph_module.graph.nodes)
    first = next(i for i, node in enumerate(nodes) if node.target == GRAPH_OFFLOAD)
    launches = [i for i, node in enumerate(nodes) if str(node.target).startswith("_c10d_functional.")
                and "wait_tensor" not in str(node.target)]
    assert max(launches) > first
    message = "injected offload interruption" if dist.get_rank() == 0 else r"failed on ranks \[0\]"
    with pytest.raises(RuntimeError, match=message), _Interrupt() as observer:
        compiler.forward_backward(x=x, target=target)
    assert observer.launches == sum(i < first for i in launches)
    stats = compiler.auto_offload_stats
    assert stats["in_flight"] == 0 and stats["d2h"] > 0
    assert all(p.grad is None for p in compiler.model.parameters())
    _record(f"rank={dist.get_rank()} interrupted launches={observer.launches} drained={stats}")
    compiler.close()


def _mixed_failure(compiler, x, target, events, active):
    """Use the first post-copy boundary to check the exact launch prefix on every rank."""
    compiler.model.zero_grad(set_to_none=True)
    before = deepcopy(compiler.model.state_dict())
    nodes = list(compiler.joint_graph.graph_module.graph.nodes)
    guards = [i for i, n in enumerate(nodes) if n.target == joint.check_transfers]
    launches = [i for i, n in enumerate(nodes) if str(n.target).startswith("_c10d_functional.")
                and "wait_tensor" not in str(n.target)]
    if active:
        first = next(i for i, n in enumerate(nodes) if n.target == GRAPH_OFFLOAD)
        boundary = next(i for i in guards if i > first)
    else:
        boundary = guards[1]
    expected = sum(i < boundary for i in launches)
    normal = [name for name, *_ in events if "wait_tensor" not in name]
    assert len(normal) == len(launches) > expected
    assert launches[expected] == boundary + 1
    message = "injected offload interruption" if dist.get_rank() == 0 else r"failed on ranks \[0\]"
    with pytest.raises(RuntimeError, match=message), _Interrupt() as trace:
        compiler.forward_backward(x=x, target=target)
    assert trace.sequence == normal[:expected]
    plan = compiler.joint_graph.auto_offload_plan
    assert not plan.slots and plan not in joint._PLANS
    assert not joint._BUSY and joint._allocated(x.device) == 0
    stats = compiler.auto_offload_stats
    assert bool(stats["d2h"]) == active and stats["in_flight"] == 0
    assert all(p.grad is None for p in compiler.model.parameters())
    torch.testing.assert_close(compiler.model.state_dict(), before, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="new graph"):
        compiler.forward_backward(x=x, target=target)
    _record(f"rank={dist.get_rank()} mixed interrupted active={active} launches={trace.sequence} "
            f"next={normal[expected]} ordinal={expected} drained={stats} weights_unchanged=True")


def _restart(x, target, events):
    """A fresh graph can train on all ranks while the failed graph is still referenced."""
    results = []
    for enabled in (False, True):
        config = PassConfig(fsdp_enabled=True, enable_overlap=False, fsdp_allgather_prefetch=False,
                            fsdp_overlap_grad_reduce=False,
                            auto_offload=AutoOffloadConfig(enable=enabled, max_resident_activation_mb=1,
                                                          max_offload_activation_mb=32))
        model = _Model().to(x.device)
        compiler = GraphCompiler(model, _loss, config, device=x.device)
        try:
            compiler.compile(x=x, target=target)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
            before = model.penalty.detach().clone()
            with _Observe() as observer:
                output = compiler.forward_backward(x=x, target=target)
            assert observer.events == events and not observer.launches
            stats = compiler.auto_offload_stats
            assert bool(observer.payload) == enabled
            if enabled:
                assert stats["d2h"] == stats["h2d"] == stats["selected"] > 0
                assert stats["in_flight"] == 0
            optimizer.step()
            assert not torch.equal(before, model.penalty)
            results.append((output, [p.grad for p in model.parameters()], model.state_dict()))
        finally:
            compiler.close()
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
    _record(f"rank={dist.get_rank()} restart loss={output[0].item()} copies={stats} gradients+update matched")
