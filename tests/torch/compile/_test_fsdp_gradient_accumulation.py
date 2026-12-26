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
"""Two-rank Gloo and HCCL regressions for actual FSDP joint graph replay."""

import os
import time
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.distributed_c10d import _resolve_process_group
from torch.utils._python_dispatch import TorchDispatchMode

from hyper_parallel.compile.compiler import GraphCompiler
from hyper_parallel.compile.gradient_accumulation import GradientWindow
from hyper_parallel.compile.pass_config import PassConfig
from hyper_parallel.components.optim.mixed_precision_optimizer import Float16OptimizerWithFloat16Params
from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.models.build_options import FSDP2Config, FSDP2MixedPrecisionConfig
from hyper_parallel.trainer.base import BaseTrainer

if __package__:
    from ._fsdp_gradient import SavedBindingLoss, SavedWeightLoss, ViewGradient
else:
    from _fsdp_gradient import SavedBindingLoss, SavedWeightLoss, ViewGradient


class _Communications(TorchDispatchMode):
    """Observe launches and waits inside each replay without replacing collectives."""

    def __init__(self) -> None:
        super().__init__()
        self.events = []
        self.pending = {}
        self.waited_launches = {}

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple = (), kwargs: Optional[dict] = None) -> Any:
        result = func(*args, **(kwargs or {}))
        if func.namespace == "_c10d_functional":
            name = func._schema.name.split("::")[-1]
            if name == "wait_tensor":
                self.waited_launches[len(self.events)] = self.pending.pop(id(args[0]))
            else:
                group = _resolve_process_group(args[-1])
                assert dist.get_process_group_ranks(group) == [0, 1]
                assert id(result) not in self.pending
                self.pending[id(result)] = len(self.events)
            self.events.append((name, tuple(args[0].shape), args[0].dtype))
        return result


_SPLITS = {
    "unsafe_split": (torch.ops.aten.unsafe_split.Tensor, 1),
    "unsafe_split_with_sizes": (torch.ops.aten.unsafe_split_with_sizes.default, [1, 1]),
}
_OUTPUT_VIEWS = ("loss_view", "metric_view")
_SET_CASES = ("set_self_first", "set_source_first", "set_late_metric")
_VIEW_CASES = (
    "_unsafe_view", "read_only_add", "sibling_write", "foreach_write", *_SPLITS, "lift", "rebind",
    "functional_set", "late_slice", *_SET_CASES,
)


class _SavedWeight(nn.Module):
    """Exercise saved tensors derived from sharded FP32 parameters."""

    def __init__(self, device: torch.device, case: str) -> None:
        super().__init__()
        if case in ("set_self_first", "set_late_metric"):
            self.a = nn.Parameter(torch.ones(4, dtype=torch.float32, device=device))
        self.weight = nn.Parameter(torch.ones(2, dtype=torch.float32, device=device))
        if case == "set_source_first":
            self.a = nn.Parameter(torch.ones(4, dtype=torch.float32, device=device))
        self.case = case

    def forward(self) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return one root loss and optionally a named metric sharing parameter storage."""
        weight = self.weight
        if self.case == "rebind":
            with torch.no_grad():
                temp = torch.empty_like(weight).set_(weight)
            return (temp * weight).sum()
        if self.case == "set_late_metric":
            loss = SavedBindingLoss.apply(self.a, weight)
            return loss, {"aux": self.a[:].square().sum()}
        if self.case in _SET_CASES:
            with torch.no_grad():
                temp = torch.ops.aten.set.source_Tensor(self.a, weight)
            return self.a.sum() + (temp * weight).sum()
        if self.case == "functional_set":
            with torch.no_grad():
                temp = torch.ops.aten.set.source_Tensor(torch.empty_like(weight), weight)
            return (temp * weight).sum()
        if self.case == "late_slice":
            return SavedWeightLoss.apply(weight, "late_slice")
        if self.case == "lift":
            view = torch.ops.aten._unsafe_view.default(weight, [2])
            return torch.ops.aten.lift.default(view).square().sum() / 2
        if self.case in _SPLITS:
            split, sizes = _SPLITS[self.case]
            left, right = split(torch.ops.aten._unsafe_view.default(weight, [2]), sizes)
            return (left.square().sum() + right.square().sum()) / 2
        if self.case in _OUTPUT_VIEWS:
            view = weight[0]
            other = torch.ones(2, device=weight.device).add_(weight)[1]
            return (view, {"aux": other}) if self.case == "loss_view" else (other, {"aux": view})
        if self.case == "sibling_write":
            # Backward must see the mutation even though the write has no users.
            torch.ops.aten._unsafe_view.default(weight, [2]).add_(1.0)
        if self.case == "foreach_write":
            view = torch.ops.aten._unsafe_view.default(weight, [2])
            torch._foreach_add_([view], 1.0)
        if self.case == "read_only_add":
            view = torch.ops.aten._unsafe_view.default(weight, [2])
            temp = torch.ones_like(weight).add_(view)
            return (temp.square().sum() + weight.square().sum()) / 2
        if self.case == "_unsafe_view":
            weight = torch.ops.aten._unsafe_view.default(weight, [2])
        return SavedWeightLoss.apply(weight, self.case == "view_as")


def _check_saved_view(window: GradientWindow, case: str) -> None:
    """Follow the saved storage and the actual reduction input in both replay graphs."""
    for defer in (True, False):
        nodes = list(window.variants[defer, False].graph.nodes)
        target = torch.ops.aten.slice.Tensor if case == "late_slice" else torch.ops.aten._unsafe_view.default
        views = [n for n in nodes if n.target is target]
        assert len(views) == 2, f"Expected forward and rebuilt {target} views, got {views}"
        forward, backward = views
        accumulator, = [n for n in nodes if n.target == "accumulate_full"]
        assert accumulator.args[1] == 0
        for view, suffix in ((forward, ""), (backward, "_backward")):
            wait = view.args[0]
            assert wait.target == torch.ops._c10d_functional.wait_tensor
            assert wait.args[0].meta["comm_type"] == f"fsdp_all_gather{suffix}"
            free, = [n for n in nodes if n.meta.get("comm_type") == f"fsdp_reshard_free{suffix}"]
            assert free.args[0] is wait and view < free
            if view is backward:
                assert accumulator < free
            else:
                assert free < backward.args[0].args[0]
        source = accumulator.args[2]
        while source.target is torch.ops.aten.view.default:
            source = source.args[0]
        assert source is backward, f"Expected rebuilt view {backward}, got {source}"
        reductions = [n for n in nodes if n.meta.get("comm_type") == "fsdp_reduce_scatter"]
        assert len(reductions) == int(not defer)
        if reductions:
            data = reductions[0].args[0]
            while data.op == "call_function":
                data = data.args[0]
            assert data is accumulator, f"Expected RS from {accumulator}, got {data}"


def _check_functional_set(window: GradientWindow, case: str) -> None:
    """Check both gather lifetimes before executing either microbatch."""
    sharded_self = case in _SET_CASES
    for variant in window.variants.values():
        nodes = list(variant.graph.nodes)
        forward, backward = [n for n in nodes if n.target is torch.ops.aten.set.source_Tensor]
        for binding, suffix in ((forward, ""), (backward, "_backward")):
            wait = binding.args[1] if len(binding.args) > 1 else binding.kwargs["source"]
            assert wait.target == torch.ops._c10d_functional.wait_tensor
            assert wait.args[0].meta["comm_type"] == f"fsdp_all_gather{suffix}"
            target = torch.ops.aten.mul.Tensor
            if case == "set_late_metric":
                target = "accumulate_full" if suffix else torch.ops.aten.pow.Tensor_Scalar
            read, = [n for n in binding.users if n.target == target]
            assert bool(read.meta.get("autograd_backward")) == bool(suffix)
            candidates = wait.users if sharded_self else nodes
            free, = [n for n in candidates if n.meta.get("comm_type") == f"fsdp_reshard_free{suffix}"]
            assert free.args[0] is wait and wait < binding < read < free
            if sharded_self:
                other = binding.args[0]
                assert other.target == torch.ops._c10d_functional.wait_tensor
                assert other.args[0].meta["param_name"] == "0.a"
                assert wait.args[0].meta["param_name"] == "0.weight"
                release, = [n for n in other.users if n.meta.get("comm_type", "").startswith("fsdp_reshard_free")]
                if case == "set_late_metric" and binding is forward:
                    view, = [n for n in other.users if n.target is torch.ops.aten.slice.Tensor]
                    metric, = [n for n in view.users if n.target is torch.ops.aten.pow.Tensor_Scalar]
                    assert other < view < metric < release, str(variant.graph)
                assert other < binding < release, f"Expected {other} < {binding} < {release}, got {nodes}"


def _check_rebinding(window: GradientWindow) -> None:
    """Both multiplies must see one binding backed by the live forward gather."""
    for variant in window.variants.values():
        nodes = list(variant.graph.nodes)
        binding, = [n for n in nodes if n.target is torch.ops.aten.set_.source_Tensor]
        source = binding.args[1] if len(binding.args) > 1 else binding.kwargs["source"]
        assert source.target == torch.ops._c10d_functional.wait_tensor
        assert source.args[0].meta["comm_type"] == "fsdp_all_gather"
        reads = [n for n in binding.users if n.target is torch.ops.aten.mul.Tensor]
        assert len(reads) == 2 and sum(bool(n.meta.get("autograd_backward")) for n in reads) == 1
        assert not any(n.meta.get("comm_type") == "fsdp_reshard_free" for n in nodes)


def _check_sibling_write(window: GradientWindow, case: str) -> None:
    """Require both microbatches to accumulate from the mutated forward storage."""
    for defer in (True, False):
        nodes = list(window.variants[defer, False].graph.nodes)
        foreach = case == "foreach_write"
        target = torch.ops.aten._foreach_add_.Scalar if foreach else torch.ops.aten.add_.Tensor
        write, = [n for n in nodes if n.target == target]
        assert not write.users
        view = write.args[0][0] if foreach else write.args[0]
        assert view.target is torch.ops.aten._unsafe_view.default
        wait = view.args[0]
        assert wait.target == torch.ops._c10d_functional.wait_tensor
        assert wait.args[0].meta["comm_type"] == "fsdp_all_gather"
        accumulator, = [n for n in nodes if n.target == "accumulate_full"]
        assert accumulator.args[2] is wait and write < accumulator
        assert not any(n.meta.get("comm_type") == "fsdp_reshard_free" and n < accumulator for n in nodes)


def _check_view_lifetimes(window: GradientWindow, case: str) -> None:
    """Reject a dangling view before running either replay variant."""
    for variant in window.variants.values():
        nodes = list(variant.graph.nodes)
        if case in _OUTPUT_VIEWS:
            view = nodes[-1].args[0][0 if case == "loss_view" else 1]
            assert view.target is torch.ops.aten.select.int
            for node in nodes:
                if node.meta.get("comm_type") in ("fsdp_reshard_free", "fsdp_reshard_free_backward"):
                    assert node.args[0] is not view.args[0]
            continue
        if case == "lift":
            forward, backward = [n for n in nodes if n.target is torch.ops.aten.lift.default]
            for lift, suffix in ((forward, ""), (backward, "_backward")):
                view = lift.args[0]
                assert view.target is torch.ops.aten._unsafe_view.default
                wait = view.args[0]
                assert wait.target == torch.ops._c10d_functional.wait_tensor
                assert wait.args[0].meta["comm_type"] == f"fsdp_all_gather{suffix}"
                read, = [n for n in lift.users if n.target is torch.ops.aten.pow.Tensor_Scalar]
                free, = [n for n in nodes if n.meta.get("comm_type") == f"fsdp_reshard_free{suffix}"]
                assert free.args[0] is wait and wait < view < lift < read < free
                if lift is forward:
                    assert free < backward.args[0].args[0]
            continue
        forward, backward = [n for n in nodes if n.target is _SPLITS[case][0]]
        free, = [n for n in nodes if n.meta.get("comm_type") == "fsdp_reshard_free"]
        wait = backward.args[0].args[0]
        assert wait.target == torch.ops._c10d_functional.wait_tensor
        assert wait.args[0].meta["comm_type"] == "fsdp_all_gather_backward"
        assert free < wait < backward
        for split in (forward, backward):
            assert {view.args[1] for view in split.users} == {0, 1}
            for view in split.users:
                read, = [n for n in view.users if n.target is torch.ops.aten.pow.Tensor_Scalar]
                assert (read < free) == (split is forward)


def _two_parameter_set_events(
    window: GradientWindow, case: str, last: bool, trace: _Communications
) -> list[tuple]:
    """Validate the communication budget and follow the scheduled FX launch/wait order."""
    nodes = list(window.variants[not last, False].graph.nodes)
    sizes = {"0.a": 2, "0.weight": 1}
    forward = ["0.weight", "0.a"] if case == "set_source_first" else ["0.a", "0.weight"]
    backward = ["0.weight", "0.a"] if case == "set_source_first" else ["0.weight"]
    expected = {
        "fsdp_all_gather": forward,
        "fsdp_all_gather_backward": backward,
        "fsdp_reduce_scatter": ["0.weight", "0.a"] if last else [],
    }
    events = {}
    for kind, names in expected.items():
        launches = [n for n in nodes if n.meta.get("comm_type") == kind]
        assert [n.meta["param_name"] for n in launches] == names, (kind, launches, names)
        for launch, name in zip(launches, names):
            wait, = launch.users
            assert wait.target == torch.ops._c10d_functional.wait_tensor and launch < wait
            assert wait.users and all(wait < consumer for consumer in wait.users)
            size = sizes[name]
            if kind == "fsdp_reduce_scatter":
                op, before, after = "reduce_scatter_tensor", 2 * size, size
            else:
                op, before, after = "all_gather_into_tensor", size, 2 * size
            events[launch] = (op, (before,), torch.float32)
            events[wait] = ("wait_tensor", (after,), torch.float32)
    schedule = [node for node in nodes if node in events]
    positions = {node: index for index, node in enumerate(schedule)}
    waits = {positions[node]: positions[node.args[0]] for node in schedule if events[node][0] == "wait_tensor"}
    assert trace.waited_launches == waits, (trace.waited_launches, waits)
    return [events[node] for node in schedule]


def _saved_weight_case(device: torch.device, count: int, reshard: bool, case: str) -> list[str]:
    rank = dist.get_rank()
    model = nn.Sequential(_SavedWeight(device, case))
    if case == "set_self_first":
        # Observe the backend's self read on live inputs before executing the rewritten graph.
        with torch.no_grad(), torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
        ) as profile:
            alias = torch.ops.aten.set.source_Tensor(model[0].a, model[0].weight)
        assert alias.data_ptr() == model[0].weight.data_ptr()
        ops = [(event.name, event.input_shapes) for event in profile.events()
               if event.name in ("aten::set", "aten::clone", "aten::copy_", "aten::set_")]
        print(f"rank={rank} torch={torch.__version__} device={device} functional_set ops={ops}", flush=True)
    if case == "functional_set":
        weight = model[0].weight
        with torch.no_grad():
            alias = torch.ops.aten.set.source_Tensor(torch.empty_like(weight), weight)
        assert alias.data_ptr() == weight.data_ptr()
        print(f"rank={rank} torch={torch.__version__} device={device} functional_set shares_source=True", flush=True)
    config = FSDP2Config(
        wrapper_class=["_SavedWeight"], dp_shard_size=2, requires_grad_sync=False,
        reshard_after_forward=True, reshard_after_backward=reshard,
    )
    mesh = init_device_mesh(device.type, (2, 1), mesh_dim_names=("fsdp_shard", "tp"))
    compiler = GraphCompiler(
        model, lambda module: module[0](), PassConfig(fsdp_degree=2, fsdp_reshard_after_forward=True),
        device=device, trainer_config=SimpleNamespace(fsdp_config=config),
        mesh_context=MeshContext(fsdp_non_moe_mesh=mesh, dp_size=2, dp_shard_size=2), source_shard_info={},
    )
    compiler.compile()
    joint = compiler.joint_graph
    other = model[0].a if case in _SET_CASES else None
    if other is not None:
        assert other.shape == (2,) and other.dtype == torch.float32 and other.tolist() == [1, 1]
    assert joint.graph_module.fsdp_sharded_param_names == ({"0.a", "0.weight"} if other is not None else {"0.weight"})
    window = compiler._gradient_window
    assert window.delay
    for variant in window.variants.values():
        variant.graph.lint()
    assert ((False, True) in window.variants) == (not reshard)
    if case in ("_unsafe_view", "late_slice"):
        _check_saved_view(window, case)
    if case == "functional_set" or other is not None:
        _check_functional_set(window, case)
    if case == "rebind":
        _check_rebinding(window)
    if case == "lift" or case in _SPLITS or case in _OUTPUT_VIEWS:
        _check_view_lifetimes(window, case)
    mutates_weight = case in ("sibling_write", "foreach_write")
    if mutates_weight:
        _check_sibling_write(window, case)
    if case == "read_only_add":
        for variant in window.variants.values():
            nodes = list(variant.graph.nodes)
            write, = [n for n in nodes if n.target == torch.ops.aten.add_.Tensor]
            assert write.args[1].target is torch.ops.aten._unsafe_view.default
            assert any(user.meta.get("autograd_backward") for user in write.users)
            free, = [n for n in nodes if n.meta.get("comm_type") == "fsdp_reshard_free"]
            assert write < free
    param = model[0].weight
    assert param.shape == (1,) and param.dtype == torch.float32 and param.item() == 1.0
    optimizer = torch.optim.SGD(model.parameters(), lr=0.125, foreach=False, fused=False)
    expected = 1.0
    reference = _SavedWeight(torch.device("cpu"), case) if case == "read_only_add" else None
    reports = []
    for step in range(2):
        derivative = expected + 1 if mutates_weight else expected
        expected_loss = derivative ** 2
        if other is not None:
            expected_loss = (6.0, 4.125)[step]
        if case == "set_late_metric":
            expected_loss = (5.0, 3.5625)[step]
            expected_aux = (4.0, 2.25)[step]
        if case in ("rebind", "functional_set"):
            expected_loss *= 2
        if case in _OUTPUT_VIEWS:
            active = int(case == "metric_view")
            derivative = float(rank == active)
            expected_loss = 1.0 + active - step * count * 0.125
            expected_aux = 2.0 - active
        if reference is not None:
            expected_loss += (1 + expected) ** 2
            derivative += 1 + expected
            reference.zero_grad(set_to_none=True)
        if device.type == "npu":
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats()
        start = time.perf_counter()
        losses, events, aux_values = [], [], []
        for micro in range(count):
            compiler.set_microbatch(micro, count)
            with _Communications() as trace:
                loss, metrics = compiler.forward_backward()
            assert compiler.joint_graph is joint
            assert not trace.pending, f"Unwaited collectives in {trace.events}"
            last = micro == count - 1
            gather = [("all_gather_into_tensor", (1,), torch.float32), ("wait_tensor", (2,), torch.float32)]
            reduction = [("reduce_scatter_tensor", (2,), torch.float32), ("wait_tensor", (1,), torch.float32)]
            gathers = 2 if reshard else int(micro == 0)
            if mutates_weight or case in ("metric_view", "rebind"):
                gathers = 1
            if case in _OUTPUT_VIEWS or case == "set_late_metric":
                aux_values.append(metrics["aux"].item())
                assert aux_values[-1] == expected_aux
            wanted = gather * gathers + (reduction if last else [])
            if other is not None:
                wanted = _two_parameter_set_events(window, case, last, trace)
            assert trace.events == wanted, f"rank={rank} expected={wanted}, actual={trace.events}"
            events.append([event[0] for event in trace.events])
            losses.append(loss.item())
            assert losses[-1] == expected_loss, f"loss={losses[-1]}, expected={expected_loss}"
            if reference is not None:
                eager_loss = reference()
                eager_loss.backward()
                assert losses[-1] == eager_loss.item()
                actual = param.grad.cpu() if last else window.full[0].cpu()
                eager_grad = reference.weight.grad
                torch.testing.assert_close(actual, eager_grad[rank:rank + 1] if last else eager_grad, atol=0, rtol=0)
            if not last:
                assert param.grad is None and bool(window.gathers) == (not reshard)
                if other is not None:
                    assert other.grad is None
                    index = int(case == "set_source_first")
                    assert window.full[index].tolist() == [1.0] * 4
                    assert window.full[1 - index].tolist() == [derivative] * 2
                elif case in _OUTPUT_VIEWS:
                    full = param.new_tensor([1 - active, active])
                    torch.testing.assert_close(window.full[0], full, atol=0, rtol=0)
                else:
                    torch.testing.assert_close(window.full[0], param.new_full((2,), derivative), atol=0, rtol=0)
        assert not window.full and not window.gathers
        grad = param.grad.item()
        assert grad == count * derivative, f"rank={rank} grad={grad}, expected={count * derivative}"
        extra = ""
        if other is not None:
            assert other.grad.tolist() == [2.0, 2.0]
            extra = f"a_grad={other.grad.tolist()} "
        optimizer.step()
        if other is not None:
            assert other.tolist() == [(0.75, 0.5)[step]] * 2
            extra += f"a={other.tolist()} "
        expected -= 0.125 * grad
        if reference is not None:
            with torch.no_grad():
                reference.weight.add_(reference.weight.grad, alpha=-0.125)
            assert param.item() == reference.weight[rank].item()
        assert param.item() == expected, f"rank={rank} weight={param.item()}, expected={expected}"
        optimizer.zero_grad(set_to_none=True)
        assert param.grad is None
        assert other is None or other.grad is None
        if other is not None and device.type == "cpu":
            print(f"rank={rank} case={case} step={step + 1} losses={losses} aux={aux_values} "
                  f"events={events} grad={grad} weight={expected} {extra}cleared=True", flush=True)
        if device.type == "npu":
            torch.npu.synchronize()
            reports.append(
                f"rank={rank} case={case} hccl=[0,1] fp32 M={count} sync=False reshard=(True,{reshard}) "
                f"step={step + 1} replays={count} losses={losses} aux={aux_values} events={events} grad={grad} "
                f"weight={param.item()} {extra}cleared=True seconds={time.perf_counter() - start:.6f} "
                f"peak_bytes={torch.npu.max_memory_allocated()}"
            )
    compiler.close()
    return reports


def test_fsdp_saved_weight_training() -> None:
    """Train with a saved weight and read-only and writable aliases on HCCL."""
    # The CPU worker also imports this module without the optional NPU runtime.
    import torch_npu

    local_rank = int(os.environ["LOCAL_RANK"])
    torch_npu.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    try:
        assert dist.get_world_size() == 2 and dist.get_backend() == "hccl"
        reports = []
        for case in ("weight", *_VIEW_CASES):
            reports.extend(_saved_weight_case(torch.device("npu", local_rank), 2, True, case))
        for count, case in product((1, 2), _OUTPUT_VIEWS):
            reports.extend(_saved_weight_case(torch.device("npu", local_rank), count, True, case))
        report = "\n".join(reports)
        print(report)
        if "HP_ACCUMULATION_RESULTS" in os.environ:
            directory = Path(os.environ["HP_ACCUMULATION_RESULTS"])
            path = directory / f"test_fsdp_saved_weight_training-{dist.get_rank()}.txt"
            path.write_text(report, encoding="utf-8")
    finally:
        dist.destroy_process_group()


class _OddWeight(nn.Module):
    """Use a padded matrix and an unsharded scalar with independent gradients."""

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.arange(15, dtype=dtype).reshape(5, 3) / 16)
        self.bias = nn.Parameter(torch.tensor(0.25, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the local numerator for a common fixed divisor."""
        return (self.weight * x).float().sum() + self.bias * x[0, 0]


def _loss(model, x):
    numerator = model(x)
    return numerator / 8, {"numerator": numerator.detach()}


def _input(rank, step, micro, dtype):
    return (torch.arange(15).reshape(3, 5).T / 7 + rank * 1.13 + step + micro * 0.31).to(dtype)


def _local(tensor, rank):
    if not tensor.ndim:
        return tensor
    return torch.nn.functional.pad(tensor, (0, 0, 0, 1)).chunk(2)[rank]


def _case(sync, reshard, dtype, count):
    rank = dist.get_rank()
    model = nn.Sequential(_OddWeight(dtype))
    reference = nn.Sequential(_OddWeight(dtype))
    config = FSDP2Config(
        wrapper_class=["_OddWeight"], dp_shard_size=2, requires_grad_sync=sync, reshard_after_backward=reshard,
        mix_precision=FSDP2MixedPrecisionConfig(reduce_dtype="float32"),
    )
    mesh = init_device_mesh("cpu", (2, 1), mesh_dim_names=("fsdp_shard", "tp"))
    context = MeshContext(fsdp_non_moe_mesh=mesh, dp_size=2, dp_shard_size=2)
    trainer_config = SimpleNamespace(fsdp_config=config)
    compiler = GraphCompiler(
        model, _loss, PassConfig(fsdp_degree=2), device=torch.device("cpu"), trainer_config=trainer_config,
        mesh_context=context, source_shard_info={}, dynamic=count > 1,
    )
    trainer = SimpleNamespace(graph_compiler=compiler, config=trainer_config, mesh=context, hsdp_model_parts=[])
    optimizers = [torch.optim.SGD(module.parameters(), lr=0.125, momentum=0.5, foreach=False)
                  for module in (model, reference)]
    compiler.compile(x=_input(rank, 0, 0, dtype))
    joint = compiler.joint_graph
    output = next(node for node in joint.graph_module.graph.nodes if node.op == "output")
    assert len(output.args[0]) == 2
    assert model[0].weight.shape == (3, 3)
    layout, valid = compiler.optimizer_parameter_layouts[model[0].weight]
    assert tuple(layout.tensor_shape) == (5, 3)
    assert valid == (3 - rank, 3)
    for step in range(4 if count == 1 else 2):
        partials = [[], []]
        for micro in range(count):
            BaseTrainer._configure_fsdp_gradient_sync(trainer, micro, count)
            inputs = [_input(peer, step, micro, dtype) for peer in range(2)]
            losses = [_loss(reference, x) for x in inputs]
            for peer, (value, _) in enumerate(losses):
                grads = torch.autograd.grad(value, tuple(reference.parameters()))
                partials[peer].append([grad.float() for grad in grads])
            communicate = sync or micro == count - 1
            if communicate:
                for index, param in enumerate(reference.parameters()):
                    reduced = sum(sum(row[index] for row in rows) / 2 for rows in partials).to(dtype)
                    if param.grad is None:
                        param.grad = reduced
                    else:
                        param.grad.add_(reduced)
                partials = [[], []]
            with _Communications() as trace:
                loss, metrics = compiler.forward_backward(x=inputs[rank])
            assert compiler.joint_graph is joint
            assert not trace.pending, f"Unwaited collectives in {trace.events}"
            launches = [event for event in trace.events if event[0] != "wait_tensor"]
            gathers = [event for event in launches if event[0] == "all_gather_into_tensor"]
            reductions = [event for event in launches if event[0] != "all_gather_into_tensor"]
            assert len(gathers) == int(reshard or micro == 0), f"reshard={reshard}, micro={micro}, got {gathers}"
            assert all(event[1:] == ((3, 3), dtype) for event in gathers)
            expected = [("reduce_scatter_tensor", (6, 3), torch.float32), ("all_reduce", (), torch.float32)]
            expected = expected if communicate else []
            assert reductions == expected, f"Expected {expected}, got {reductions}"
            torch.testing.assert_close((loss, metrics), losses[rank], rtol=0, atol=0)
            for param, ref in zip(model.parameters(), reference.parameters()):
                if ref.grad is None:
                    assert param.grad is None
                else:
                    torch.testing.assert_close(param.grad, _local(ref.grad, rank), rtol=0, atol=0)
                    assert param.grad.stride() == param.stride()
        for optimizer in optimizers:
            optimizer.step()
            optimizer.zero_grad(set_to_none=step == 0)
        for param, ref in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(param, _local(ref, rank), rtol=0, atol=0)
            buffers = [opt.state[key]["momentum_buffer"] for opt, key in zip(optimizers, (param, ref))]
            torch.testing.assert_close(buffers[0], _local(buffers[1], rank), rtol=0, atol=0)
            if step == 0:
                assert param.grad is None
            else:
                torch.testing.assert_close(param.grad, torch.zeros_like(param))
    compiler.close()


class _AliasWeights(nn.Module):
    """Combine gradient views with tied, frozen and disconnected parameters."""

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.full((5, 3), 0.25, dtype=dtype))
        self.other = nn.Parameter(torch.full((5, 3), 0.5, dtype=dtype))
        self.shared = nn.Parameter(torch.full((5, 3), 0.75, dtype=dtype))
        self.tied = self.shared
        self.frozen = nn.Parameter(torch.ones(5, 3, dtype=dtype), requires_grad=False)
        self.unused = nn.Parameter(torch.full((5, 3), 1.25, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Use the shared weight twice and leave one trainable weight disconnected."""
        pair = ViewGradient.apply(self.weight, self.other, x)
        return pair.float() + ((self.shared + self.tied + self.frozen) * x).float().sum()


def _check_alias_order(compiler, sync):
    nodes = list(compiler.joint_graph.graph_module.graph.nodes)
    write = next(node for node in nodes if node.target == torch.ops.aten.copy_.default)
    launches = [node for node in nodes if node.meta.get("comm_type") == "fsdp_reduce_scatter"]
    assert launches and all(write < node for node in launches)
    if not sync:
        consumers = [node for node in nodes if node.target == "accumulate_full" and node.args[1] in (0, 1)]
        assert len(consumers) == 2
        assert all(write < node < launches[0] for node in consumers)
        names = compiler.joint_graph.param_names
        for launch in launches:
            name = launch.meta["param_name"]
            if name in compiler.joint_graph.unused_params:
                continue
            source = launch.args[0]
            while source.op == "call_function":
                source = source.args[0]
            assert source.target == "accumulate_full" and names[source.args[1]] == name
            matches = [n for n in nodes if n.target == "accumulate_full" and n.args[1] == source.args[1]]
            assert matches == [source], f"{name} expected only {source}, got {matches}"


def _alias_case(sync, main):
    rank = dist.get_rank()
    dtype = torch.bfloat16 if main else torch.float32
    model = nn.Sequential(_AliasWeights(dtype))
    reference = nn.Sequential(_AliasWeights(dtype))
    config = FSDP2Config(
        wrapper_class=["_AliasWeights"], dp_shard_size=2, requires_grad_sync=sync,
        mix_precision=FSDP2MixedPrecisionConfig(reduce_dtype="float32"),
    )
    mesh = init_device_mesh("cpu", (2, 1), mesh_dim_names=("fsdp_shard", "tp"))
    context = MeshContext(fsdp_non_moe_mesh=mesh, dp_size=2, dp_shard_size=2)
    trainer_config = SimpleNamespace(fsdp_config=config, optimizer=SimpleNamespace(fp32_main_params=main))
    compiler = GraphCompiler(
        model, _loss, PassConfig(fsdp_degree=2), device=torch.device("cpu"), trainer_config=trainer_config,
        mesh_context=context, source_shard_info={},
    )
    compiler.compile(x=_input(rank, 0, 0, dtype))
    _check_alias_order(compiler, sync)
    layer = model[0]
    assert layer.shared is layer.tied
    assert compiler.joint_graph.unused_params == {"0.unused"}
    active = (layer.weight, layer.other, layer.shared)
    for param in (*active, layer.unused):
        layout, valid = compiler.optimizer_parameter_layouts[param]
        assert tuple(layout.tensor_shape) == (5, 3) and valid == (3 - rank, 3)
    leaf = torch.optim.SGD(model.parameters(), lr=0.125, momentum=0.5, foreach=False)
    optimizer = Float16OptimizerWithFloat16Params(ChainedOptimizer(model, {"sgd": leaf}), model) if main else leaf
    refs = (reference[0].weight, reference[0].other, reference[0].shared)
    masters = [nn.Parameter(param.detach().float().clone()) for param in refs]
    baseline = torch.optim.SGD(masters, lr=0.125, momentum=0.5, foreach=False)
    idle = {param: param.detach().clone() for param in (layer.frozen, layer.unused)}
    for step in range(2):
        totals = [torch.zeros(5, 3) for _ in range(2)]
        for micro in range(2):
            inputs = [_input(peer, step, micro, dtype) for peer in range(2)]
            compiler.set_microbatch(micro, 2)
            with _Communications() as trace:
                actual = compiler.forward_backward(x=inputs[rank])
            torch.testing.assert_close(actual, _loss(reference, inputs[rank]), atol=0, rtol=0)
            assert not trace.pending
            reductions = [event for event in trace.events if event[0] == "reduce_scatter_tensor"]
            communicate = sync or micro == 1
            # The tracer also emits a zero placeholder for the unused weight.
            assert len(reductions) == (4 if communicate else 0), f"Unexpected reductions {reductions}"
            assert all(event[1:] == ((6, 3), torch.float32) for event in reductions)
            for partial, x in zip(totals, inputs):
                partial.add_(x.float() / 8)
            for param, master, factor in zip(active, masters, (1, 1, 2)):
                grad = param.main_grad if main else param.grad
                if main:
                    assert param.grad is None
                if communicate:
                    contribution = (totals[0] + totals[1]) * (factor / 2)
                    if master.grad is None:
                        master.grad = contribution
                    else:
                        master.grad.add_(contribution)
                    torch.testing.assert_close(grad, _local(master.grad, rank), atol=0, rtol=0)
                    assert grad.stride() == param.stride()
                else:
                    assert grad is None
            if communicate:
                for partial in totals:
                    partial.zero_()
            for param in idle:
                assert param.grad is None and getattr(param, "main_grad", None) is None
        optimizer.step()
        baseline.step()
        for param, ref, master in zip(active, refs, masters):
            target = param.main_param if main else param
            torch.testing.assert_close(target, _local(master, rank), atol=0, rtol=0)
            with torch.no_grad():
                ref.copy_(master)
            torch.testing.assert_close(param, _local(ref, rank), atol=0, rtol=0)
            momentum = baseline.state[master]["momentum_buffer"]
            torch.testing.assert_close(leaf.state[target]["momentum_buffer"], _local(momentum, rank), atol=0, rtol=0)
        for param, before in idle.items():
            torch.testing.assert_close(param, before, atol=0, rtol=0)
            assert (param.main_param if main else param) not in leaf.state
        optimizer.zero_grad(set_to_none=True)
        baseline.zero_grad(set_to_none=True)
        for param in model.parameters():
            assert param.grad is None and getattr(param, "main_grad", None) is None
    compiler.close()


if __name__ == "__main__":
    torch.manual_seed(7)
    dist.init_process_group("gloo")
    try:
        assert dist.get_world_size() == 2
        for case in product((True, False), (True, False), (torch.float32, torch.bfloat16), (1, 3)):
            _case(*case)
        for case in product((True, False), repeat=2):
            _alias_case(*case)
        for case in product((1, 2), (True, False), ("weight", "view_as")):
            _saved_weight_case(torch.device("cpu"), *case)
        for case in _VIEW_CASES:
            _saved_weight_case(torch.device("cpu"), 2, True, case)
        for count, case in product((1, 2), _OUTPUT_VIEWS):
            _saved_weight_case(torch.device("cpu"), count, True, case)
        print(f"rank {dist.get_rank()} passed 45 FSDP accumulation cases")
    finally:
        dist.destroy_process_group()
