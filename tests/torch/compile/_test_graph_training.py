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
"""Distributed graph training checks for small models."""

import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

from hyper_parallel.compile import GraphCompiler, PassConfig
from hyper_parallel.compile.pass_config import build_pass_config_from_trainer_config
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.models.pipeline import resolve_pipeline_layers_fqn
from hyper_parallel.trainer.callbacks import Callback, TrainerState
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.config.training import TrainingConfig
from hyper_parallel.trainer.runtime.device import get_device_type
from hyper_parallel.trainer.text_trainer import TextTrainer
from tests.common.fsdp_saved_views import (
    LateSliceLoss,
    SavedSiblingLoss,
    bind_input_loss,
    check_bound_input,
    check_identity_readers,
    check_late_slices,
    check_rebound_parameter,
    check_rebound_readers,
    dequantized_view_loss,
    functional_set_loss,
    lifted_view_loss,
    output_view_loss,
    rebound_parameter_loss,
    rebound_view_loss,
    shared_view_loss,
    unsafe_split_loss,
)

_STEPS = 5


class _TrainingProbe(Callback):
    """Check training metrics and a local weight update on every rank."""

    def on_train_begin(self, state: TrainerState, **kwargs: Any) -> None:
        """Track local block matrices without copying the vocabulary tables.

        Args:
            state: Current trainer state.
            **kwargs: Additional callback context.
        """
        del state, kwargs
        self.steps = 0
        # Each virtual stage owns one block. Graph PP keeps the other ranks'
        # blocks on the module, but only local stages update their weights.
        mesh = self.trainer.mesh
        self.weights = {
            name: param for name, param in self.trainer.model.named_parameters()
            if name.startswith("layers.") and param.ndim == 2
            and int(name.split(".")[1]) % mesh.pp_size == mesh.pp_rank
        }
        self.initial = {name: self._local_weight(param).clone() for name, param in self.weights.items()}
        assert self.initial, "No local block weights found"

    @staticmethod
    def _local_weight(weight: torch.Tensor) -> torch.Tensor:
        """Read only the rank-local shard."""
        return (weight.to_local() if hasattr(weight, "to_local") else weight).detach()

    def on_step_end(self, state: TrainerState, loss: float, grad_norm: float, **kwargs: Any) -> None:
        """Reject non-finite metrics before a later step can mask them.

        Args:
            state: Current trainer state.
            loss: Training loss for the completed step.
            grad_norm: Gradient norm for the completed step.
            **kwargs: Additional callback context.
        """
        del kwargs
        self.steps += 1
        assert math.isfinite(loss), f"Step {state.global_step} has invalid loss {loss}"
        assert math.isfinite(grad_norm), f"Step {state.global_step} has invalid gradient norm {grad_norm}"

    def on_train_end(self, state: TrainerState, **kwargs: Any) -> None:
        """Verify the optimizer updated this rank's weights.

        Args:
            state: Current trainer state.
            **kwargs: Additional callback context.
        """
        del kwargs
        assert self.steps == state.global_step == _STEPS
        for name, param in self.weights.items():
            weight = self._local_weight(param)
            assert torch.isfinite(weight).all(), f"Non-finite weight in {name}"
            assert not torch.equal(weight, self.initial[name]), f"{name} stayed unchanged during training"


def _train(name: str, *overrides: str) -> None:
    """Run a short training job using the fixture's model, data and parallel settings."""
    # Exercise synchronous FSDP on Gloo. Accelerator runs retain the default overlap settings.
    if name == "fsdp" and get_device_type() == "cpu":
        overrides += ("--compile.fsdp_allgather_prefetch=false", "--compile.fsdp_overlap_grad_reduce=false")
    config = load_training_config(
        Path(__file__).parent / "models" / f"{name}.yaml", [f"--training.train_iters={_STEPS}", *overrides]
    )
    assert config.compile.enabled and config.compile.use_joint_graph
    passes = build_pass_config_from_trainer_config(config)
    if name == "pipeline":
        assert passes.pp_enabled and not passes.fsdp_enabled
        assert passes.pp_split_points == [1, 2, 3]
        assert passes.pp_degree == 2 and passes.pp_chunks == 2
        assert passes.pp_schedule == "interleaved_1f1b"
    else:
        assert passes.fsdp_enabled and passes.ac_mode == "full"
    trainer = TextTrainer(config)
    if name == "pipeline":
        assert resolve_pipeline_layers_fqn(trainer.base.model) == "layers"
    probe = _TrainingProbe(trainer.base)
    trainer.base._callbacks.append(probe)  # pylint: disable=protected-access
    trainer.train()
    assert trainer.base.state.global_step == _STEPS


def test_pipeline_parallel() -> None:
    """Exercise four interleaved stages on two ranks."""
    _train("pipeline")


def test_simple_model_fsdp2() -> None:
    """Keep the two-rank regression small enough for CPU runs."""
    _train(
        "fsdp",
        "--fsdp_config.dp_shard_size=2",
        "--training.global_batch_size=2",
        "--model.vocab_size=512",
        "--dataset.vocab_size=512",
    )


def test_simple_model_fsdp8() -> None:
    """Run the full eight-rank configuration."""
    _train("fsdp")


def _accumulation_loss(model, x, y):
    """Average four squared errors locally and sum microbatch gradients."""
    return (model(x) - y).square().mean()


class _InputCollectives(TorchDispatchMode):
    """Record actual launches and waits without retaining their storage."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.events = []
        self.executed = []

    def record(self, module: torch.nn.Module, _args: tuple) -> None:
        """Track the module actually called, including its first lazy specialization."""
        if isinstance(module, torch.fx.GraphModule):
            self.executed.append(module)

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
        result = func(*args, **(kwargs or {}))
        c10d = torch.ops._c10d_functional
        if func in (c10d.all_gather_into_tensor.default, c10d.reduce_scatter_tensor.default, c10d.wait_tensor.default):
            assert args[0].device == result.device == self.device
            assert args[0].dtype == result.dtype == torch.float32
            self.events.append((func, args[0].shape, result.shape))
        return result

    def check(self, config: PassConfig, index: int, publish: bool) -> torch.fx.GraphModule:
        """Match each observed collective to the wait in the executed FX module."""
        module, = self.executed
        c10d = torch.ops._c10d_functional
        gather, reduce = c10d.all_gather_into_tensor, c10d.reduce_scatter_tensor
        launches = [n for n in module.graph.nodes if n.target in (gather, reduce)]
        expected = ["fsdp_all_gather"] if index == 0 or config.fsdp_reshard_after_backward else []
        # Some Linear backward kernels also consume weight even when x needs no gradient.
        backward = [n for n in launches if n.meta["comm_type"] == "fsdp_all_gather_backward"]
        if backward:
            assert config.fsdp_reshard_after_forward
            wait, = backward[0].users
            assert any(user.meta.get("autograd_backward") and not user.meta.get("comm_type") for user in wait.users)
            expected.append("fsdp_all_gather_backward")
        if publish:
            expected.append("fsdp_reduce_scatter")
        assert [n.meta["comm_type"] for n in launches] == expected
        frees = [n for n in module.graph.nodes if n.meta.get("comm_type") == "fsdp_reshard_free"]
        assert len(frees) == int(config.fsdp_reshard_after_forward)
        if frees:
            assert frees[0].args[0].args[0] is launches[0]
        events = []
        for node in launches:
            assert node.args[-2:] == (2, launches[0].args[-1])
            wait, = node.users
            assert wait.target == c10d.wait_tensor and node < wait and wait.users
            assert all(wait < user for user in wait.users)
            source, output = ((2, 4), (4, 4)) if node.target == gather else ((4, 4), (2, 4))
            events.extend([(node.target.default, source, output), (c10d.wait_tensor.default, output, output)])
        assert self.events == events, (self.events, events)
        return module


def _check_deferred_state(schedule, weight, local, retain, publish):
    """Check the rank-local sum before reduction and the release of all step state."""
    if publish:
        assert not schedule._state
        return
    state = list(schedule._state.values())
    assert len(state) == (2 if retain else 1)
    if retain:
        torch.testing.assert_close(state[0].cpu(), weight, rtol=0, atol=0)
    torch.testing.assert_close(state[-1].cpu(), local, rtol=0, atol=0)


def _check_accumulated_inputs(device: torch.device, count: int, *, reshard: tuple[bool, bool] | None = None) -> None:
    """Compare each HCCL shard to a full CPU calculation over both ranks."""
    rank = dist.get_rank()
    weight = torch.arange(16, dtype=torch.float32).reshape(4, 4) - 8
    model = torch.nn.Linear(4, 4, bias=False, device=device, dtype=torch.float32)
    with torch.no_grad():
        model.weight.copy_(weight)
    forward, backward = reshard or (False, True)
    topology = SimpleNamespace(
        fsdp_config=FSDP2Config(dp_shard_size=2, requires_grad_sync=reshard is None,
                                reshard_after_forward=forward, reshard_after_backward=backward),
        training=TrainingConfig(global_batch_size=2 * count, micro_batch_size=1),
    )
    config = build_pass_config_from_trainer_config(topology, dp_size=2, enable_overlap=True)
    assert config.defer_shard_reduction == (reshard is not None)
    assert (config.fsdp_reshard_after_forward, config.fsdp_reshard_after_backward) == (forward, backward)
    compiler = GraphCompiler(model, _accumulation_loss, config, device=device)
    basis = torch.eye(4, dtype=torch.float32)
    targets = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    compiler.compile(x=basis[:1].to(device), y=targets[:1].to(device))
    joint = compiler.joint_graph
    assert joint.graph_module.fsdp_sharded_param_names == {"weight"}
    assert any(node.meta.get("comm_type") == "fsdp_reduce_scatter" for node in joint.graph_module.graph.nodes)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25, foreach=False)
    schedule = compiler._gradient_schedule
    assert (schedule is not None) == config.defer_shard_reduction
    assert model.weight.device == device and model.weight.dtype == torch.float32
    torch.testing.assert_close(model.weight.detach().cpu(), weight.chunk(2)[rank], rtol=0, atol=0)
    variant = None
    replays = []
    cached = {}

    def _record_replay(module, args):
        assert args[-1] is model.weight.grad
        replays.append(module)

    optimizer.zero_grad(set_to_none=True)
    for step in range(2):
        assert model.weight.grad is None
        total = torch.zeros_like(weight)
        local = torch.zeros_like(weight)
        for index in range(count):
            # Signed basis vectors and dyadic updates keep every FP32 operation exact.
            x = basis.roll(index, dims=0)[:2] * (2 if step == 0 else -2)
            y = targets + 8 * (step * count + index)
            error = x @ weight.T - y
            # MSE derivative 2/4, then ReduceScatter averages the two ranks.
            total.add_(error.T @ x / 4)
            local.add_(torch.outer(error[rank], x[rank]) / 2)
            compiler.set_microbatch(index, count)
            comm = _InputCollectives(device)
            with torch.nn.modules.module.register_module_forward_pre_hook(comm.record), comm:
                loss, _ = compiler.forward_backward(x=x[rank:rank + 1].to(device), y=y[rank:rank + 1].to(device))
            publish = schedule is None or index == count - 1
            module = comm.check(config, index, publish)
            torch.testing.assert_close(loss.cpu(), error[rank].square().mean(), rtol=0, atol=0)
            grad = model.weight.grad
            if publish:
                assert grad is not None and grad.device == device and grad.dtype == torch.float32
                grad = grad.cpu()
                torch.testing.assert_close(grad, total.chunk(2)[rank], rtol=0, atol=0)
            else:
                assert grad is None
            if schedule is not None:
                phase = ("first", "repeat", "last")[index]
                if step == 0:
                    cached[phase] = module
                assert module is schedule.graphs[phase] is cached[phase]
                _check_deferred_state(schedule, weight, local, not backward, publish)
                print(f"rank={rank} deferred=True reshard={reshard} phase={phase} replay={step == 1} "
                      f"comm={comm.events}")
            elif step == 0 and index == 1:
                variant = joint.accumulation_graph
                assert variant is not None
                variant.register_forward_pre_hook(_record_replay)
            if schedule is None:
                assert module is (variant if index else joint.graph_module)
            assert joint.accumulation_graph is variant
            print(f"rank={rank} M={count} step={step} micro={index} x={x[rank]} y={y[rank]} loss={loss} grad={grad}")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        assert model.weight.grad is None
        weight.sub_(total * 0.25)
        shard = model.weight.detach().cpu()
        torch.testing.assert_close(shard, weight.chunk(2)[rank], rtol=0, atol=0)
        print(f"rank={rank} M={count} step={step} weight={shard}")
    # After the first accumulation, M=3 replays once in step zero and twice in step one.
    assert replays == ([variant] * 3 if count == 3 and schedule is None else [])
    compiler.close()


def test_fsdp_accumulated_inputs_training() -> None:
    """Exercise immediate and deferred FSDP reduction and cached joint graph replay on two NPUs."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    try:
        assert dist.get_world_size() == 2 and dist.get_backend() == "hccl"
        assert dist.get_rank() == local_rank == torch.npu.current_device()
        device = torch.device("npu", local_rank)
        for count in (1, 3):
            _check_accumulated_inputs(device, count)
        for reshard in ((False, False), (False, True), (True, True)):
            _check_accumulated_inputs(device, 3, reshard=reshard)
    finally:
        dist.destroy_process_group()


class _SavedViewLoss(torch.autograd.Function):
    """Scalar loss whose unit-cotangent gradient is the saved view itself."""

    @staticmethod
    def forward(ctx: Any, value: torch.Tensor) -> torch.Tensor:
        """Save the unmodified input for backward."""
        ctx.save_for_backward(value)
        return value.square().sum() / 2

    @staticmethod
    def backward(ctx: Any, _cotangent: torch.Tensor) -> torch.Tensor:
        """Return the saved value directly for the sole scalar root."""
        return ctx.saved_tensors[0]


def _check_view_graph(module: torch.fx.GraphModule, readonly: bool, last: bool) -> None:
    """Verify the actual specialized graph, including the deferred reduction boundary."""
    nodes = list(module.graph.nodes)
    aten = torch.ops.aten
    c10d = torch.ops._c10d_functional
    gathers = [n for n in nodes if n.target == c10d.all_gather_into_tensor]
    assert [n.meta["comm_type"] for n in gathers] == ["fsdp_all_gather", "fsdp_all_gather_backward"]
    assert all(n.args[1] == 2 and n.args[2] == gathers[0].args[2] for n in gathers)
    waits = [n for n in nodes if n.target == c10d.wait_tensor]
    assert [n.args[0] for n in waits[:2]] == gathers
    frees = [n for n in nodes if n.meta.get("comm_type", "").startswith("fsdp_reshard_free")]
    assert [n.args[0] for n in frees] == waits[:2]
    views = [n for n in nodes if n.target == aten._unsafe_view.default]
    assert [n.args[0] for n in views] == (waits[:1] if readonly else waits[:2])
    assert all(list(n.args[1]) == [2] for n in views)
    writes = [n for n in nodes if n.target == aten.add_.Tensor]
    assert len(writes) == int(readonly) + int(last)
    if readonly:
        assert writes[0].args[0].target == aten.ones_like.default and writes[0].args[1] is views[0]
        assert nodes.index(writes[0]) < nodes.index(frees[0])
    else:
        assert views[1].meta["autograd_backward"]
        update = writes[-1] if last else next(n for n in nodes if n.target == aten._to_copy.default)
        grad = update.args[-1]
        while grad.target in (aten.view.default, aten.detach.default):
            grad = grad.args[0]
        assert grad is views[1]
        assert nodes.index(update) < nodes.index(frees[1])
    reductions = [n for n in nodes if n.target == c10d.reduce_scatter_tensor]
    assert len(reductions) == int(last)
    if last:
        assert reductions[0].args[2:] == (2, gathers[0].args[2])
        assert reductions[0].args[0].args[0] is writes[-1]
        assert waits[-1].args[0] is reductions[0]
        if not readonly:
            assert nodes.index(waits[-1]) < nodes.index(frees[1])


def _saved_view_config(reshard: bool = True) -> PassConfig:
    """Keep the deferred schedule active for both single and paired microbatches."""
    topology = SimpleNamespace(
        fsdp_config=FSDP2Config(dp_shard_size=2, requires_grad_sync=False,
                                reshard_after_forward=reshard, reshard_after_backward=True),
        training=TrainingConfig(global_batch_size=4, micro_batch_size=1),
    )
    config = build_pass_config_from_trainer_config(topology, dp_size=2)
    assert config.defer_shard_reduction and config.fsdp_reshard_after_forward == reshard
    assert config.fsdp_reshard_after_backward
    assert config.fsdp_overlap_grad_reduce
    return config


def _check_saved_view(device: torch.device, readonly: bool) -> None:
    """Run two exact SGD windows on the direct saved view or the independent add_ destination."""
    model = torch.nn.Module()
    model.w = torch.nn.Parameter(torch.ones(2, device=device, dtype=torch.float32))

    def loss_fn(module):
        view = torch.ops.aten._unsafe_view.default(module.w, [2])
        if readonly:
            y = torch.ones_like(module.w).add_(view)
            return (y.square().sum() + module.w.square().sum()) / 2
        return _SavedViewLoss.apply(view)

    config = _saved_view_config()
    compiler = GraphCompiler(model, loss_fn, config, device=device)
    compiler.compile()
    assert compiler.joint_graph.graph_module.fsdp_sharded_param_names == {"w"}
    assert model.w.shape == (1,) and model.w.device == device and model.w.dtype == torch.float32
    assert model.w.item() == 1.0
    print(f"rank={dist.get_rank()} device={device} FSDP={config.fsdp_degree} M=2 deferred=True "
          f"reshard_forward=True reshard_backward=True shard={model.w}", flush=True)
    schedule = compiler._gradient_schedule
    assert schedule is not None
    optimizer = torch.optim.SGD(model.parameters(), lr=0.125, foreach=False)
    # Each row gives per-microbatch loss, accumulated shard gradient and post-SGD weight.
    expected = ((5.0, 6.0, 0.25), (1.625, 3.0, -0.125)) if readonly else (
        (1.0, 2.0, 0.75), (0.5625, 1.5, 0.5625)
    )
    cached = []
    replays = []

    def record(module, _args):
        replays.append(module)

    for step, (expected_loss, expected_grad, expected_weight) in enumerate(expected):
        assert model.w.grad is None and not schedule._state
        before = model.w.item()
        for index, phase in enumerate(("first", "last")):
            compiler.set_microbatch(index, 2)
            loss, _ = compiler.forward_backward()
            assert loss.item() == expected_loss and loss.dtype == torch.float32
            module = schedule.graphs[phase]
            if step == 0:
                _check_view_graph(module, readonly, bool(index))
                cached.append(module)
                module.register_forward_pre_hook(record)
            assert module is cached[index]
            if index == 0:
                assert model.w.grad is None
                local, = schedule._state.values()
                assert local.shape == (2,) and local.dtype == torch.float32
                grad = local.tolist()
                assert grad == [expected_grad / 2] * 2
            else:
                assert not schedule._state and model.w.grad.shape == (1,)
                grad = model.w.grad.item()
                assert model.w.grad.dtype == torch.float32 and grad == expected_grad
            print(f"rank={dist.get_rank()} readonly={readonly} step={step} micro={index} w={before} "
                  f"loss={loss.item()} phase={phase} grad={grad} replay={bool(step)}", flush=True)
        optimizer.step()
        assert model.w.item() == expected_weight
        optimizer.zero_grad(set_to_none=True)
        assert model.w.grad is None
        print(f"rank={dist.get_rank()} readonly={readonly} step={step} updated={model.w.item()} grad=None", flush=True)
    assert replays == cached
    compiler.close()


def _check_shared_views(device: torch.device, count: int) -> None:
    """Reduce two independent views of w in reverse order across two SGD windows."""
    model = torch.nn.Module()
    for name in "abw":
        model.register_parameter(name, torch.nn.Parameter(torch.ones(2, device=device, dtype=torch.float32)))
    compiler = GraphCompiler(model, shared_view_loss, _saved_view_config(), device=device)
    compiler.compile()
    params = list(model.parameters())
    assert compiler.joint_graph.graph_module.fsdp_sharded_param_names == {"a", "b", "w"}
    assert all(p.shape == (1,) and p.item() == 1.0 for p in params)
    schedule = compiler._gradient_schedule
    assert schedule is not None
    optimizer = torch.optim.SGD(params, lr=0.125, foreach=False)
    phases = ("single",) if count == 1 else ("first", "last")
    cached = {}
    a = w = 1.0
    for step in range(2):
        for index, phase in enumerate(phases):
            compiler.set_microbatch(index, count)
            loss, _ = compiler.forward_backward()
            assert loss.item() == 4 * a * w
            if step == 0:
                cached[phase] = schedule.graphs[phase]
            assert schedule.graphs[phase] is cached[phase]
            if index + 1 < count:
                assert all(p.grad is None for p in params)
        grads = [p.grad.item() for p in params]
        assert grads == [count * w, count * w, 2 * count * a]
        optimizer.step()
        a, w = a - 0.125 * count * w, w - 0.25 * count * a
        updated = [p.item() for p in params]
        assert updated == [a, a, w]
        optimizer.zero_grad(set_to_none=True)
        assert all(p.grad is None for p in params)
        print(f"rank={dist.get_rank()} shared_views M={count} step={step} loss={loss.item()} "
              f"grads={grads} updated={updated} cleared=True", flush=True)
    compiler.close()


def _check_split_and_output_views(device: torch.device, case: str, count: int) -> None:
    """Check parameter aliases and both scalar output positions against exact two-shard SGD."""
    model = torch.nn.Module()
    model.w = torch.nn.Parameter(torch.ones(2, device=device, dtype=torch.float32))
    if case == "late_slice":
        model.loss = LateSliceLoss()
    retained = case in ("retained_sibling", "retained_weight_loss")
    sibling_write = retained or case in ("reshard_sibling", "reshard_weight_loss")
    independent = False
    if case == "dequantize":
        view = torch.ops.aten._unsafe_view.default(model.w, [2]).detach()
        converted = view.dequantize()
        independent = not torch._C._is_alias_of(view, converted)
        assert converted.device == device and converted.dtype == torch.float32
        assert converted.tolist() == [1.0, 1.0]
        print(f"rank={dist.get_rank()} M={count} device={device} dequantize_alias={not independent}", flush=True)
    rebound = case in ("clone", "external", "bind_input")
    inputs = {"source": torch.ones_like(model.w, requires_grad=False)} if case in ("external", "bind_input") else {}
    is_quadratic = sibling_write or case in (
        "split", "split_with_sizes", "lift", "dequantize", "set_", "set", "late_slice"
    )

    def loss_fn(module, source=None):
        if sibling_write:
            return SavedSiblingLoss.apply(module.w, case.endswith("weight_loss"))
        if case == "bind_input":
            return bind_input_loss(module, source)
        if case == "dequantize":
            return dequantized_view_loss(module)
        if rebound:
            return rebound_parameter_loss(module, source)
        if case == "set":
            return functional_set_loss(module)
        if case == "late_slice":
            return module.loss(module.w)
        if case == "lift":
            return lifted_view_loss(module)
        if case == "set_":
            return rebound_view_loss(module)
        if is_quadratic:
            return unsafe_split_loss(module, with_sizes=case == "split_with_sizes")
        return output_view_loss(module, case == "metric")

    compiler = GraphCompiler(model, loss_fn, _saved_view_config(reshard=not retained), device=device)
    compiler.compile(**inputs)
    if case == "bind_input":
        check_bound_input(compiler.joint_graph.graph_module)
    elif rebound:
        check_rebound_parameter(compiler.joint_graph.graph_module)
    elif case == "set":
        check_rebound_readers(compiler.joint_graph.graph_module, functional=True)
    elif case == "late_slice":
        check_late_slices(compiler.joint_graph.graph_module)
    elif case in ("lift", "dequantize"):
        graph_module = compiler.joint_graph.graph_module
        if case == "dequantize":
            aten = torch.ops.aten
            targets = (aten._unsafe_view.default, aten.detach.default, aten.alias.default,
                       aten.dequantize.self, aten.clone.default, aten._to_copy.default, aten.mul.Tensor)
            chain = [(str(n.target), [arg.name for arg in n.all_input_nodes])
                     for n in graph_module.graph.nodes if n.target in targets]
            print(f"rank={dist.get_rank()} M={count} dequantize_fx={chain}", flush=True)
        check_identity_readers(graph_module, dequantize=case == "dequantize", independent=independent)
    elif case == "set_":
        with torch.no_grad():
            assert torch._C._is_alias_of(model.w, torch.empty_like(model.w).set_(model.w))
        check_rebound_readers(compiler.joint_graph.graph_module)
    assert compiler.joint_graph.graph_module.fsdp_sharded_param_names == {"w"}
    assert model.w.shape == (1,) and model.w.device == device
    schedule = compiler._gradient_schedule
    assert schedule is not None
    optimizer = torch.optim.SGD(model.parameters(), lr=0.125, foreach=False)
    phases = ("single",) if count == 1 else ("first", "last")
    rank = dist.get_rank()
    weights = [1.0, 1.0]
    cached, replays = [], []
    for step in range(2):
        if rebound:
            if case == "bind_input":
                inputs["source"].fill_(-1)
            elif inputs:
                inputs["source"].fill_(weights[0])
            expected = (2 * sum(weights) if case == "bind_input" else sum(weights),)
            grads = [count, count]
        elif sibling_write:
            expected = ((weights[0] + 1) ** 2,)
            grads = [count * (w + 1) for w in weights]
        elif is_quadratic:
            expected = (sum(w ** 2 for w in weights),) if case in ("set_", "set", "dequantize") else (weights[0] ** 2,)
            grads = [count * w for w in weights]
        else:
            pair = (weights[0], 1 + weights[1])
            expected = pair[::-1] if case == "metric" else pair
            grads = [0, count] if case == "metric" else [count, 0]
        assert model.w.item() == weights[rank] and model.w.grad is None
        for index, phase in enumerate(phases):
            compiler.set_microbatch(index, count)
            loss, metrics = compiler.forward_backward(**inputs)
            if inputs:
                assert inputs["source"].untyped_storage().nbytes() >= 8
                assert inputs["source"].tolist() == weights
            actual = (loss.item(),) if is_quadratic or rebound else (loss.item(), metrics["aux"].item())
            assert actual == expected
            module = schedule.graphs[phase]
            if step == 0:
                if case == "dequantize":
                    check_identity_readers(module, dequantize=True, independent=independent)
                cached.append(module)
                module.register_forward_pre_hook(lambda graph, _: replays.append(graph))
            assert module is cached[index]
            if index + 1 < count:
                assert model.w.grad is None
        grad = model.w.grad.item()
        assert grad == grads[rank] and not schedule._state
        optimizer.step()
        weights = [w - 0.125 * g for w, g in zip(weights, grads)]
        assert model.w.item() == weights[rank]
        optimizer.zero_grad(set_to_none=True)
        assert model.w.grad is None
        if case == "bind_input":
            print(f"rank={rank} step={step} bound_input={inputs['source'].tolist()}", flush=True)
        print(f"rank={rank} case={case} M={count} step={step} outputs={actual} grad={grad} "
              f"updated={model.w.item()} cleared=True replays={len(replays)}", flush=True)
    assert replays == cached
    compiler.close()


def test_fsdp_saved_view_training() -> None:
    """Exercise saved parameter aliases and read-only operands on two HCCL ranks."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    try:
        assert dist.get_world_size() == 2 and dist.get_backend() == "hccl"
        assert dist.get_rank() == local_rank == torch.npu.current_device()
        for readonly in (False, True):
            _check_saved_view(torch.device("npu", local_rank), readonly)
        for count in (1, 2):
            _check_shared_views(torch.device("npu", local_rank), count)
            cases = ("loss", "metric", "split", "split_with_sizes", "lift", "dequantize", "set_", "late_slice")
            writes = ("retained_sibling", "retained_weight_loss", "reshard_sibling", "reshard_weight_loss")
            for case in (*cases, "set", "clone", "external", "bind_input", *writes):
                _check_split_and_output_views(torch.device("npu", local_rank), case, count)
    finally:
        dist.destroy_process_group()
