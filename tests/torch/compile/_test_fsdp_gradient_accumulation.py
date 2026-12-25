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
"""Two-rank CPU regression for actual FSDP joint graph replay."""

from itertools import product
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.distributed_c10d import _resolve_process_group
from torch.utils._python_dispatch import TorchDispatchMode

from hyper_parallel.compile.compiler import GraphCompiler
from hyper_parallel.compile.pass_config import PassConfig
from hyper_parallel.components.optim.mixed_precision_optimizer import Float16OptimizerWithFloat16Params
from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.models.build_options import FSDP2Config, FSDP2MixedPrecisionConfig
from hyper_parallel.trainer.base import BaseTrainer

if __package__:
    from ._fsdp_gradient import ViewGradient
else:
    from _fsdp_gradient import ViewGradient


class _Communications(TorchDispatchMode):
    """Observe launches and waits inside each replay without replacing collectives."""

    def __init__(self) -> None:
        super().__init__()
        self.events = []
        self.pending = set()

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple = (), kwargs: Optional[dict] = None) -> Any:
        result = func(*args, **(kwargs or {}))
        if func.namespace == "_c10d_functional":
            name = func._schema.name.split("::")[-1]
            if name == "wait_tensor":
                self.pending.remove(id(args[0]))
            else:
                group = _resolve_process_group(args[-1])
                assert dist.get_process_group_ranks(group) == [0, 1]
                self.pending.add(id(result))
            self.events.append((name, tuple(args[0].shape), args[0].dtype))
        return result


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
        print(f"rank {dist.get_rank()} passed 20 FSDP accumulation cases")
    finally:
        dist.destroy_process_group()
