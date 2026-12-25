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
from typing import Any

import torch
import torch.distributed as dist

from hyper_parallel.compile import GraphCompiler, PassConfig
from hyper_parallel.compile.pass_config import build_pass_config_from_trainer_config
from hyper_parallel.models.pipeline import resolve_pipeline_layers_fqn
from hyper_parallel.trainer.callbacks import Callback, TrainerState
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.runtime.device import get_device_type
from hyper_parallel.trainer.text_trainer import TextTrainer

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


def _check_accumulated_inputs(device: torch.device, count: int) -> None:
    """Compare each HCCL shard to a full CPU calculation over both ranks."""
    rank = dist.get_rank()
    weight = torch.arange(16, dtype=torch.float32).reshape(4, 4) - 8
    model = torch.nn.Linear(4, 4, bias=False, device=device, dtype=torch.float32)
    with torch.no_grad():
        model.weight.copy_(weight)
    config = PassConfig(
        fsdp_enabled=True, fsdp_degree=2, fsdp_reshard_after_forward=False,
        fsdp_reshard_after_backward=True, defer_shard_reduction=False,
    )
    compiler = GraphCompiler(model, _accumulation_loss, config, device=device)
    basis = torch.eye(4, dtype=torch.float32)
    targets = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    compiler.compile(x=basis[:1].to(device), y=targets[:1].to(device))
    joint = compiler.joint_graph
    assert joint.graph_module.fsdp_sharded_param_names == {"weight"}
    assert any(node.meta.get("comm_type") == "fsdp_reduce_scatter" for node in joint.graph_module.graph.nodes)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25, foreach=False)
    variant = None
    replays = []

    def _record_replay(module, args):
        assert args[-1] is model.weight.grad
        replays.append(module)

    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        assert model.weight.grad is None
        total = torch.zeros_like(weight)
        for index in range(count):
            # Signed basis vectors and dyadic updates keep every FP32 operation exact.
            x = basis.roll(index, dims=0)[:2] * (2 if step == 0 else -2)
            y = targets + 8 * (step * count + index)
            error = x @ weight.T - y
            # MSE derivative 2/4, then ReduceScatter averages the two ranks.
            total.add_(error.T @ x / 4)
            compiler.set_microbatch(index, count)
            loss, _ = compiler.forward_backward(x=x[rank:rank + 1].to(device), y=y[rank:rank + 1].to(device))
            grad = model.weight.grad.cpu()
            torch.testing.assert_close(loss.cpu(), error[rank].square().mean(), rtol=0, atol=0)
            torch.testing.assert_close(grad, total.chunk(2)[rank], rtol=0, atol=0)
            if step == 0 and index == 1:
                variant = joint.accumulation_graph
                assert variant is not None
                variant.register_forward_pre_hook(_record_replay)
            assert joint.accumulation_graph is variant
            print(f"rank={rank} M={count} step={step} micro={index} x={x[rank]} y={y[rank]} loss={loss} grad={grad}")
        optimizer.step()
        weight.sub_(total * 0.25)
        shard = model.weight.detach().cpu()
        torch.testing.assert_close(shard, weight.chunk(2)[rank], rtol=0, atol=0)
        print(f"rank={rank} M={count} step={step} weight={shard}")
    # After the first accumulation, M=3 replays once in step zero and twice in step one.
    assert replays == ([variant] * 3 if count == 3 else [])
    compiler.close()


def test_fsdp_accumulated_inputs_training() -> None:
    """Exercise immediate FSDP reduction and cached joint graph replay on two NPUs."""
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    try:
        assert dist.get_world_size() == 2 and dist.get_backend() == "hccl"
        assert dist.get_rank() == local_rank == torch.npu.current_device()
        for count in (1, 3):
            _check_accumulated_inputs(torch.device("npu", local_rank), count)
    finally:
        dist.destroy_process_group()
