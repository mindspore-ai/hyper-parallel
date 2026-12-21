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
"""CPU/Gloo joint-graph regressions for CP readiness and owner gradients."""

import sys
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn

# A CPU worker can have torch_npu installed without the HCCL runtime required by its import.
try:
    import torch_npu  # noqa: F401  # pylint: disable=unused-import
except ImportError:
    sys.modules["torch_npu"] = None

# pylint: disable=wrong-import-position
from hyper_parallel.compile.tracer.graph_tracer import trace_model_graph, run_traced_graph
from hyper_parallel.components.losses.aux_loss import sequence_load_balancing_loss
from hyper_parallel.components.ops import DsaQueryLayout
from hyper_parallel.components.ops.impl.dsa.sparse_attention import native_deepseek_sparse_attention
from hyper_parallel.components.modules.attention.compressed_sparse_attention2.document_layout import (
    SharedCompressedPackedSequence,
)
from hyper_parallel.components.modules.engram.parallel_engram import _all_gather_sequence
from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.core.utils.communication import differentiable_all_to_all_single_async
from hyper_parallel.distributed.context_parallel.collectives import async_cp_allgather_launch
from hyper_parallel.distributed.context_parallel.compressed_document import (
    document_compression_plan, exchange_compression_boundary,
)
from hyper_parallel.distributed.context_parallel.sequence_dispatch import (
    AsyncSequenceDispatch, async_sequence_dispatch, document_prefix_route, sliding_window_route,
)
from hyper_parallel.distributed.mesh import MeshContext, ParallelTopologySpec, resolve_parallel_layout
from hyper_parallel.models.build_options import CompileConfig, FSDP2Config
from hyper_parallel.models.deepseek_v41.adapter.data.runtime import DeepseekV41Runtime
from hyper_parallel.trainer.base import BaseTrainer
from hyper_parallel.trainer.config import AcceleratorConfig, OptimizerConfig, Target, TrainerConfig
# pylint: enable=wrong-import-position


class _TransportModel(nn.Module):
    """Exercise differentiable KV transport and integer Engram metadata together."""

    def __init__(self, rank: int, size: int) -> None:
        """Bind the existing group and one scalar source parameter."""
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))
        self.rank, self.size = rank, size
        self.mesh = SimpleNamespace(size=lambda: size, get_group=lambda: dist.group.WORLD)

    def forward(self, values: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Keep sends pending while local arithmetic runs, then consume both banks."""
        source = values * self.weight
        gathered = async_cp_allgather_launch(source, 1, self.mesh)
        route = sliding_window_route((0, values.shape[1] * self.size), values.shape[1], self.size, self.rank, 3)
        halo = async_sequence_dispatch(source, 1, route, dist.group.WORLD)
        tokens = _all_gather_sequence(ids, dist.group.WORLD, self.size)
        return gathered.wait().square().sum() + halo.wait().square().sum() + tokens.sum() * self.weight


class _BoundaryModel(nn.Module):
    """Exercise the remote gradient of a compression block spanning ranks."""

    def __init__(self, rank: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))
        self.route = document_compression_plan((0, 6), 2, 3, 2, rank).route
        self.context = SimpleNamespace(mesh=SimpleNamespace(get_group=lambda: dist.group.WORLD))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Include the received block prefix in the consumer loss."""
        return exchange_compression_boundary(values * self.weight, self.route, self.context).square().sum()


class _HaloAttentionModel(nn.Module):
    """Exchange a fixed halo and attend only to the rows inside the current document."""

    def __init__(self, rank: int) -> None:
        super().__init__()
        self.sliding_window = 8
        self.route = sliding_window_route((0, 64), 32, 2, rank, self.sliding_window)
        generator = torch.Generator().manual_seed(rank)
        self.query = nn.Parameter(torch.randn(1, 2, 32, 64, generator=generator, dtype=torch.bfloat16))
        self.kv = nn.Parameter(torch.randn(1, 1, 32, 64, generator=generator, dtype=torch.bfloat16))
        self.sinks = nn.Parameter(torch.randn(2, generator=generator))

    def forward(self, packed: SharedCompressedPackedSequence) -> torch.Tensor:
        """Exercise both broadcast matmuls with a symbolic KV width on rank 1."""
        raw = async_sequence_dispatch(self.kv, 2, self.route, dist.group.WORLD).wait()
        start = self.route.global_start
        trim = packed.raw_halo_trim(start) if packed.local_query_start else 0
        layout = DsaQueryLayout(
            query_offset=packed.local_query_start, segment_starts=packed.local_segment_starts(raw.device),
        )
        return native_deepseek_sparse_attention(
            self.query, raw[:, :, trim:], None, None, self.sinks, scale=0.125, window=self.sliding_window,
            layout=layout, global_sequence_length=64, raw_key_offset=start + trim,
        ).float().square().sum()


class _RouterModel(nn.Module):
    """Use distinct expert preferences on the two halves of a document."""

    def __init__(self, rank: int) -> None:
        super().__init__()
        scores = torch.arange(1, 33, dtype=torch.float32).view(8, 4)
        self.scores = nn.Parameter(scores.roll(rank, dims=1))

    def forward(self, packed: SharedCompressedPackedSequence) -> torch.Tensor:
        """Reduce counts and probabilities over the actual CP group."""
        ids, count = packed.prepare(self.scores.device, ()).router_metadata(self.scores.device)
        experts = self.scores.topk(2, dim=-1).indices
        return sequence_load_balancing_loss(
            self.scores, experts, ids.flatten(), count, sequence_partition_groups=(dist.group.WORLD,),
        )


def _train_fn(model: nn.Module, **inputs) -> tuple:
    """Expose the production joint forward/backward tracing protocol."""
    return model(**inputs), {}


def _check_collectives(graph) -> None:
    nodes = [node for node in graph.graph_module.graph.nodes if node.op == "call_function"]
    assert not any(str(node.target).startswith("c10d.") for node in nodes)
    waits = [node for node in nodes if "wait_tensor" in str(node.target)]
    assert waits
    for node in waits:
        producer = node.args[0]
        assert "wait_tensor" not in str(producer.target), node
        assert "_c10d_functional" in str(producer.target), producer


def _check_replay(graph, model, inputs, expected_first_grad=None):
    eager = model(**inputs)
    expected = torch.autograd.grad(eager, tuple(model.parameters()))
    loss, gradients, _ = run_traced_graph(graph, model, inputs)
    torch.testing.assert_close(loss, eager.detach(), rtol=0, atol=0)
    torch.testing.assert_close(tuple(gradients), expected, rtol=0, atol=0)
    if expected_first_grad is not None:
        assert gradients[0].item() == expected_first_grad


def _check_async_prefix_gradient(rank: int) -> None:
    """Rank 1 consumes the last two rows of rank 0 and contributes twice their local gradient."""
    route = document_prefix_route((0, 2, 8), local_length=4, size=2, rank=rank, ratio=1)
    local = torch.arange(rank * 4, rank * 4 + 4, dtype=torch.float32, requires_grad=True)
    send = local[2:] if rank == 0 else local[:0]
    received = differentiable_all_to_all_single_async(
        send, list(route.input_splits), list(route.output_splits), dist.group.WORLD,
    )
    bank = AsyncSequenceDispatch(local, send, received, None, route, dist.group.WORLD, 0).wait()
    torch.testing.assert_close(bank, torch.arange(route.global_start, route.global_end, dtype=local.dtype))
    (bank.sum() * (rank + 1)).backward()
    expected = [1, 1, 3, 3] if rank == 0 else [2, 2, 2, 2]
    torch.testing.assert_close(local.grad, local.new_tensor(expected), rtol=0, atol=0)


def _check_packed_replay(model: nn.Module, rank: int, batches: tuple) -> None:
    """Capture once and replay each new document layout on both ranks."""
    runtime = DeepseekV41Runtime(include_position_ids=False, include_image_sequence_start=False)
    graph = None
    for boundaries in batches:
        length = boundaries[-1] // 2
        packed = SharedCompressedPackedSequence(torch.tensor(boundaries), rank * length, length, boundaries[-1])
        batch = runtime.prepare_graph_inputs({"input_ids": torch.arange(length)[None], "packed_seq_params": packed})
        inputs = {"packed": batch["packed_seq_params"]}
        if graph is None:
            graph = trace_model_graph(model, _train_fn, inputs, dynamic=True, dynamic_arg_dims={})
            _check_collectives(graph)
        _check_replay(graph, model, inputs)


def _check_replica_update(rank: int) -> None:
    """The Trainer path must average CP gradients even with both shard degrees set to one."""
    # pylint: disable=protected-access
    config = TrainerConfig(
        model=Target(_target_=nn.Linear, target_path="torch.nn.Linear", in_features=3, out_features=2, bias=False),
        optimizer=OptimizerConfig(target=Target(_target_=torch.optim.SGD, target_path="torch.optim.SGD", lr=0.125)),
        accelerator=AcceleratorConfig(cp_size=2, tp_size=1, pp_size=1, ep_size=1),
        compile=CompileConfig(enabled=True, use_joint_graph=True),
        fsdp_config=FSDP2Config(dp_shard_size=1, edp_shard_size=1, wrapper_class=["Linear"]),
    )
    layout = resolve_parallel_layout(ParallelTopologySpec.from_config(config), dist.get_world_size())
    mesh = MeshContext.from_layout(layout)
    mesh.fsdp_non_moe_mesh = init_device_mesh(
        "cpu", (2, 1, 1), mesh_dim_names=("fsdp_replicate", "fsdp_shard", "tp"), rank_list=(0, 1),
    )
    mesh.cp_rank = rank
    assert (mesh.dp_size, mesh.dp_replicate_size, mesh.cp_size) == (1, 2, 2)
    model = nn.Sequential(nn.Linear(3, 2, bias=False))
    model._source_shard_info = {}
    nn.init.ones_(model[0].weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
    trainer = SimpleNamespace(config=config, mesh=mesh, device=torch.device("cpu"), model=model,
                              _graph_train_fn=lambda model, x: model(x).sum(), hsdp_model_parts=[])
    BaseTrainer._build_graph_compiler(trainer)
    BaseTrainer._configure_fsdp_gradient_sync(trainer, 0, 1)
    trainer.graph_compiler.forward_backward(x=torch.full((1, 3), 1.0 + 2 * rank))
    weight = model[0].weight
    torch.testing.assert_close(weight.grad, torch.full_like(weight, 2.0), atol=0, rtol=0)
    optimizer.step()
    torch.testing.assert_close(weight, torch.full_like(weight, 0.75), atol=0, rtol=0)


def test_cp_joint_collectives_gloo() -> None:
    """Replay captures and compare every owner gradient to the eager transport."""
    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    try:
        rank, size = dist.get_rank(), dist.get_world_size()
        assert size == 2
        transport = {"values": torch.arange(rank * 8, (rank + 1) * 8).float().view(1, 4, 2),
                     "ids": torch.arange(rank * 4, (rank + 1) * 4).view(1, 4)}
        boundary = {"values": torch.arange(rank * 6 + 1, rank * 6 + 7).float().view(1, 3, 2)}
        for model, inputs, first_grad in (
                (_TransportModel(rank, size), transport, (574, 3328)[rank]),
                (_BoundaryModel(rank), boundary, (152, 559)[rank])):
            graph = trace_model_graph(model, _train_fn, inputs, dynamic=False)
            _check_collectives(graph)
            for step in range(3):
                current = {key: value + step for key, value in inputs.items()}
                _check_replay(graph, model, current, first_grad if step == 0 else None)
        _check_packed_replay(_RouterModel(rank), rank, ([0, 16], [0, 4, 12, 16], [0, 8, 16]))
        # Rank 1 retains 7, 0 and 4 halo rows, changing its KV width from 39 to 32 to 36.
        halo_batches = ([0, 12, 60, 64], [0, 16, 28, 32, 36, 60, 64], [0, 28, 64])
        _check_packed_replay(_HaloAttentionModel(rank), rank, halo_batches)
        _check_replica_update(rank)
        _check_async_prefix_gradient(rank)
        print(f"rank {rank}: CP collectives forward/backward replay PASS", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    test_cp_joint_collectives_gloo()
