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
"""Compare neighbor SWA and its adjoint against an independently masked full sequence."""

from copy import deepcopy
from datetime import timedelta
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from hyper_parallel.components import ops as operators
from hyper_parallel.components.modules import GatedGroupedQueryAttention, GatedMultiLatentAttention
from hyper_parallel.components.modules.attention.grouped_query_attention.cp_grouped_query_attention import (
    CPGroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.attention.grouped_query_attention.grouped_query_attention import (
    GroupedQueryAttentionModule,
)
from hyper_parallel.components.modules.attention.multi_latent_attention.cp_multi_latent_attention import (
    MLADimensions,
)
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.distributed.context_parallel.window_attention import NeighborGroup, launch_window, window_plan
from tests.common.mla_cp_utils import TestCPMesh, make_cp_mla, make_mla, position_embeddings
from tests.common.op_precision_sequence import _dense_attention


def _models(device, kind, backend, window, overlap):
    mesh = TestCPMesh(group=dist.group.WORLD)
    native = backend.endswith("_native")
    backend = backend.removesuffix("_native")
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    if kind in ("gated_gqa", "gated_mla"):
        factory = GatedGroupedQueryAttention if kind == "gated_gqa" else GatedMultiLatentAttention
        dim = 64 if device.type == "npu" else 4
        config = SimpleNamespace(
            hidden_size=4 * dim, num_attention_heads=4, num_key_value_heads=2, head_dim=dim,
            q_lora_rank=32, kv_lora_rank=32, qk_nope_head_dim=2 * dim, qk_rope_head_dim=dim, v_head_dim=2 * dim,
            dtype=dtype, sliding_window=window, swa_a2av_native=native,
        )
        if kind == "gated_gqa":
            config.v_head_dim = dim
            options = {"kv_cp_size": mesh.size(), "kv_cp_strategy": backend, "cp_comm_overlap": overlap}
        else:
            options = {"strategy": "latent_kv_head", "ulysses_degree": 1, "kv_exchange": backend,
                       "overlap": overlap}
        reference = factory(config=config)
        parallel = factory(config=config, context={"cp_size": mesh.size()}, **options)
        parallel.load_state_dict(reference.state_dict())
        parallel.bind_parallel(SimpleNamespace(cp_context=CPContext(mesh)))
    elif kind in ("fused", "separate"):
        dim = 4 if device.type == "cpu" else 64
        config = SimpleNamespace(
            hidden_size=4 * dim, num_attention_heads=4, num_key_value_heads=1 if kind == "fused" else 2,
            head_dim=dim, dtype=dtype, sliding_window=window, kv_cp_size=mesh.size(),
            kv_cp_strategy=backend, cp_comm_overlap=overlap, swa_a2av_native=native,
        )
        reference = GroupedQueryAttentionModule(config=config, fuse_qkv=kind == "fused")
        parallel = CPGroupedQueryAttentionModule(config=config, fuse_qkv=kind == "fused")
        parallel.load_state_dict(reference.state_dict())
        parallel.bind_parallel(SimpleNamespace(cp_context=CPContext(mesh)))
    else:
        dims = MLADimensions(4, 32, 32, 128, 64, 128) if device.type == "npu" else None
        reference = make_mla(dims, dtype=dtype, bias=False)
        reference.config.swa_a2av_native = native
        reference.sliding_window = window
        dim = reference.qk_rope_head_dim
        parallel = make_cp_mla(deepcopy(reference), mesh, kind, ulysses_degree=1, kv_exchange=backend, overlap=overlap)
    reference.attention_interface = _dense_attention
    return reference.to(device), parallel.to(device), dim


def _compare(device, kind, backend, ends, *, window=5, ranges=None, overlap=True, recompute=False):
    torch.manual_seed(93)
    reference, parallel, dim = _models(device, kind, backend, window, overlap)
    width = 32
    length = width // dist.get_world_size()
    start = length * dist.get_rank()
    section = slice(start, start + length)
    batch = len(ranges) if ranges else 1
    dtype = reference.o_proj.weight.dtype
    hidden = torch.randn(batch, width, reference.o_proj.out_features).to(device, dtype).requires_grad_()
    grad = torch.randn(hidden.shape).to(device, dtype)
    part = hidden[:, section].detach().clone().requires_grad_()
    positions = position_embeddings(batch * width, dim, {"actual_seq_len": ends}, dtype=dtype, device=device)
    positions = tuple(x.reshape(batch, width, dim) for x in positions)
    arguments = {"actual_seq_len": ends, "position_embeddings": tuple(x[:, section] for x in positions)}
    # In the full reference each padded span is its own document, with zero upstream loss.
    ref_ends = set(ends or ())
    valid = torch.ones((batch, width, 1), dtype=torch.bool, device=device)
    if ranges:
        arguments["window_valid_ranges"] = ranges
        for index, (lo, hi) in enumerate(ranges):
            valid[index, :lo] = False
            valid[index, hi:] = False
            ref_ends.update(index * width + val for val in (lo, hi, width) if val)
    expected = reference(hidden, position_embeddings=positions, actual_seq_len=tuple(sorted(ref_ends)) or None)[0]
    expected = expected.masked_fill(~valid, 0)
    expected.backward(grad)
    if recompute:
        result = checkpoint(parallel, part, use_reentrant=False, **arguments)[0]
    else:
        result = parallel(part, **arguments)[0]
    result.backward(grad[:, section])
    tol = 5e-5 if device.type == "cpu" else 0.08

    def check(name: str, actual: torch.Tensor, target: torch.Tensor) -> None:
        """Report the family, transport and failing tensor together.

        Args:
            name: Identity of the compared tensor.
            actual: Distributed result.
            target: Reference result.
        """
        torch.testing.assert_close(actual, target, atol=tol, rtol=tol,
                                   msg=lambda msg: f"{kind} {backend} {name}: {msg}")

    check("output", result, expected[:, section])
    check("dX", part.grad, hidden.grad[:, section])
    params = dict(reference.named_parameters())
    for name, parameter in parallel.named_parameters():
        reduced = parameter.grad.float().clone()
        dist.all_reduce(reduced)
        check(name, reduced, params[name].grad.float())


def _check_compiled_exchange():
    """A frozen route must keep its variable-split collective and reverse inside the graph."""
    size, rank = dist.get_world_size(), dist.get_rank()
    group = NeighborGroup(TestCPMesh(group=dist.group.WORLD), native_a2av=True)
    plan = window_plan((), 1, 4, size, rank, 3)

    def exchange(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Trace the joint K/V transfer and its first consumer.

        Args:
            k: Local key rows.
            v: Local value rows.
        """
        left, right = launch_window(plan, (k, v), group, "window_a2av").wait()
        return left + right

    compiled = torch.compile(exchange, backend="aot_eager", fullgraph=True)
    source = torch.arange(4 * size, dtype=torch.float32).reshape(1, -1, 1)
    local = source.chunk(size, 1)[rank].clone().requires_grad_()
    output = compiled(local, local)
    output.sum().backward()
    expected = source[:, max(0, 4 * rank - 2):4 * (rank + 1)] * 2
    torch.testing.assert_close(output, expected)
    grad = torch.full_like(local, 2)
    if rank < size - 1:
        grad[:, -2:] *= 2
    torch.testing.assert_close(local.grad, grad)


def _run(device):
    dist.init_process_group("gloo" if device.type == "cpu" else "hccl", timeout=timedelta(seconds=120))
    try:
        if device.type == "cpu":
            _check_compiled_exchange()
        for backend in ("window_a2av", "window_a2av_native", "window_p2p"):
            for kind in ("gated_gqa", "gated_mla"):
                _compare(device, kind, backend, (5, 18, 32), recompute=True)
                _compare(device, kind, backend, (9, 24, 32), ranges=((2, 29),), overlap=False)
            _compare(device, "fused", backend, (5, 18, 32), recompute=True)
            _compare(device, "separate", backend, (5, 16, 24, 32), overlap=False)
            _compare(device, "fused", backend, None, window=1)
            _compare(device, "separate", backend, None, ranges=((0, 16),))
            _compare(device, "fused", backend, (5, 18, 32, 40, 55, 64), ranges=((3, 19), (10, 31)))
            _compare(device, "latent_kv_head", backend, (5, 18, 32))
            _compare(device, "latent_kv_head", backend, None, ranges=((2, 16),))
            _compare(device, "expanded_ulysses", backend, None, ranges=((0, 0), (10, 31)))
            _compare(device, "expanded_ulysses", backend, (5, 18, 32), overlap=False)
    finally:
        dist.destroy_process_group()
        clear_device_mesh_cache()


def test_window_attention_gloo() -> None:
    """Run independent FP32 full-sequence references with real Gloo collectives."""
    _run(torch.device("cpu"))


def test_window_attention_npu() -> None:
    """Check BF16 HCCL, TND band masks, unequal widths and GQA head sharing."""
    index = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(index)
    operators.ops.set_backends({"attention": "torch_npu"})
    _run(torch.device("npu", index))
