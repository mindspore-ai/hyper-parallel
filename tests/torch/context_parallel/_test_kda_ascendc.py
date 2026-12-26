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
"""Native dense/TND Ulysses must preserve resets, gradients and saved calls."""
from __future__ import annotations
from datetime import timedelta
import os

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint
import torch_npu

import hyper_parallel as hp
from hyper_parallel.components.ops import ops
from hyper_parallel.core.activation_memory import checkpoint as hp_checkpoint
from hyper_parallel.components.ops._linear_attention.kimi_delta_attention_ascendc import ascendc_chunk_kda
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import (
    PackedSequenceInfo,
)
from hyper_parallel.components.modules.attention.kimi_delta_attention import KimiDeltaAttention
from tests.torch.context_parallel._test_linear_tnd import (
    _assert_protocol_compatible, _assert_same, _bind_family, _execute, _isolation,
)


def _projected_core(mesh, *, heads=8, **options):
    """Exercise the bound family core stage without paying for projections in this operator test."""
    layer = _bind_family(KimiDeltaAttention, mesh, hidden_size=32, num_heads=heads, **options)

    def call(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
             gate: torch.Tensor, beta: torch.Tensor, *, a_log: torch.Tensor, dt_bias: torch.Tensor,
             sequence_info: PackedSequenceInfo | None) -> torch.Tensor:
        """Preserve flat input rank while invoking the real projected stage.

        Args:
            query: Head-major raw queries.
            key: Head-major raw keys.
            value: Head-major values.
            gate: Raw gate logits or output-gate values for this stage.
            beta: Activated delta-rule update weights.
        """
        flat = query.ndim == 3
        inputs = (query, key, value, gate, beta)
        if flat:
            inputs = tuple(tensor.unsqueeze(0) for tensor in inputs)
        output = layer.run_state_core(inputs, sequence_info, a_log, dt_bias)
        return output.squeeze(0) if flat else output

    return call


def _local_core_inputs(full, rank, offsets):
    """Build differentiable rank-local inputs and their packed metadata."""
    local = [(value[:, rank * 4096:(rank + 1) * 4096] if index < 5 else value)
             .detach().clone().requires_grad_() for index, value in enumerate(full)]
    info = None if offsets is None else PackedSequenceInfo(offsets, rank * 4096, (rank + 1) * 4096)
    if info is not None:
        local = [value.squeeze(0) if index < 5 else value for index, value in enumerate(local)]
    return local, info


def _check_core(mesh, offsets):
    """Compare the two public Ulysses core entries to one native complete sequence."""
    size, rank = dist.get_world_size(), dist.get_rank()
    torch.manual_seed(83)
    shape = (1, 4096 * size, 4, 128)
    source = [torch.randn(shape).bfloat16() for _ in range(4)]
    source += [torch.randn(shape[:-1]).bfloat16(), torch.zeros(4), torch.full((4, 128), -5.)]
    full = [value.npu().requires_grad_() for value in source]
    grad_output = torch.randn(shape).bfloat16().npu()
    expected = ascendc_chunk_kda(*full[:5], a_log=full[5], dt_bias=full[6], cu_seqlens=offsets)
    expected_grads = torch.autograd.grad(expected, full, grad_output)
    local, info = _local_core_inputs(full, rank, offsets)
    executor = _projected_core(mesh, heads=4, ulysses_degree=size, state_backend="ascendc")

    def run(*values: torch.Tensor) -> torch.Tensor:
        """Preserve packed metadata through non-reentrant checkpoint replay."""
        return executor(*values[:5], a_log=values[5], dt_bias=values[6], sequence_info=info)

    seed = grad_output[:, rank * 4096:(rank + 1) * 4096].contiguous()
    if info is not None:
        seed = seed.squeeze(0)
    for checkpointed in (False, True):
        actual = checkpoint(run, *local, use_reentrant=False) if checkpointed else run(*local)
        grads = torch.autograd.grad(actual, local, seed)
        reference_output = expected[:, rank * 4096:(rank + 1) * 4096]
        torch.testing.assert_close(actual, reference_output.squeeze(0) if info else reference_output, rtol=0, atol=0)
        for index, (grad, reference) in enumerate(zip(grads, expected_grads)):
            if index < 5:
                reference = reference[:, rank * 4096:(rank + 1) * 4096]
                if info is not None:
                    reference = reference.squeeze(0)
            else:
                dist.all_reduce(grad)
            torch.testing.assert_close(grad, reference, rtol=0, atol=0)


def _check_layer(mesh):
    """Exercise packed ShortConv, parameter views and two checkpointed live calls."""
    size, rank = dist.get_world_size(), dist.get_rank()
    torch.manual_seed(83)
    model = KimiDeltaAttention(hidden_size=32, num_heads=4, conv_kernel_size=4).float().npu()
    wrapper = _bind_family(KimiDeltaAttention, mesh, module=model, state_backend="ascendc", ulysses_degree=size)
    local = (torch.randn(4096, 32)*.05).bfloat16().npu()
    do = torch.randn_like(local)*.01
    offsets = (0, 4097, 4096*size-1, 4096*size)
    aligned = tuple(range(0, 4096*size+1, 4096))
    inputs, gradients = [local, local*.75], [do, do*.5]
    expected = _execute(model, wrapper, inputs, gradients, [offsets, aligned])
    actual = _execute(model, wrapper, inputs, gradients, [offsets, aligned], live=True)
    _assert_same(actual, expected)
    _isolation(wrapper, local, do, offsets, rank, 4096)


def test_kda_ascendc_ulysses() -> None:
    """Check dense/packed core parity and the complete packed layer lifecycle."""
    torch.set_num_threads(1)
    torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
    torch.npu.config.allow_internal_format = False
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("hccl", timeout=timedelta(seconds=300))
    previous = ops.get_backends()
    try:
        ops.set_backends({"kda": "ascendc", "causal_conv1d": "ascendc"})
        size = dist.get_world_size()
        mesh = hp.init_device_mesh("npu", (size,), mesh_dim_names=("cp",))
        _check_core(mesh, None)
        _check_core(mesh, (0, 4097, 4096*size-1, 4096*size))
        _check_layer(mesh)
    finally:
        ops.set_backends(previous)
        dist.destroy_process_group()


def _check_dense_halo_layer(mesh):
    """A CP cut must preserve dense ShortConv history and its backward gradients."""
    torch.manual_seed(83)
    model = KimiDeltaAttention(hidden_size=32, num_heads=4, conv_kernel_size=4).float().npu()
    local = (torch.randn(1, 4096, 32) * .05).bfloat16().npu()
    do = torch.randn_like(local) * .01
    offsets = (0, 4096 * mesh.size())
    for method in ("p2p", "allgather", "recursive_doubling"):
        wrapper = _bind_family(KimiDeltaAttention, mesh, module=model, state_backend="ascendc", state_cp_method=method)
        expected = _execute(model, wrapper, [local], [do], [offsets])
        actual = _execute(model, wrapper, [local], [do], [None])
        _assert_same(actual, expected, exact=False)


def _check_dense_batch_state(mesh):
    """Keep samples independent across native summaries, head packets and replay."""
    torch.manual_seed(1271 + mesh.get_local_rank())
    shape = (2, 4097, 6, 128)
    source = [torch.randn(shape).bfloat16().npu() for _ in range(4)]
    source += [(torch.randn(shape[:-1]) - 1).bfloat16().npu(),
               torch.zeros(6, device="npu"), torch.full((6, 128), -4., device="npu")]
    do = torch.randn_like(source[0]) * .1
    for method, packets in (("p2p", 3), ("allgather", 1)):
        executor = _projected_core(mesh, heads=6, state_backend="ascendc", ulysses_degree=1,
                                   state_cp_method=method, p2p_head_chunks=packets,
                                   reuse_cp_state_on_recompute=True)

        def call(*values, bound_executor=executor):
            return bound_executor(*values[:5], a_log=values[5], dt_bias=values[6], sequence_info=None)

        results = []
        for mode in ("samples", "batch", "checkpoint"):
            values = [tensor.detach().clone().requires_grad_() for tensor in source]
            with torch.autocast("npu", dtype=torch.bfloat16):
                if mode == "samples":
                    output = torch.cat([call(*(tensor[index:index + 1] if pos < 5 else tensor
                                               for pos, tensor in enumerate(values))) for index in range(2)])
                elif mode == "checkpoint":
                    output = hp_checkpoint(call, *values)
                else:
                    output = call(*values)
            gradients = torch.autograd.grad(output, values, do)
            for gradient in gradients[-2:]:
                dist.all_reduce(gradient)
            results.append({str(index): tensor.detach().cpu()
                            for index, tensor in enumerate((output, *gradients))})
        _assert_same(results[1], results[0], exact=False)
        _assert_same(results[2], results[1])


def test_kda_ascendc_state() -> None:
    """Compare native state protocols and Ulysses hybrids on the same packed input."""
    torch.set_num_threads(1)
    torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
    torch.npu.config.allow_internal_format = False
    torch.npu.matmul.allow_hf32 = False
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("hccl", timeout=timedelta(seconds=300))
    previous = ops.get_backends()
    try:
        ops.set_backends({"kda": "ascendc", "causal_conv1d": "ascendc"})
        size, rank = dist.get_world_size(), dist.get_rank()
        if size != 4:
            raise ValueError("The native state CP regression requires four ranks.")
        mesh = hp.init_device_mesh("npu", (size,), mesh_dim_names=("cp",))
        _check_dense_batch_state(mesh)
        torch.manual_seed(913 + rank)
        shape = (1, 4096, 8, 128)
        source = [torch.randn(shape).bfloat16().npu() for _ in range(4)]
        source += [(torch.randn(shape[:-1]) - 3).bfloat16().npu(),
                   torch.zeros(8, device="npu"), torch.full((8, 128), -10., device="npu")]
        do = torch.randn_like(source[0]) * .1
        info = PackedSequenceInfo((0, 17, 4127, 8192, 8257, 12295, 16384), rank * 4096, (rank + 1) * 4096)

        def run(executor: nn.Module) -> dict[str, torch.Tensor]:
            """Compare local gradients and CP-reduced shared parameter gradients.

            Args:
                executor: Public core wrapper selecting one state protocol.
            """
            local = [tensor.detach().clone().requires_grad_() for tensor in source]
            with torch.autocast("npu", dtype=torch.bfloat16):
                output = executor(*local[:5], a_log=local[5], dt_bias=local[6], sequence_info=metadata)
            gradients = torch.autograd.grad(output, local, do)
            for gradient in gradients[-2:]:
                dist.all_reduce(gradient)
            return {str(index): tensor.detach().cpu() for index, tensor in enumerate((output, *gradients))}

        for metadata in (None, info):
            for degree in (1, 2):
                reference = run(_projected_core(
                    mesh, state_backend="ascendc", ulysses_degree=degree, state_cp_method="allgather"))
                methods = ("p2p", "grouped_allgather_p2p", "recursive_doubling") if degree == 1 else (
                    "p2p", "recursive_doubling")
                for method in methods:
                    executor = _projected_core(
                        mesh, state_backend="ascendc", ulysses_degree=degree, state_cp_method=method,
                        allgather_group_size=2 if method == "grouped_allgather_p2p" else 1)
                    actual = run(executor)
                    if method == "recursive_doubling":
                        _assert_protocol_compatible(actual, reference)
                    else:
                        _assert_same(actual, reference, exact=False)
        _check_dense_halo_layer(mesh)
    finally:
        ops.set_backends(previous)
        dist.destroy_process_group()
