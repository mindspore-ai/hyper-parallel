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
"""Native GDN Ulysses must preserve complete-sequence gradients and packed resets."""
from datetime import timedelta
import os

import torch
import torch.distributed as dist
import torch_npu

from hyper_parallel.components.ops import ops
from hyper_parallel.components.modules import GatedDeltaNet
import hyper_parallel as hp
from hyper_parallel.components.ops._linear_attention.gated_delta_net_ascendc import chunk_gated_delta_rule_ascendc
from hyper_parallel.distributed.context_parallel.collectives import (
    exchange_sequence_heads as _differentiable_all_to_all_shard,
)
from hyper_parallel.components.modules.attention.gated_delta_net.cp_gated_delta_net import ascendc_state_gdn
from hyper_parallel.components.modules.attention.linear_attention_utils.cp_state_exchange import NativeStateAllGather
from hyper_parallel.components.modules.attention.linear_attention_utils.parallel_layout import (
    split_linear_attention_mesh,
)
from hyper_parallel.components.modules.attention.linear_attention_utils.sequence_layout import PackedSequenceInfo
from tests.common.op_precision import assert_precision
from tests.torch.context_parallel._test_linear_tnd import _GDN, _assert_same, _bind_family, _execute, _isolation


def _core_inputs(tokens):
    """Fix effective inputs independently of backend norm and gate implementations."""
    generator = torch.Generator().manual_seed(17381)
    shape = (1, tokens, 96, 128)
    query, key = [torch.randn(shape, generator=generator) for _ in range(2)]
    query, key = [(value * torch.rsqrt(value.square().sum(-1, keepdim=True) + 1e-6)).bfloat16()
                  for value in (query, key)]
    value = (torch.randn(shape, generator=generator) * .2).bfloat16()
    gate = -(torch.rand(shape[:-1], generator=generator) * .015 + .005)
    beta = (torch.rand(shape[:-1], generator=generator) * .6 + .2).bfloat16()
    grad_output = (torch.randn(shape, generator=generator) * .1).bfloat16()
    return (query, key, value, gate, beta), grad_output


def _check_core(mesh, length, offsets):
    """Check native full-sequence output and all five gradients after Ulysses exchange."""
    rank, size = dist.get_rank(), dist.get_world_size()
    source, grad_output = _core_inputs(length * size)
    full = [value.npu().requires_grad_() for value in source]
    output, _ = chunk_gated_delta_rule_ascendc(*full, cu_seqlens=offsets)
    gradients = torch.autograd.grad(output, full, grad_output.npu())
    token_slice = slice(rank * length, (rank + 1) * length)
    expected = [value[:, token_slice].detach().cpu() for value in (output, *gradients)]
    del output, gradients, full
    local = [value[:, token_slice].npu().requires_grad_() for value in source]
    exchanged = [_differentiable_all_to_all_shard(value, mesh, split_dim=2, concat_dim=1) for value in local]
    output, _ = chunk_gated_delta_rule_ascendc(*exchanged, cu_seqlens=offsets)
    output = _differentiable_all_to_all_shard(output, mesh, split_dim=1, concat_dim=2)
    gradients = torch.autograd.grad(output, local, grad_output[:, token_slice].npu())
    for name, actual, reference in zip(("output", "q", "k", "v", "g", "beta"), (output, *gradients), expected):
        torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0,
                                   msg=lambda message, field=name: f"native full/Ulysses {field}: {message}")


def _check_layer(mesh, length):
    """Check projection views, raw gates, two metadata lifetimes and document isolation."""
    rank, size = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(451)
    model = _GDN(96, 128).float().npu()
    wrapper = _bind_family(GatedDeltaNet, mesh, module=model, state_backend="ascendc", ulysses_degree=None)
    local = (torch.randn(length, 32) * .05).bfloat16().npu()
    grad_output = (torch.randn(length, 32) * .01).bfloat16().npu()
    tails = (0, length + length // 2 + 1, 3 * length, size * length - 1, size * length)
    aligned = tuple(range(0, size * length + 1, length))
    inputs, gradients = [local, local * .75], [grad_output, grad_output * .5]
    expected = _execute(model, wrapper, inputs, gradients, [tails, aligned])
    actual = _execute(model, wrapper, inputs, gradients, [tails, aligned], live=True)
    _assert_same(actual, expected)
    _isolation(wrapper, local, grad_output, tails, rank, length)


def _state_output(inputs, state_mesh, ulysses_mesh, info, executor, packets):
    """Exercise differentiable head exchange around the native state adapter."""
    local_inputs, local_info = inputs, info
    if ulysses_mesh is not None:
        local_inputs = [_differentiable_all_to_all_shard(tensor, ulysses_mesh, split_dim=2, concat_dim=1)
                        for tensor in inputs]
        local_info = None if info is None else info.ulysses(ulysses_mesh.size(), ulysses_mesh.get_local_rank())
    output = ascendc_state_gdn(*local_inputs, cp_mesh=state_mesh, state_cp=executor, sequence_info=local_info,
                               p2p_head_chunks=packets)
    if ulysses_mesh is not None:
        output = _differentiable_all_to_all_shard(output, ulysses_mesh, split_dim=1, concat_dim=2)
    return output


def _check_state_core(mesh: object, length: int, degree: int = 1, batch: int = 1) -> None:
    """Check compact GVA, true resets, packet relay against native CP1."""
    rank, size = dist.get_rank(), dist.get_world_size()
    generator = torch.Generator().manual_seed(11251)
    source = [torch.randn(batch, size * length, heads, 128, generator=generator).bfloat16()
              for heads in (4, 4, 12)]
    source += [-torch.rand(batch, size * length, 12, generator=generator) * .02,
               torch.randn(batch, size * length, 12, generator=generator).sigmoid()]
    grad_output = torch.randn(source[2].shape, generator=generator).bfloat16().npu() * .1
    state_mesh, ulysses_mesh = mesh, None
    if degree > 1:
        hybrid = split_linear_attention_mesh(mesh, degree, ("gdn_state_test", "gdn_ulysses_test"))
        state_mesh, ulysses_mesh = hybrid["gdn_state_test"], hybrid["gdn_ulysses_test"]
    gather = NativeStateAllGather(state_mesh.get_group(), state_mesh.get_local_rank(), state_mesh.size())
    shard = slice(rank * length, (rank + 1) * length)
    cases = (None,) if batch > 1 else (None, (0, 65, length + 113, 2 * length, 3 * length + 67, size * length))
    for offsets in cases:
        inputs = [tensor.npu().requires_grad_() for tensor in source]
        output, _ = chunk_gated_delta_rule_ascendc(*inputs, use_qk_l2norm_in_kernel=True, cu_seqlens=offsets)
        gradients = torch.autograd.grad(output, inputs, grad_output)
        expected = [tensor[:, shard].detach().clone() for tensor in (output, *gradients)]
        del output, gradients, inputs
        inputs = [tensor[:, shard].npu().requires_grad_() for tensor in source]
        info = None if offsets is None else PackedSequenceInfo(offsets, rank * length, (rank + 1) * length)
        reference = None
        for executor, packets in ((None, 1), (None, 4), (gather, 1)):
            output = _state_output(inputs, state_mesh, ulysses_mesh, info, executor, packets)
            gradients = torch.autograd.grad(output, inputs, grad_output[:, shard].contiguous())
            actual = [tensor.detach() for tensor in (output, *gradients)]
            if reference is None:
                reference = [tensor.clone() for tensor in actual]
            for index, (tensor, full, base) in enumerate(zip(actual, expected, reference)):
                assert_precision(tensor, full, dtype=torch.bfloat16, backward=index > 0,
                                 label=f"GDN state CP output/gradient {index}")
                torch.testing.assert_close(tensor, base, rtol=0, atol=0,
                                           msg=f"GDN packets differ for output/gradient {index}")
        del expected, inputs, reference, output, gradients, actual


def test_gdn_ascendc_ulysses() -> None:
    """Qualify dense/TND native core and packed full-layer checkpoint ownership."""
    torch.set_num_threads(1)
    torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
    torch.npu.matmul.allow_hf32 = False
    torch.npu.config.allow_internal_format = False
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("hccl", timeout=timedelta(seconds=600))
    previous = ops.get_backends()
    try:
        ops.set_backends({"gdn": "ascendc", "causal_conv1d": "ascendc"})
        size = dist.get_world_size()
        mesh = hp.init_device_mesh("npu", (size,), mesh_dim_names=("cp",))
        length = 4096
        _check_core(mesh, length, None)
        _check_core(mesh, length, (0, length + 1, 2 * length + 63, size * length - 1, size * length))
        _check_layer(mesh, length)
        _check_state_core(mesh, length)
        _check_state_core(mesh, length, degree=2)
        _check_state_core(mesh, length, batch=2)
    finally:
        ops.set_backends(previous)
        dist.destroy_process_group()
