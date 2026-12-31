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
"""Real-process RD checks against an independent ordered FP64 recurrence."""
from datetime import timedelta
import importlib
import os

import torch
import torch.distributed as dist

import hyper_parallel as hp
from hyper_parallel.components.modules.attention.kimi_delta_attention.cp_kimi_delta_attention import (
    build_kda_state_cp,
)


def _assert_boundary(actual, expected):
    """Compare both relative and absolute error with the independent FP64 result."""
    delta = actual.cpu().double() - expected
    if not torch.isfinite(actual).all() or delta.norm() > 1e-6 * expected.norm() + 1e-12:
        raise AssertionError("RD boundary differs from the independent FP64 recurrence")
    if delta.abs().max() > 2e-6:
        raise AssertionError("RD absolute boundary error exceeds 2e-6")


def _check_autocast_forward(protocol, inputs, outputs):
    """Check autocast restores the caller context and preserves entries and caches."""
    with torch.autocast(device_type="npu", dtype=torch.bfloat16):
        autocast_outputs = [protocol.forward(*values) for values in inputs]
        if not torch.is_autocast_enabled("npu"):
            raise AssertionError("RD must restore the caller's autocast context")
    for (state, cache), (reference, reference_cache) in zip(autocast_outputs, outputs):
        if len(cache) != len(reference_cache):
            raise AssertionError("Autocast changed the invocation cache layout")
        for value, expected in zip((state, *cache), (reference, *reference_cache)):
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
    return autocast_outputs


def _check(mesh, device, group_size=1, *, method="recursive_doubling", exchange="alltoall", heads=48):
    """Check B2 maps, nested autocast, reverse live calls and compact caches."""
    rank, size = mesh.get_local_rank(), mesh.size()
    generator = torch.Generator().manual_seed(724 + sum(mesh.rank_list))
    shape = (size, 2, heads, 128, 128)
    matrices = torch.randn(shape, generator=generator) * .003 + .9 * torch.eye(128)
    states = torch.randn(shape, generator=generator) * .01
    gradients = torch.randn(shape, generator=generator) * .01
    invocation_maps = [matrices, matrices * .95]
    if size > 1:
        # A true document reset removes the dependence across this interval.
        invocation_maps[1][size // 2].zero_()
    protocol = build_kda_state_cp(mesh, method, 1, summary_group_size=group_size, summary_exchange=exchange)
    if group_size == 1 and method == "recursive_doubling":
        # Match flat RD initialization at module binding before the first batched P2P.
        protocol.initialize_group()
    inputs = [((states[rank] * (1 + step)).to(device), invocation_maps[step][rank].to(device))
              for step in range(2)]
    outputs = [protocol.forward(*values) for values in inputs]
    autocast_outputs = _check_autocast_forward(protocol, inputs, outputs)
    for step in (1, 0):
        output, cache = outputs[step]
        snapshots = [tensor.clone() for tensor in cache]
        gradient = gradients[rank].to(device).contiguous()
        actual = protocol.backward(gradient, cache)
        with torch.autocast(device_type="npu", dtype=torch.bfloat16):
            autocast_actual = protocol.backward(gradient, autocast_outputs[step][1])
            if not torch.is_autocast_enabled("npu"):
                raise AssertionError("RD backward must restore the caller's autocast context")
        torch.testing.assert_close(autocast_actual, actual, rtol=0, atol=0)
        expected = torch.zeros_like(states[0], dtype=torch.float64)
        adjoint = torch.zeros_like(expected)
        maps = invocation_maps[step]
        for index in range(rank):
            expected = maps[index].double() @ expected + (states[index] * (1 + step)).double()
        for index in range(size - 1, rank, -1):
            adjoint = gradients[index].double() + maps[index].double().transpose(-1, -2) @ adjoint
        _assert_boundary(output, expected)
        _assert_boundary(actual, adjoint)
        for before, after in zip(snapshots, cache):
            torch.testing.assert_close(before, after, atol=0, rtol=0)
            if after.untyped_storage().nbytes() != after.numel() * after.element_size():
                raise AssertionError("RD cache retains an oversized producer allocation")


def _run():
    """Run the NPU protocol on the world mesh and an interleaved DP subgroup."""
    torch.set_num_threads(1)
    torch_npu = importlib.import_module("torch_npu")
    torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
    torch.npu.matmul.allow_hf32 = False
    torch.npu.config.allow_internal_format = False
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    size = dist.get_world_size()
    root = hp.init_device_mesh("npu", (size,), mesh_dim_names=("cp",))
    _check(root, "npu")
    if size == 8:
        _check(root, "npu", 2)  # Multiple outer distances.
        _check(root, "npu", 4, heads=3)  # Empty owner still participates in both local collectives.
        _check(root, "npu", 2, method="allgather", exchange="allgather", heads=3)
        _check(root, "npu", 8)
    if size % 2 == 0:
        root = hp.init_device_mesh("npu", (size // 2, 2), mesh_dim_names=("cp", "dp"))
        _check(root["cp"], "npu")
    dist.barrier()
    dist.destroy_process_group()


def test_kda_rd_boundary_npu():
    """Check NPU epilogues, public transport and invocation cache ownership."""
    _run()


if __name__ == "__main__":
    _run()
