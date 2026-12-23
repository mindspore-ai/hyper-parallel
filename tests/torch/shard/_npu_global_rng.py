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
"""Compare every shard against independent slices of a native single-device draw."""

import itertools
import math
import os

import pytest
import torch
import torch.distributed as dist
from torch import nn

import hyper_parallel as hp


def _meshes():
    if not hasattr(torch, "npu") or not torch.npu.get_device_name(0).startswith("Ascend950"):
        pytest.skip("Requires Ascend 950")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    if not dist.is_initialized():
        dist.init_process_group("hccl")
    world = dist.get_world_size()
    return (hp.init_device_mesh("npu", (world,), mesh_dim_names=("tp",)),
            hp.init_device_mesh("npu", (2, world // 2), mesh_dim_names=("dp", "tp")))


def _shape(byte_count, dtype, ndim):
    bits = (byte_count // dtype.itemsize).bit_length() - 1
    return tuple(1 << (bits // ndim + int(axis < bits % ndim)) for axis in range(ndim))


def _layouts(ndim, meshes):
    for depth, mesh in enumerate(meshes, 1):
        for axes in itertools.product(range(ndim), repeat=depth):
            yield mesh, axes


def _slice(full, mesh, axes):
    # Independent oracle. Do not reuse the production Layout -> global index calculation.
    for dim, axis in enumerate(axes):
        full = torch.tensor_split(full, mesh.size(dim), dim=axis)[mesh.get_coordinate()[dim]]
    return full


def _materialize(shape, dtype, mesh, axes):
    meta = hp.distribute_tensor(torch.empty(shape, dtype=dtype, device="meta"), mesh, [hp.Shard(i) for i in axes])
    local = torch.empty_like(meta.to_local(), device="npu")
    return hp.DTensor.from_local_with_layout(local, meta.layout, shape=shape)


def _check_bits(result, expected, label):
    assert result.shape == expected.shape, f"{label} actual={result.shape} expected={expected.shape}"
    assert result.dtype == expected.dtype, f"{label} actual={result.dtype} expected={expected.dtype}"
    raw = torch.int32 if result.element_size() == 4 else torch.int16
    # Bound comparison workspace and compare signed zeros by their integer bits.
    step = max(1, (2**28 // result.element_size()) // math.prod(result.shape[1:]))
    for start in range(0, result.size(0), step):
        actual = result[start:start + step].contiguous().view(raw)
        target = expected[start:start + step].contiguous().view(raw)
        assert torch.equal(actual, target), f"{label} bit mismatch at rows [{start}, {start + step})"


def _draw(op, tensor):
    if op == "dropout":
        tensor.fill_(1.)
        return nn.Dropout(0.3)(tensor)
    if op == "randint_like":
        return torch.randint_like(tensor, -3, 97)
    if op == "tensor_uniform":
        return tensor.uniform_(-0.815, 0.734)
    if op == "normal_":
        return nn.init.normal_(tensor, 0.13, 0.02)
    if op in ("rand_like", "randn_like"):
        return getattr(torch, op)(tensor)
    return getattr(nn.init, op)(tensor)


def _compare(meshes, shape, dtype, op):
    torch.npu.manual_seed(1234)
    torch.rand(17, device="npu")
    initial = torch.npu.get_rng_state()
    reference = _draw(op, torch.empty(shape, device="npu", dtype=dtype))
    after = torch.npu.get_rng_state()
    next_values = torch.rand(257, device="npu")
    count = 0
    for mesh, axes in _layouts(len(shape), meshes):
        label = f"rank={dist.get_rank()} {shape} {axes} {dtype} {op}"
        shard = _materialize(shape, dtype, mesh, axes)
        torch.npu.set_rng_state(initial)
        result = _draw(op, shard)
        state = torch.npu.get_rng_state()
        assert torch.equal(state, after), f"{label} actual state={state} expected={after}"
        _check_bits(torch.rand(257, device="npu"), next_values, label)
        _check_bits(result.to_local(), _slice(reference, mesh, axes), label)
        count += 1
        del shard, result
    return count


def _matrix(meshes, sizes, dtypes):
    hp.manual_seed(1234, meshes[0], global_rng=True)
    ops = ("uniform_", "normal_", "kaiming_uniform_", "rand_like", "randn_like",
           "randint_like", "dropout", "tensor_uniform")
    total = 0
    for byte_count, dtype, ndim in itertools.product(sizes, dtypes, range(1, 6)):
        shape = _shape(byte_count, dtype, ndim)
        for op in ops:
            if op == "kaiming_uniform_" and ndim == 1:
                # PyTorch defines fan-in/fan-out only for matrices and higher ranks.
                with pytest.raises(ValueError):
                    nn.init.kaiming_uniform_(torch.empty(shape, dtype=dtype, device="npu"))
                for mesh, axes in _layouts(ndim, meshes):
                    with pytest.raises(ValueError):
                        nn.init.kaiming_uniform_(_materialize(shape, dtype, mesh, axes))
                continue
            total += _compare(meshes, shape, dtype, op)
        if dist.get_rank() == 0:
            print(f"PASS bytes={byte_count} dtype={dtype} shape={shape} cumulative={total}", flush=True)
    dist.barrier()
    return total


def test_global_rng_matrix():
    """Test single and ordered double sharding on all dimensions of 1D through 5D tensors."""
    meshes = _meshes()
    try:
        count = _matrix(meshes, [2**18], [torch.float32, torch.float16, torch.bfloat16])
        assert count == 1674, f"actual={count} expected=1674"
    finally:
        dist.destroy_process_group()


def test_global_rng_large():
    """Exercise 64 MiB, 1 GiB and 16 GiB global tensors, including native split blocks."""
    meshes = _meshes()
    try:
        count = _matrix(meshes, [2**26, 2**30, 2**34], [torch.float32, torch.float16, torch.bfloat16])
        assert count == 5022, f"actual={count} expected=5022"
    finally:
        dist.destroy_process_group()


def _explicit_coordinates():
    seed = 2**63 + 123
    before = torch.npu.get_rng_state()
    for distribution in ("uniform", "normal"):
        generator = torch.Generator(device="npu").manual_seed(seed)
        generator.set_offset(64)
        reference = torch.empty(638976 + 256, device="npu")
        getattr(reference, distribution + "_")(generator=generator)
        output = torch.empty(257, device="npu", requires_grad=True)
        version = output._version
        result = hp.philox_(output, seed=seed, offset=64, thread_idx=159743, lane=3, distribution=distribution)
        assert result is output
        assert output._version == version + 1
        _check_bits(output.detach(), reference[-257:], distribution)
    assert torch.equal(before, torch.npu.get_rng_state())


def _factories(mesh):
    shape = (13, 17)
    initial = torch.npu.get_rng_state()
    reference = torch.Generator(device="npu").manual_seed(987)
    actual = torch.Generator(device="npu").manual_seed(987)
    for axes in ((0, 1), (1, 0), (1, 1)):
        placements = [hp.Shard(axis) for axis in axes]
        meta = hp.rand(shape, mesh, placements, device="meta")
        assert meta.to_local().is_meta
        for name in ("rand", "randn"):
            full = getattr(torch, name)(shape, generator=reference, device="npu")
            shard = getattr(hp, name)(shape, mesh, placements, generator=actual, requires_grad=True)
            assert shard.requires_grad and shard.shape == shape
            _check_bits(shard.to_local().detach(), _slice(full, mesh, axes), (axes, name))
            assert torch.equal(actual.get_state(), reference.get_state())
    assert torch.equal(initial, torch.npu.get_rng_state())


def _rounding_and_empty_shards(mesh):
    axes = (0, 1)
    shape = (1, 1025)
    for dtype, high in ((torch.bfloat16, 300), (torch.float16, 3312)):
        # A cast of high - 1 rounds to high. Native randint adjusts its exclusive bound.
        full = torch.empty(shape, dtype=dtype, device="npu")
        shard = _materialize(shape, dtype, mesh, axes)
        state = torch.npu.get_rng_state()
        expected = torch.randint_like(full, 24, high)
        after = torch.npu.get_rng_state()
        torch.npu.set_rng_state(state)
        actual = torch.randint_like(shard, 24, high)
        _check_bits(actual.to_local(), _slice(expected, mesh, axes), dtype)
        assert torch.equal(torch.npu.get_rng_state(), after)


def _linear_reset(mesh):
    # Only rank 0 initializes a full reference. Scatter and reassemble both weights and biases.
    shape = (256, 512)
    hp.manual_seed(628, mesh, global_rng=True)
    ref = nn.Linear(shape[1], shape[0], device="npu" if dist.get_rank() == 0 else "meta")
    layer = nn.Linear(shape[1], shape[0], device="meta")
    layouts = {"weight": [hp.Shard(1), hp.Shard(0)], "bias": [hp.Replicate(), hp.Shard(0)]}
    for name, placements in layouts.items():
        meta = hp.distribute_tensor(layer.get_parameter(name), mesh, placements)
        storage = torch.empty_like(meta.to_local(), device="npu")
        shard = hp.DTensor.from_local_with_layout(storage, meta.layout, shape=meta.shape)
        setattr(layer, name, nn.Parameter(shard))
    hp.manual_seed(628, mesh, global_rng=True)
    layer.reset_parameters()
    for name, placements in layouts.items():
        param = layer.get_parameter(name)
        assert param.requires_grad
        full = ref.get_parameter(name).detach()
        if full.is_meta:
            full = torch.empty_like(full, device="npu")
        expected = hp.distribute_tensor(full, mesh, placements, src_data_rank=0)
        _check_bits(param.to_local().detach(), expected.to_local(), name)
        gathered = param.full_tensor()
        if dist.get_rank() == 0:
            _check_bits(gathered.detach(), full, name)


def test_global_rng_api():
    """Exercise explicit stream coordinates, generator isolation and a real meta module reset."""
    meshes = _meshes()
    try:
        _explicit_coordinates()
        hp.manual_seed(1234, meshes[1], global_rng=True)
        _factories(meshes[1])
        _rounding_and_empty_shards(meshes[1])
        _linear_reset(meshes[1])
    finally:
        dist.destroy_process_group()
