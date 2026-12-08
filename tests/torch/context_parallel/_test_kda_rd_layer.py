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
"""K3-shaped layer compatibility and autograd-cache lifecycle checks."""
import copy
from datetime import timedelta
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu
from torch.utils.checkpoint import checkpoint

import hyper_parallel as hp
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.components.modules import KimiDeltaAttention
from hyper_parallel.components.ops import ops as op_select
from tests.torch.context_parallel._test_kda_ag_layer import _model


def _setup():
    """Initialize CP and identical global inputs for the requested K3 shape."""
    torch.set_num_threads(1)
    torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
    torch.npu.matmul.allow_hf32 = False
    torch.npu.config.allow_internal_format = False
    dist.init_process_group("hccl", timeout=timedelta(seconds=240))
    size = dist.get_world_size()
    dp_size = int(os.environ.get("KDA_TEST_DP_SIZE", "1"))
    if dp_size < 1 or size % dp_size:
        raise ValueError("DP size must divide the available devices")
    root = hp.init_device_mesh("npu", (size // dp_size, dp_size), mesh_dim_names=("cp", "dp"))
    mesh = root["cp"]
    length = int(os.environ.get("KDA_TEST_LENGTH", "4096"))
    if length < 4096 or length % 64:
        raise ValueError("Qualification requires local length >= 4096 and full chunks")
    generator = torch.Generator().manual_seed(1103)
    full = torch.randn(1, length * mesh.size(), 512, generator=generator, dtype=torch.bfloat16)
    full_do = torch.randn(full.shape, generator=generator, dtype=torch.bfloat16) * .01
    rank = mesh.get_local_rank()
    local, grad_output = [value.chunk(mesh.size(), 1)[rank].contiguous().npu() for value in (full, full_do)]
    return mesh, _model(), local, grad_output


def _wrap(base, mesh, protocol, ulysses):
    """Install the explicit state CP method on a fresh copy of the same layer."""
    model = KimiDeltaAttention(module=copy.deepcopy(base).npu(), context={"cp_size": mesh.size()},
                               state_backend="triton", state_cp_method=protocol, ulysses_degree=ulysses)
    model.bind_parallel(SimpleNamespace(cp_context=CPContext(mesh)))
    return model


def _assert_invocation_cache(node):
    """Check the invocation tensor layout and uniquely owned compact transfers."""
    cache = node.saved_tensors[12:12 + node.state_cache_count]
    if node.sequence_info is None:
        expected = sum(node.cp_rank >= distance for distance in node.state_cp.distances)
    else:
        expected = node.state_cp.plan.cache_count(node.cp_rank)
    metadata_count = 0 if node.sequence_info is None else 3
    if len(node.saved_tensors) != 12 + expected + metadata_count:
        raise AssertionError("RD saved-tensor layout does not match its invocation plan")
    if len(cache) != expected:
        raise AssertionError("RD saved a duplicate local M or omitted a round transfer")
    for matrix in cache:
        if matrix.untyped_storage().nbytes() != matrix.numel() * matrix.element_size():
            raise AssertionError("RD autograd cache retains oversized storage")
    storages = {matrix.untyped_storage().data_ptr() for matrix in cache}
    if len(storages) != len(cache):
        raise AssertionError("RD round transfers unexpectedly share storage")


def _assert_compact_cache(outputs):
    """Check every live RD autograd context without retaining producer workspaces."""
    stack, seen = [item.grad_fn for item in outputs], set()
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        if type(node).__name__ == "_KDAStateCPFunctionBackward" and node.state_cp is not None:
            _assert_invocation_cache(node)
        stack.extend(item[0] for item in node.next_functions)


def _capture(model, value, grad_output, *, lifetime=False, checkpointed=False, group=None):
    """Capture outputs and gradients while checking invocation-owned compact caches."""
    model.zero_grad(set_to_none=True)
    inputs = [value.detach().clone().requires_grad_() for _ in range(2 if lifetime else 1)]
    outputs = [checkpoint(model, item, use_reentrant=False) if checkpointed else model(item) for item in inputs]
    if not checkpointed:
        _assert_compact_cache(outputs)
    for index in reversed(range(len(inputs))):
        outputs[index].backward(grad_output if index == 0 else torch.zeros_like(grad_output))
    result = {"output": outputs[0].detach().cpu(), "hidden": inputs[0].grad.cpu()}
    if lifetime and torch.count_nonzero(inputs[1].grad):
        raise AssertionError("Zero-loss invocation has a nonzero input gradient")
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            raise AssertionError(f"Missing gradient for {name}")
        gradient = parameter.grad.float()
        if group is not None:
            dist.all_reduce(gradient, group=group)
        result["parameter/" + name] = gradient.cpu()
    return result


def _assert_compatible(actual, expected):
    """Compare each interface with 2% relative RMS and a 2e-6 absolute floor."""
    assert actual.keys() == expected.keys(), f"Interfaces: expected={tuple(expected)}, got={tuple(actual)}"
    failures = []
    for name, value in actual.items():
        reference = expected[name].double()
        assert value.shape == reference.shape, f"{name}: expected shape={reference.shape}, got={value.shape}"
        delta = value.double() - reference
        rms_scale = value.numel() ** .5
        error_rms = float(delta.norm()) / rms_scale
        reference_rms = float(reference.norm()) / rms_scale
        # Avoid dividing by nearly zero gradients while still checking every parameter.
        limit = 2e-6 + .02 * reference_rms
        if not torch.isfinite(value).all() or not torch.isfinite(reference).all() or error_rms > limit:
            failures.append(f"{name}: error_rms={error_rms:.9g}, ref_rms={reference_rms:.9g}, limit={limit:.9g}")
    if failures:
        raise AssertionError("KDA compatibility: " + "; ".join(failures))


def test_kda_rd_layer():
    """Feature: RD complete-layer accuracy and cache lifetime.

    Description: Compare pure/hybrid RD with same-U controls and concurrent graphs.
    Expectation: Outputs and gradients meet the existing budget; saved caches are compact.
    """
    previous = op_select.get_backends()
    try:
        op_select.set_backends({"causal_conv1d": "native"})
        _run_layer()
        assert ("causal_conv1d", "standard", "native") in op_select.used_backends(), op_select.used_backends()
    finally:
        op_select.set_backends(previous)
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_layer() -> None:
    """Check recursive doubling against P2P with and without checkpoint replay."""
    mesh, base, local, grad_output = _setup()
    for ulysses in (1, 2):
        model = _wrap(base, mesh, "recursive_doubling", ulysses)
        local_reference = _capture(model, local, grad_output)
        for checkpointed in (False, True):
            result = _capture(model, local, grad_output, lifetime=True, checkpointed=checkpointed)
            _assert_compatible(result, local_reference)
        print(f"PASS RD/U{ulysses} rank={mesh.get_local_rank()} reverse-live/cache/checkpoint", flush=True)
        actual = _capture(model, local, grad_output, group=mesh.get_group())
        del model, local_reference, result
        control = _wrap(base, mesh, "p2p", ulysses)
        expected = _capture(control, local, grad_output, group=mesh.get_group())
        _assert_compatible(actual, expected)
        print(f"PASS RD/U{ulysses} rank={mesh.get_local_rank()} same-input P2P comparison", flush=True)
        del control, actual, expected


if __name__ == "__main__":
    test_kda_rd_layer()
