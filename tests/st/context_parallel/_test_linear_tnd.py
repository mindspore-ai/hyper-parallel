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
"""Packed linear-attention semantics, sample isolation and saved-call ownership."""
import copy
import importlib
from datetime import timedelta
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint

from hyper_parallel.components.ops import ops
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from hyper_parallel.components.modules import GatedDeltaNet
from hyper_parallel.components.modules.module_family import FamilyShardingContext, get_family_build_info
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.apply import apply_sharding_plan
import hyper_parallel as hp
from hyper_parallel.components.modules.attention.kimi_delta_attention import KimiDeltaAttention
from hyper_parallel.components.modules.attention.kimi_delta_attention.kimi_delta_attention import KimiRMSNormGated


class _GDN(nn.Module):
    """Small projection shell with the same GDN layer contract as Qwen3.5."""

    def __init__(self, heads: int, dim: int) -> None:
        """Build a projection shell without importing model-specific optional packages."""
        super().__init__()
        self.num_k_heads = self.num_v_heads = heads
        self.head_k_dim = self.head_v_dim = dim
        self.key_dim = self.value_dim = heads * dim
        self.conv_dim = 3 * heads * dim
        self.activation = "silu"
        for name, channels in (("in_proj_qkv", self.conv_dim), ("in_proj_z", self.value_dim),
                               ("in_proj_b", heads), ("in_proj_a", heads)):
            setattr(self, name, nn.Linear(32, channels, bias=False))
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, 4, groups=self.conv_dim, padding=3)
        self.register_parameter("A_log", nn.Parameter(torch.zeros(heads)))
        self.dt_bias = nn.Parameter(torch.full((heads,), -8.))
        self.norm = KimiRMSNormGated(dim)
        self.out_proj = nn.Linear(self.value_dim, 32, bias=False)


def _model(kind, npu):
    """Build the deterministic layer used by each protocol comparison."""
    heads, dim = (96, 128) if npu else (4, 4)
    torch.manual_seed(451)
    model = (KimiDeltaAttention(hidden_size=32, num_heads=heads, head_k_dim=dim, head_v_dim=dim,
                               conv_kernel_size=4, chunk_size=64 if npu else 4)
             if kind == "kda" else _GDN(heads, dim))
    with torch.no_grad():
        model.A_log.zero_()
        model.dt_bias.fill_(-8.)
    return model


def _bind_family(factory, mesh, **options):
    """Use the factory's topology request, then borrow the existing CP context."""
    layer = factory(context={"cp_size": mesh.size()}, **options)
    if mesh.size() > 1:
        layer.bind_parallel(SimpleNamespace(cp_context=CPContext(mesh)))
    return layer


def _wrapper(model, kind, mesh, npu, degree=1, method="p2p"):
    options = {"state_backend": "triton" if npu else None, "chunk_size": 64 if npu else 4}
    if kind == "kda":
        return _bind_family(KimiDeltaAttention, mesh,
            module=model, ulysses_degree=degree, state_cp_method=method,
            allgather_group_size=2 if method == "grouped_allgather_p2p" else 1, **options)
    return _bind_family(GatedDeltaNet, mesh, module=model, ulysses_degree=None if degree > 1 else 1, **options)


def _execute(model, wrapper, inputs, gradients, boundaries, *, live=False):
    """Use FP32 master parameters and identical backward order for all schedules."""
    model.zero_grad(set_to_none=True)
    wrapper.zero_grad(set_to_none=True)
    values = [tensor.detach().clone().requires_grad_() for tensor in inputs]

    def call(value: torch.Tensor, offsets: tuple[int, ...]) -> torch.Tensor:
        """Execute with differentiable BF16 views of FP32 master weights.

        Args:
            value: Local hidden activations.
            offsets: Global packed-document boundaries.

        Returns:
            Local attention output with the same token layout.
        """
        parameters = {name: param if name.endswith(("A_log", "dt_bias")) else param.to(value.dtype)
                      for name, param in wrapper.named_parameters()}
        return torch.func.functional_call(wrapper, parameters, (value,), {"cu_seq_lens": offsets})

    outputs = [None] * len(values)
    if live:
        outputs = [checkpoint(call, value, offsets, use_reentrant=False)
                   for value, offsets in zip(values, boundaries)]
    for index in reversed(range(len(values))):
        if not live:
            outputs[index] = call(values[index], boundaries[index])
        outputs[index].backward(gradients[index])
    result = {f"output_{index}": tensor.detach().cpu() for index, tensor in enumerate(outputs)}
    result.update({f"hidden_{index}": tensor.grad.cpu() for index, tensor in enumerate(values)})
    for name, parameter in wrapper.named_parameters():
        assert parameter.grad is not None and parameter.grad.dtype == torch.float32, name
        grad = parameter.grad.detach().clone()
        dist.all_reduce(grad)
        result[name] = grad.cpu()
    nonfinite = [f"{name}: nan={int(torch.isnan(tensor).sum())}, inf={int(torch.isinf(tensor).sum())}"
                 for name, tensor in result.items() if not torch.isfinite(tensor).all()]
    if nonfinite:
        # Gradients are reduced from clones, so original grads identify the source rank.
        local_bad = [name for name, parameter in wrapper.named_parameters()
                     if not torch.isfinite(parameter.grad).all()]
        raise AssertionError(f"TND rank={dist.get_rank()} live={live} local_bad_grads={local_bad}: "
                             + "; ".join(nonfinite))
    return result


def _assert_same(actual, expected, *, exact=True):
    """Compare named outputs and gradients without changing the numerical budget."""
    for name, value in actual.items():
        torch.testing.assert_close(value, expected[name], rtol=0 if exact else 2e-4,
                                   atol=0 if exact else 2e-6, msg=lambda message, field=name: f"{field}: {message}")


def _assert_protocol_compatible(actual, expected):
    """Report RD ordering differences using a mixed absolute/2% relative-RMS guard.

    The 2e-6 absolute RMS plus 2% relative RMS guard avoids small-gradient
    denominators. It belongs to this fixed test case, not a universal
    training-accuracy guarantee. Exact replay and reset isolation remain separate.
    """
    assert actual.keys() == expected.keys(), f"Interfaces: expected={tuple(expected)}, got={tuple(actual)}"
    worst = (0., "", 0., 0.)
    failures = []
    for name, value in actual.items():
        reference = expected[name].double()
        assert value.shape == reference.shape, f"{name}: expected shape={reference.shape}, got={value.shape}"
        delta = value.double() - reference
        norm = float(reference.norm())
        relative = float(delta.norm()) / max(norm, 1e-30)
        maximum = float(delta.abs().max())
        if relative > worst[0]:
            worst = (relative, name, norm, maximum)
        # Relative L2 remains diagnostic; acceptance uses a denominator-free mixed bound.
        limit = .02 * norm + 2e-6 * value.numel() ** .5
        if not torch.isfinite(value).all() or not torch.isfinite(reference).all() or float(delta.norm()) > limit:
            failures.append(f"{name}: rel_l2={relative:.8g}, ref_norm={norm:.8g}, abs_max={maximum:.8g}, "
                            f"error_norm={float(delta.norm()):.8g}, limit={limit:.8g}")
    print(f"RD protocol comparison rank={dist.get_rank()} worst={worst}", flush=True)
    if failures:
        raise AssertionError("TND RD comparison: " + "; ".join(failures))


def _isolation(wrapper, inputs, grad, offsets, rank, length):
    """Loss in later documents must have exactly zero derivative on the first."""
    value = inputs.detach().clone().requires_grad_()
    parameters = {name: param if name.endswith(("A_log", "dt_bias")) else param.to(value.dtype)
                  for name, param in wrapper.named_parameters()}
    output = torch.func.functional_call(wrapper, parameters, (value,), {"cu_seq_lens": offsets})
    positions = torch.arange(rank * length, (rank + 1) * length, device=value.device)
    output.backward(grad * (positions >= offsets[1])[:, None])
    assert torch.count_nonzero(value.grad[positions < offsets[1]]) == 0


def _protocol_options(kind, npu, size):
    """Select the existing backend-qualified combinations for this worker."""
    if not npu:
        return [(size, "p2p")]
    options = [(1, "p2p"), (size, "p2p")]
    if kind == "kda":
        options.insert(1, (2, "p2p"))
        if npu:
            options += [(1, "allgather"), (1, "grouped_allgather_p2p"), (2, "allgather"),
                            (1, "recursive_doubling"), (2, "recursive_doubling")]
            if size >= 8:
                options.append((2, "grouped_allgather_p2p"))
    return options


def _run(npu):
    """Exercise existing CP combinations, replay and packed sample isolation."""
    device = "npu" if npu else "cpu"
    if npu:
        # Keep the CPU worker usable when the optional NPU package is absent.
        import torch_npu  # pylint: disable=import-outside-toplevel
        torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
        # Exercise FLA's lazy loading after Ascend has replaced triton.autotune.
        importlib.import_module("triton.backends.ascend.runtime")
        torch_npu.npu.matmul.allow_hf32 = False
        torch_npu.npu.config.allow_internal_format = False
        torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    dist.init_process_group("hccl" if npu else "gloo", timeout=timedelta(seconds=300))
    rank, size = dist.get_rank(), dist.get_world_size()
    root = hp.init_device_mesh(device, (size, 1), mesh_dim_names=("cp", "local"))
    mesh = root["cp"]
    length = int(os.environ.get("LINEAR_TND_LOCAL_TOKENS", "4096")) if npu else 96
    offsets = (0, length + length // 2 + 1, 3 * length, size * length - 1, size * length)
    aligned = tuple(range(0, size * length + 1, length))
    dtype = torch.bfloat16 if npu else torch.float32
    for kind in ("kda", "gdn"):
        base = _model(kind, npu)
        full = (torch.randn(size * length, 32) * .05).to(dtype)
        grad = (torch.randn_like(full.float()) * .01).to(dtype)
        local = full[rank * length:(rank + 1) * length].to(device)
        do = grad[rank * length:(rank + 1) * length].to(device)
        references = {}
        for degree, method in _protocol_options(kind, npu, size):
            if rank == 0:
                print(f"START TND {kind} CP{size} U{degree} {method} T{length}", flush=True)
            model = copy.deepcopy(base).to(device)
            wrapper = _wrapper(model, kind, mesh, npu, degree, method)
            # Different metadata and nonzero losses in two simultaneously live calls.
            inputs, gradients = [local, local * .75], [do, do * .5]
            expected = _execute(model, wrapper, inputs, gradients, [offsets, aligned])
            actual = _execute(model, wrapper, inputs, gradients, [offsets, aligned], live=True)
            _assert_same(actual, expected)
            if method == "p2p":
                references[degree] = expected
            elif method == "recursive_doubling":
                _assert_protocol_compatible(expected, references[degree])
            else:
                _assert_same(expected, references[degree])
            _isolation(wrapper, local, do, offsets, rank, length)
            if not npu:
                # Independent per-document CP1 evaluation: no cross-rank summary or halo.
                serial_model = copy.deepcopy(base)
                serial_wrapper = _wrapper(serial_model, kind, root["local"], False)
                # Every rank runs the same serial graph; avoid reducing its gradients size times.
                serial = _execute(serial_model, serial_wrapper, [full, full * .75],
                                  [grad, grad * .5], [offsets, aligned])
                for name in serial:
                    if name.startswith(("output_", "hidden_")):
                        serial[name] = serial[name][rank * length:(rank + 1) * length]
                    else:
                        serial[name] /= size
                _assert_same(expected, serial, exact=False)
            if rank == 0:
                print(f"PASS TND {kind} CP{size} U{degree} {method} T{length}", flush=True)
            del model, wrapper
        del references
    dist.barrier()
    dist.destroy_process_group()


def test_linear_tnd_gloo():
    """Check KDA/GDN packed semantics against serial per-document references."""
    _run(False)


def test_linear_tnd_npu():
    """Check true resets, existing protocols, nonzero checkpoint and live-call ownership."""
    previous = ops.get_backends()
    try:
        ops.set_backends({"kda": "triton_ascend", "gdn": "triton_ascend", "causal_conv1d": "native"})
        _run(True)
    finally:
        ops.set_backends(previous)


def _tp_family_model(kind, cp, tp, flat):
    """Use native whole-head parameters so the test does not manually shard weights."""
    options = {"context": {"cp_size": cp, "tp_size": tp}, "chunk_size": 4, "ulysses_degree": None,
               "input_layout": "TH" if flat else "BSH"}
    if kind == "kda":
        attention = KimiDeltaAttention(hidden_size=16, num_heads=4, num_v_heads=4,
                                      head_k_dim=4, head_v_dim=4, use_full_rank_gate=False, **options)
    else:
        # Exercise a non-power-of-two GVA ratio, as used by Qwen3.5-27B.
        config = SimpleNamespace(hidden_size=16, linear_num_key_heads=4, linear_num_value_heads=12,
                                 linear_key_head_dim=4, linear_value_head_dim=4)
        attention = GatedDeltaNet(config=config, **options)
    return nn.ModuleDict({"attention": attention}).npu()


def _tp_family_case(mesh, kind, sp):
    """Check common TP/SP collectives against a complete unpartitioned eager layer."""
    torch.manual_seed(291)
    reference = _tp_family_model(kind, 1, 1, sp)
    parallel = _tp_family_model(kind, 2, 2, sp)
    parallel.load_state_dict(reference.state_dict())
    member = get_family_build_info(parallel.attention).resolved
    context = FamilyShardingContext(("cp", "tp"), {"cp": 2, "tp": 2}, {}, sequence_parallel=sp)
    spec = member.family.sharding(module=parallel.attention, module_fqn="attention", member=member, context=context)
    plan = ShardingPlanner(derive=False).plan(parallel, mesh, cp_size=2, tp_size=2, sequence_parallel=sp)
    parallel, _ = apply_sharding_plan(parallel, plan, mesh)
    cp_rank, tp_rank = mesh["cp"].get_local_rank(), mesh["tp"].get_local_rank()
    axis = 0 if sp else 1

    def local_part(value: torch.Tensor) -> torch.Tensor:
        """Select the CP interval and optional TP sequence shard.

        Args:
            value: Complete unpartitioned tensor from the serial reference.
        """
        local = value.chunk(2, axis)[cp_rank]
        return local.chunk(2, axis)[tp_rank] if sp else local

    inputs = (torch.randn((64, 16) if sp else (1, 64, 16), device="npu") * .1).requires_grad_()
    copied = local_part(inputs.detach()).contiguous().clone().requires_grad_()
    options = {"cu_seqlens": (0, 11, 47, 64)} if sp else {}
    expected = reference.attention(inputs, **options)
    actual = parallel.attention(copied, **options)
    torch.testing.assert_close(actual, local_part(expected), rtol=4e-5, atol=3e-6)
    gradient = torch.randn_like(inputs)
    expected.backward(gradient)
    # Without FSDP, replicated TP losses use the common SUM-adjoint convention.
    actual.backward(local_part(gradient) / (1 if sp else 2))
    if not sp:
        dist.all_reduce(copied.grad, group=mesh["tp"].get_group())
    torch.testing.assert_close(copied.grad, local_part(inputs.grad), rtol=6e-5, atol=5e-6)
    for name, parameter in parallel.attention.named_parameters():
        dist.all_reduce(parameter.grad, group=mesh["cp"].get_group())
        target = reference.attention.get_parameter(name).grad
        placement = spec.params[name]["tp"]
        if isinstance(placement, Shard):
            target = target.chunk(2, placement.dim)[tp_rank]
        else:
            dist.all_reduce(parameter.grad, group=mesh["tp"].get_group())
        torch.testing.assert_close(parameter.grad, target, rtol=8e-5, atol=8e-6,
                                   msg=lambda message, field=name: f"{kind}/{field}: {message}")


def test_linear_attention_tp_sp_npu():
    """Feature: Linear-attention TP/SP. Description: Public TP2 CP2 layout, dense/flat KDA and GDN GVA3.
    Expectation: Outputs, input gradients and every parameter gradient match complete eager layers.
    """
    import torch_npu  # pylint: disable=import-outside-toplevel,unused-import
    # Optional backend: CPU TND workers must remain importable without torch-npu.
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    torch.npu.matmul.allow_hf32 = False
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(1)
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    previous = ops.get_backends()
    try:
        ops.set_backends({"kda": "native", "gdn": "native", "causal_conv1d": "native"})
        mesh = hp.init_device_mesh("npu", (2, 2), mesh_dim_names=("cp", "tp"))
        for kind in ("kda", "gdn"):
            for sp in (False, True):
                _tp_family_case(mesh, kind, sp)
    finally:
        ops.set_backends(previous)
        dist.destroy_process_group()
