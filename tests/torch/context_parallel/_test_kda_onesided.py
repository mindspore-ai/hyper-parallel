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
"""Fixed real-layer core inputs: packet arithmetic and autograd ownership."""

from functools import partial
from types import SimpleNamespace
import gc
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from hyper_parallel.core.activation_memory.api import checkpoint as hp_checkpoint

from hyper_parallel.components.modules import KimiDeltaAttention
from hyper_parallel.components.functional.kimi_delta_attention import (
    apply_kda_state_summary, apply_kda_state_gradient_summary,
)
from hyper_parallel.components.modules.attention.kimi_delta_attention.cp_kimi_delta_attention import (
    triton_state_kda, ascendc_state_kda,
)
from hyper_parallel.components.modules.attention.kimi_delta_attention.cp_kda_onesided import KDAOneSidedP2P
from hyper_parallel.distributed.context_parallel.cp_context import CPContext
from tests.torch.context_parallel._test_kda_rd_layer import _setup, _capture as _capture_layer


_GRAD_NAMES = ("query", "key", "value", "gate", "beta", "a_log", "dt_bias")


def _assert_fp32_state_apply():
    """An enclosing model autocast must not reduce state/adjoint apply precision."""
    generator = torch.Generator().manual_seed(8147)
    matrix, state, local = [torch.randn((1, 3, 128, 128), generator=generator).npu() * .02 for _ in range(3)]
    expected = (matrix @ state + local, matrix.transpose(-2, -1) @ state + local)
    with torch.autocast("npu", dtype=torch.bfloat16):
        actual = (apply_kda_state_summary(local, matrix, state),
                  apply_kda_state_gradient_summary(local, matrix, state))
    for value, reference in zip(actual, expected):
        assert value.dtype == torch.float32 and torch.equal(value, reference), "State apply was autocast"


def _model_with_heads(heads, seed=91237):
    """Keep the real layer contract while varying the projected head count."""
    torch.manual_seed(seed)
    model = KimiDeltaAttention(hidden_size=512, num_heads=heads)
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name == "A_log":
                value.zero_()
            elif name == "dt_bias":
                value.fill_(-10)
            elif name == "o_norm.weight":
                value.fill_(1)
            elif value.ndim == 1:
                value.zero_()
            else:
                value.normal_(0, .02)
    return model.bfloat16().train()


def _bootstrap_for_group(group):
    """Use distinct endpoints for disjoint CP groups within one torchrun job."""
    offset = 4 * dist.get_process_group_ranks(group)[0]
    def _endpoint(value):
        host, port = value.rsplit(":", 1)
        return f"{host}:{int(port) + offset}"
    os.environ["SHMEM_UID_SESSION_ID"] = _endpoint(os.environ["SHMEM_UID_SESSION_ID"])
    return _endpoint(os.environ["STATE_PULL_BOOTSTRAP"])


def _fixtures(layer, length, size):
    """Capture projected/ShortConv inputs with long, mixed and aligned resets."""
    values = torch.randn((length, 512), generator=torch.Generator().manual_seed(1103 + dist.get_rank()),
                         dtype=torch.bfloat16).npu()
    total = length * size
    mixed = {point for block in range(0, size, 2) for point in (
        block * length, block * length + length // 2 + 1, (block + 1) * length + 67,
        (block + 2) * length - 1, (block + 2) * length)}
    offsets = {
        "long": (0, total),
        "mixed": tuple(sorted({0, total} | {point for point in mixed if 0 < point < total})),
        "reset": tuple(range(0, total + 1, length)),
    }
    result = {}
    current = None

    original = layer.run_state_core

    def _capture_inputs(operands, info, a_log=None, dt_bias=None):
        """Capture the current module family's real projected stage."""
        a_log = layer.A_log if a_log is None else a_log
        dt_bias = layer.dt_bias if dt_bias is None else dt_bias
        result[current] = (tuple(x.detach() for x in (*operands, a_log.float(), dt_bias.float())), None, info)
        return original(operands, info, a_log, dt_bias)

    layer.run_state_core = _capture_inputs
    try:
        with torch.no_grad():
            for document, ends in offsets.items():
                current = document
                layer(values, cu_seqlens=ends)
    finally:
        layer.run_state_core = original
    # Same projected values, but exercise the metadata-free dense kernel path.
    result["dense"] = (*result["long"][:2], None)
    return result


def _invoke(model, tensors, fixture):
    """Run the same raw-input core contract and immutable packed metadata."""
    _, scale, sequence = fixture
    return model(*tensors[:5], a_log=tensors[5], dt_bias=tensors[6], scale=scale, sequence_info=sequence)


def _capture(model, fixtures, documents, grad_output, checkpointed=False, cached=False):
    """Reverse backward order across three live graphs and check zero-loss isolation."""
    inputs = [[x.detach().clone().requires_grad_() for x in fixtures[doc][0]] for doc in documents]
    outputs = []
    for tensors, doc in zip(inputs, documents):
        def _call(*values, doc=doc):
            """Bind document metadata before optional checkpoint replay."""
            return _invoke(model, values, fixtures[doc])
        if cached:
            outputs.append(hp_checkpoint(_call, *tensors))
        else:
            outputs.append(checkpoint(_call, *tensors, use_reentrant=False) if checkpointed else _call(*tensors))
    for index in reversed(range(len(inputs))):
        outputs[index].backward(grad_output if index == 0 else torch.zeros_like(grad_output))
    torch.npu.synchronize()
    for tensors in inputs[1:]:
        assert all(torch.count_nonzero(x.grad).item() == 0 for x in tensors), "Cross-invocation gradient contamination"
    return {"output": outputs[0].detach().cpu(), **{
        name: tensor.grad.detach().cpu() for name, tensor in zip(_GRAD_NAMES, inputs[0])}}


def _compare(label, actual, expected):
    """Require finite and bitwise-identical outputs and all seven input gradients."""
    passed = all(torch.equal(value, expected[name]) and bool(torch.isfinite(value).all())
                 for name, value in actual.items())
    vote = torch.tensor(int(passed), device="npu", dtype=torch.int32)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN)
    assert vote.item(), f"One-sided KDA arithmetic/lifetime regression: {label}"


def _check_close(model, transport, fixture, grad_output):
    """Reject live graphs; completed, discarded and no-grad graphs must not leak."""
    inputs = [value.detach().clone().requires_grad_() for value in fixture[0]]
    output = _invoke(model, inputs, fixture)
    try:
        transport.close()
    except RuntimeError as error:
        assert "pending backward" in str(error), str(error)
    else:
        raise AssertionError("Closed an arena while its backward was still pending")
    output.backward(grad_output)
    del output
    with torch.no_grad():
        output = _invoke(model, inputs, fixture)
    del output
    output = _invoke(model, inputs, fixture)
    del output, inputs
    gc.collect()
    transport.close()


def _transport_configurations(heads, backend):
    """Keep native controls on native producers; worker limits are Triton-only."""
    configurations = [("groups1", 1, 0, False)]
    if heads > 1:
        configurations.append(("groups2", 2, 0, False))
        if backend == "triton":
            configurations.append(("groups2sg16", 2, 16, False))
    configurations.append(("batched", min(heads, 2), 0, True))
    return configurations


def test_kda_onesided_core():
    """Cover complete core and mandatory lifetimes without a performance sweep."""
    os.environ.setdefault("KDA_TEST_LENGTH", "8192")
    # The full-layer control also includes convolution-weight reductions.
    torch.use_deterministic_algorithms(True)
    mesh, base, local, layer_grad = _setup()
    _assert_fp32_state_apply()
    rank, size = mesh.get_local_rank(), mesh.size()
    heads = int(os.environ.get("KDA_ONESIDED_HEADS", "96"))
    if heads != 96:
        base = _model_with_heads(heads)
    length = int(os.environ["KDA_TEST_LENGTH"])
    backend = os.environ.get("KDA_ONESIDED_BACKEND", "triton")
    layer = KimiDeltaAttention(module=base.npu(), context={"cp_size": size}, backend=backend,
                               conv_backend="eager")
    layer.bind_parallel(SimpleNamespace(cp_context=CPContext(mesh)))
    fixtures = _fixtures(layer, length, size)
    group = mesh.get_group()
    ranks = mesh.rank_list
    core_options = {"cp_group": group, "cp_rank": rank, "cp_size": size,
                    "prev_rank": int(ranks[max(rank - 1, 0)]), "next_rank": int(ranks[min(rank + 1, size - 1)])}
    core = triton_state_kda
    if backend == "ascendc":
        core, core_options = ascendc_state_kda, {"cp_mesh": mesh, "state_cp": None}
    control = partial(core, **core_options)
    uri = _bootstrap_for_group(group)
    configurations = _transport_configurations(heads, backend)
    packets = int(os.environ.get("KDA_ONESIDED_PACKETS", "4"))
    transports = {
        name: KDAOneSidedP2P(group, bootstrap_uri=uri, num_heads=heads,
                             producer_groups=groups, reserved_workers=workers, packets=packets,
                             batch_submission=batched)
        for name, groups, workers, batched in configurations
    }
    assert len({id(transport.arena.runtime) for transport in transports.values()}) == 1
    transport = next(iter(transports.values()))
    layer_reference = _capture_layer(layer, local, layer_grad)
    layer.bind_state_transport(transport)
    assert layer.p2p_transport is transport, "The family must borrow, not copy, its live SDK transport"
    _compare("bound layer", _capture_layer(layer, local, layer_grad), layer_reference)
    layer_checks = len(layer_reference)
    del layer, base, local, layer_grad, layer_reference
    models = {name: partial(core, p2p_transport=transport, **core_options)
              for name, transport in transports.items()}
    grad_output = (torch.randn(fixtures["long"][0][2].shape,
                               generator=torch.Generator().manual_seed(99103 + dist.get_rank()),
                               dtype=torch.bfloat16) * .01).npu()
    checks = []
    for doc in fixtures:
        expected = _capture(control, fixtures, [doc], grad_output)
        for name, model in models.items():
            label = f"{doc}/{name}"
            _compare(label, _capture(model, fixtures, [doc], grad_output), expected)
            checks.append(label)
            if doc == "mixed":
                for checkpointed in (False, True):
                    label = f"{name}/three_flights/checkpoint={checkpointed}"
                    actual = _capture(model, fixtures, ["mixed", "long", "mixed"], grad_output, checkpointed)
                    _compare(label, actual, expected)
                    checks.append(label)
        if doc == "mixed":
            transport = transports["batched"]
            epochs = tuple(transport.arena.sequence)
            cached_model = partial(core, p2p_transport=transport, reuse_cp_state_on_recompute=True,
                                   **core_options)
            actual = _capture(cached_model, fixtures, ["mixed", "long", "mixed"], grad_output, cached=True)
            _compare("cached replay", actual, expected)
            assert tuple(transport.arena.sequence) == (epochs[0] + 3, epochs[1] + 3)
            checks.append("cached_replay_skips_forward_exchange")
        del expected
    plan_stats = {}
    for name, transport in transports.items():
        torch.npu.synchronize()
        stats = transport.arena.memory_stats()
        assert stats["pending_payload_batches"] == stats["pending_backward_graphs"] == 0, stats
        assert stats["apply_plan_count"] <= 2, stats
        plan_stats[name] = stats
        _check_close(models[name], transport, fixtures["long"], grad_output)
        if transport.arena.batched_relay is not None:
            assert transport.arena.batched_relay.memory_stats() == {
                "apply_plan_count": 0, "apply_workspace_bytes": 0}
    # A new runtime/arena must not inherit an executor or stale epoch/address.
    fresh = KDAOneSidedP2P(group, bootstrap_uri=uri, num_heads=heads,
                          packets=packets, batch_submission=True)
    assert fresh.arena.memory_stats()["apply_plan_count"] == 0
    fresh_model = partial(core, p2p_transport=fresh, **core_options)
    expected = _capture(control, fixtures, ["long"], grad_output)
    _compare("recreated", _capture(fresh_model, fixtures, ["long"], grad_output), expected)
    checks.append("recreated")
    fresh.close()
    if os.environ.get("KDA_ONESIDED_RESULTS"):
        output = Path(os.environ["KDA_ONESIDED_RESULTS"])
        output.mkdir(parents=True, exist_ok=True)
        (output / f"rank{dist.get_rank()}.json").write_text(json.dumps({
            "backend": backend, "rank": rank, "global_rank": dist.get_rank(),
            "size": size, "heads": heads, "length": length,
            "group_ranks": dist.get_process_group_ranks(mesh.get_group()), "completed": True,
            "bitwise_checks": len(checks) * 8 + layer_checks, "bound_layer_checks": layer_checks,
            "cases": checks, "lifetime_pass": True,
            "plan_stats": plan_stats, "packets": packets,
        }, indent=2), encoding="utf-8")
    print(f"PASS one-sided KDA CP{size} rank={rank}: "
          f"{len(checks) * 8 + layer_checks} bitwise checks and close lifetimes")
    dist.destroy_process_group()


if __name__ == "__main__":
    test_kda_onesided_core()
