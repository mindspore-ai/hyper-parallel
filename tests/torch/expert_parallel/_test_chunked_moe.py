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
"""NPU complete-gradient oracle for common MoE chunks and native EP shards."""
import copy
import json
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
# Register the NPU backend only in worker processes.
import torch_npu  # pylint: disable=unused-import

from examples.torch.chunk_moe.parallel import apply_expert_parallel
from examples.torch.module_family.config import GateConfig, SharedExpertConfig
from hyper_parallel import DeviceMesh, SkipDTensorDispatch, fully_shard
from hyper_parallel.components.modules.moe.grouped_experts import GroupedExpertsConfig
from hyper_parallel.components.modules.moe.moe import MoE
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.distributed.expert_parallel.receive_permutation import (
    generate_permute_indices, invert_permutation, try_generate_receive_pair,
)


def _relative(actual, expected):
    actual, expected = actual.detach().float(), expected.detach().float()
    return float((actual - expected).norm() / expected.norm().clamp_min(1e-8))


def _close(actual, expected, label):
    error = _relative(actual, expected)
    assert error < 0.03, f"{label}: norm-relative={error}, required < 0.03"
    return error


def _check_overlap_mismatch(actual, local, rank):
    actual.chunk_overlap = "none" if rank % 2 else "both"
    try:
        actual(local)
    except ValueError as error:
        assert "overlap" in str(error), f"Expected overlap contract rejection, got {error}"
    else:
        raise AssertionError(f"rank {rank}: mismatched EP overlap did not fail before payloads")


def _model(experts, top_k, mode, aux=True):
    router = GateConfig(128, experts, top_k)
    if aux:
        router = SimpleNamespace(hidden_size=128, num_experts=experts, top_k=top_k, scoring_func="sigmoid",
                                 initializer_range=0.08, routed_scaling_factor=1.7, moe_aux_loss_coeff=0.07,
                                 moe_router_enable_expert_bias=True)
    grouped = GroupedExpertsConfig(experts, 128, 256, top_k=top_k, routing_weight_mode=mode, num_layers=1)
    return MoE(router_config=router, experts_config=grouped, shared_expert_config=SharedExpertConfig(128, 128))


def _check_parameters(actual, reference, identities, mesh):
    ep_mesh = mesh["ep"]
    errors = {}
    for name, parameter in actual.named_parameters():
        assert id(parameter) == identities[name], f"{name}: parameter identity changed"
        target = reference.get_parameter(name).grad
        if not parameter.requires_grad:
            assert parameter.grad is None and target is None, f"{name}: frozen parameter acquired a gradient"
            continue
        dist.all_reduce(target, async_op=True).wait()
        grad = parameter.grad
        if name.startswith("experts.") and ep_mesh.size() > 1:
            if hasattr(grad, "to_local"):
                grad = grad.to_local()
            if mesh["replica"].size() > 1:
                dist.all_reduce(grad, group=mesh["replica"].get_group(), async_op=True).wait()
            target = target.chunk(ep_mesh.size())[ep_mesh.get_local_rank()]
        else:
            dist.all_reduce(grad, async_op=True).wait()
        errors[name] = _close(grad, target, name)
    return errors


def _compare(actual, reference, mesh, empty_owner):
    rank = dist.get_rank()
    identities = {name: id(parameter) for name, parameter in actual.named_parameters()}
    torch.manual_seed(90 + rank)
    full = torch.randn(1, 129, 128).to("npu", dtype=torch.bfloat16).requires_grad_()
    cotangent = torch.randn_like(full)
    local = full.detach().transpose(1, 2).contiguous().transpose(1, 2).requires_grad_()
    ref_ids, actual_ids, stages = [], [], []
    ref_hook = reference.gate.register_forward_hook(lambda _m, _a, out: ref_ids.append(out[2].detach()))
    act_hook = actual.gate.register_forward_hook(lambda _m, _a, out: actual_ids.append(out[2].detach()))
    shared_hook = actual.shared_experts.register_forward_pre_hook(
        lambda _m, _a, kw: stages.append(kw.get("stage", "full")), with_kwargs=True)
    bias = torch.zeros(reference.experts.config.num_experts, device="npu")
    if empty_owner:
        bias[:reference.experts.config.top_k] = 100
    expected = reference(full, correction_bias=bias)
    output = actual(local, correction_bias=bias)
    if actual.chunk_cache_bytes:
        assert output.grad_fn.plans[-1].keep_input, "The short tail must fit the per-rank cache budget"
    shared_hook.remove()
    expected.backward(cotangent)
    output.backward(cotangent)
    ref_hook.remove()
    act_hook.remove()
    if mesh["ep"].size() > 1 and actual.chunk_overlap == "both":
        assert stages == ["fc1", "fc1", "fc2", "fc2", "fc1", "fc2"], f"unexpected shared stages: {stages}"
    assert len(actual_ids) == 1 and torch.equal(actual_ids[0], ref_ids[0]), f"rank {rank}: original routes differ"
    errors = {"output": _close(output, expected, "output"), "input": _close(local.grad, full.grad, "input")}
    errors.update(_check_parameters(actual, reference, identities, mesh))
    torch.testing.assert_close(actual.gate.tokens_per_expert, reference.gate.tokens_per_expert)
    torch.testing.assert_close(actual.gate.last_aux_loss, reference.gate.last_aux_loss, rtol=1e-5, atol=1e-6)
    print(json.dumps({"rank": rank, "ep": mesh["ep"].size(), "overlap": actual.chunk_overlap,
                      "empty_owner": empty_owner, "errors": errors, "pass": True}), flush=True)
    return local


def _run(ep_size, chunk_size=64, overlap="none"):
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group("hccl")
    world = dist.get_world_size()
    mesh = DeviceMesh("npu", torch.arange(world).reshape(world // ep_size, ep_size),
                      mesh_dim_names=("replica", "ep"))
    experts, top_k = (48, 4) if ep_size in (2, 8) else (8, 2)
    for empty_owner in ((False, True) if chunk_size is not None else (False,)):
        torch.manual_seed(23)
        mode = "output" if empty_owner or chunk_size is None else "before_fc2"
        reference = _model(experts, top_k, mode).to("npu", dtype=torch.bfloat16)
        reference.experts.gate_up_proj.requires_grad_(not empty_owner)
        actual = copy.deepcopy(reference)
        apply_expert_parallel(actual, mesh["ep"])
        actual.chunk_size = chunk_size
        actual.chunk_overlap = overlap
        if ep_size == 8:
            actual.chunk_overlap_grad = True
            actual.chunk_return_overlap = "shared"
            actual.chunk_cache_bytes = 1024 ** 2
        local = _compare(actual, reference, mesh, empty_owner)
    if ep_size > 1 and chunk_size is not None:
        _check_overlap_mismatch(actual, local, dist.get_rank())
    dist.destroy_process_group()


def test_receive_indices_npu():
    """Check receive-size selection, empty segments, short tails and inverse maps."""
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    for ranks, experts, rows in ((2, 12, 0), (2, 12, 257), (4, 24, 8191),
                                  (4, 24, 8192), (8, 32, 8193), (1, 1, 16385)):
        for dtype in (torch.int32, torch.int64):
            counts = torch.zeros(ranks * experts, dtype=dtype)
            counts[0] = rows // 3
            counts[-1] += rows - rows // 3
            starts = (counts.cumsum(0) - counts).tolist()
            lengths = counts.tolist()
            expected = []
            for expert in range(experts):
                for rank in range(ranks):
                    index = rank * experts + expert
                    expected.extend(range(starts[index], starts[index] + lengths[index]))
            indices, local_counts = generate_permute_indices(counts.npu(), experts, ranks, rows)
            torch.testing.assert_close(indices.long().cpu(), torch.tensor(expected, dtype=torch.int64),
                                       rtol=0, atol=0)
            torch.testing.assert_close(local_counts.cpu(), counts.view(ranks, experts).sum(0), rtol=0, atol=0)
            indices = indices.long()
            inverse = invert_permutation(indices)
            pair = try_generate_receive_pair(counts.view(ranks, experts).npu(), rows)
            if pair is not None:
                assert rows >= 8192 and ranks * experts > 1, "Unexpected direct pair for an ineligible plan"
                torch.testing.assert_close(pair[0], indices, rtol=0, atol=0)
                torch.testing.assert_close(pair[1], inverse, rtol=0, atol=0)
            torch.testing.assert_close(indices.index_select(0, inverse), torch.arange(rows, device="npu"),
                                       rtol=0, atol=0)


def test_chunked_moe_single():
    """Check the NPU minimal VJP, shared/aux and a one-token tail."""
    _run(1, overlap="forward")


def test_chunked_moe_ep4():
    """Check native EP4 shards, empty owners and all trainable gradients."""
    _run(4, overlap="both")


def test_chunked_moe_ep8():
    """Check combined scheduling with eight owners and a different local expert count."""
    _run(8, overlap="both")


def test_chunked_moe_ep2_replicas():
    """Check two EP2 replicas and the separate expert-gradient SUM domain."""
    _run(2, overlap="backward")


def test_score_after_ep4():
    """Keep the original whole-input EP baseline's probabilities aligned."""
    _run(4, chunk_size=None)


def test_chunked_moe_fsdp2_ep2():
    """Check two real reshard/update cycles at a parent FSDP boundary."""
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    mesh = DeviceMesh("npu", torch.arange(4).reshape(2, 2), mesh_dim_names=("fsdp", "ep"))
    torch.manual_seed(34)
    reference = _model(8, 2, "output", aux=False).to("npu")
    actual = copy.deepcopy(reference)
    actual.chunk_size = 64
    actual.chunk_overlap = "both"
    actual.chunk_overlap_grad = True
    actual.chunk_return_overlap = "shared"
    actual.chunk_cache_bytes = 1024 ** 2
    modules = (reference, actual)
    for module in modules:
        apply_expert_parallel(module, mesh["ep"])
        fully_shard(module, mesh=mesh["fsdp"], reshard_after_forward=True,
                    mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                                   cast_forward_inputs=False))
    optimizers = [torch.optim.SGD(module.parameters(), lr=0.01) for module in modules]
    for step in range(2):
        torch.manual_seed(100 + dist.get_rank() + step * 4)
        hidden = torch.randn(1, 129, 128, device="npu", dtype=torch.bfloat16)
        outputs, gradients, input_gradients = [], [], []
        for module, optimizer in zip(modules, optimizers):
            optimizer.zero_grad(set_to_none=True)
            inputs = hidden.clone().requires_grad_()
            output = module(inputs)
            (output.float().square().mean() / 2).backward()
            with SkipDTensorDispatch():
                for name, parameter in module.named_parameters():
                    if not name.startswith("experts."):
                        dist.all_reduce(parameter.grad, group=mesh["ep"].get_group(), async_op=True).wait()
            gradients.append({name: p.grad.to_local().clone() for name, p in module.named_parameters()})
            outputs.append(output.detach())
            input_gradients.append(inputs.grad.detach())
            with SkipDTensorDispatch():
                optimizer.step()
        _close(outputs[1], outputs[0], "FSDP output")
        _close(input_gradients[1], input_gradients[0], "FSDP input")
        for name, gradient in gradients[0].items():
            _close(gradients[1][name], gradient, name)
    dist.destroy_process_group()
