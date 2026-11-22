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
"""Real planner/application parity for replicated coefficients and sparse EP rows."""

from __future__ import annotations

import os
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn

from hyper_parallel.components.modules import CausalLMHead, Engram, MLP, PipelinedMhc, RMSNorm
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.apply import apply_sharding_plan
from hyper_parallel.distributed.mesh import MeshContext
from hyper_parallel.distributed.recipe_spec import resolve_placements
from tests.common.engram_family import small_config


class _ComponentModel(nn.Module):
    """Expose a real parameter tree to the standard planner without a large model dependency."""

    def __init__(self, component: nn.Module) -> None:
        super().__init__()
        self.component = component
        self.config = SimpleNamespace(model_type="owned_family_test", num_attention_heads=4,
                                      num_key_value_heads=4, num_experts=2)

    def forward(self, *args: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Call the registered component through its ordinary module boundary."""
        return self.component(*args)


def _apply(model: nn.Module, mesh: MeshContext) -> nn.Module:
    """Use normal parameter localization and communication binding without YAML layout injections."""
    plan = ShardingPlanner().plan(model, mesh.device_mesh, tp_size=mesh.tp_size,
                                  cp_size=mesh.cp_size, ep_size=mesh.ep_size,
                                  sequence_parallel=mesh.sequence_parallel)
    model, _ = apply_sharding_plan(model, plan, mesh)
    return model


def _check_mhc(device: torch.device, *, sequence_parallel: bool) -> None:
    """Check CP2 and TP2/SP local outputs, input gradients and globally summed coefficient gradients."""
    context = {"tp_size": 2 if sequence_parallel else 1, "cp_size": 1 if sequence_parallel else 2,
               "sequence_parallel": sequence_parallel}
    mesh = MeshContext(tp_size=context["tp_size"], cp_size=context["cp_size"],
                       dp_shard_size=context["cp_size"], sequence_parallel=sequence_parallel)
    mesh.build_meshs(device.type, dist.get_world_size())
    torch.manual_seed(42)
    settings = SimpleNamespace(num_stream=4, hidden_size=16, sinkhorn_iters=20,
                               hc_eps=1e-6, norm_eps=1e-6, use_gamma=False, init_scale=1.0)
    model = _ComponentModel(PipelinedMhc(config=settings, context=context)).to(device)
    reference = _ComponentModel(PipelinedMhc(config=settings, context=context)).to(device)
    reference.load_state_dict(model.state_dict())
    model = _apply(model, mesh)
    values = torch.linspace(-1, 1, 512).reshape(1, 8, 4, 16).to(device)
    full = values.detach().clone().requires_grad_()
    local = values.chunk(2, dim=1)[dist.get_rank()].detach().clone().requires_grad_()
    expected, actual = reference(full), model(local)
    for output, target in zip(actual, expected):
        torch.testing.assert_close(output, target.chunk(2, dim=1)[dist.get_rank()], rtol=3e-4, atol=3e-5)
    sum(output.square().sum() for output in actual).backward()
    sum(output.square().sum() for output in expected).backward()
    torch.testing.assert_close(local.grad, full.grad.chunk(2, dim=1)[dist.get_rank()], rtol=3e-4, atol=3e-5)
    for name, parameter in model.named_parameters():
        dist.all_reduce(parameter.grad)
        torch.testing.assert_close(parameter.grad, reference.get_parameter(name).grad, rtol=3e-4, atol=3e-5)


def _check_engram(device: torch.device, *, context_parallel: bool) -> None:
    """Compare sparse owner-row and replicated fusion gradients with one full-table reference."""
    cp_size = 2 if context_parallel else 1
    mesh = MeshContext(dp_size=1 if context_parallel else 2, cp_size=cp_size, dp_shard_size=2, ep_size=2)
    mesh.build_meshs(device.type, dist.get_world_size())
    torch.manual_seed(43)
    model = _ComponentModel(Engram(config=small_config(), context={"ep_size": 2, "cp_size": cp_size})).to(device)
    reference = _ComponentModel(Engram(config=small_config(), context={"ep_size": 2, "cp_size": cp_size})).to(device)
    reference.load_state_dict(model.state_dict())
    model = _apply(model, mesh)
    values = torch.linspace(-0.7, 1.3, 64).reshape(1, 8, 2, 4).to(device)
    ids = torch.tensor([[1, 2, 3, 4, 2, 1, 4, 3]], device=device)
    full = values.detach().clone().requires_grad_()
    local = values.chunk(2, dim=1)[dist.get_rank()].detach().clone().requires_grad_()
    local_ids = ids.chunk(2, dim=1)[dist.get_rank()]
    actual = model(local, local_ids)
    # CP retains the global n-gram halo; independent data replicas start separate sequences.
    expected = (reference(full, ids) if context_parallel else
                torch.cat([reference.component(chunk, token_ids)
                           for chunk, token_ids in zip(full.chunk(2, dim=1), ids.chunk(2, dim=1))], dim=1))
    torch.testing.assert_close(actual, expected.chunk(2, dim=1)[dist.get_rank()], rtol=3e-4, atol=3e-5)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(local.grad, full.grad.chunk(2, dim=1)[dist.get_rank()], rtol=3e-4, atol=3e-5)
    for name, parameter in model.named_parameters():
        target = reference.get_parameter(name).grad
        if name.endswith("embed.weight"):
            target = target.chunk(2, dim=0)[dist.get_rank()]
        else:
            dist.all_reduce(parameter.grad)
        torch.testing.assert_close(parameter.grad, target, rtol=3e-4, atol=3e-5)


def _check_shifted_mhc(device: torch.device, *, sequence_parallel: bool) -> None:
    """Advance CP/SP-local states with planner-owned weights in placement validation mode."""
    fused = device.type == "npu"
    tp_size, cp_size = (2, 1) if sequence_parallel else (1, 2)
    mesh = MeshContext(tp_size=tp_size, cp_size=cp_size, dp_shard_size=cp_size,
                       sequence_parallel=sequence_parallel)
    mesh.build_meshs(device.type, dist.get_world_size())
    device_mesh = mesh.device_mesh
    context = {"tp_size": tp_size, "cp_size": cp_size, "sequence_parallel": sequence_parallel}
    config = SimpleNamespace(num_stream=4, hidden_size=128, sinkhorn_iters=20,
                             hc_eps=1e-6, norm_eps=1e-6, use_gamma=False, init_scale=1.0)
    torch.manual_seed(42)
    model = _ComponentModel(PipelinedMhc(config=config, context=context, shifted=True, use_fused_ops=fused)).to(device)
    reference = PipelinedMhc(config=config, shifted=True, use_fused_ops=fused).to(device)
    reference.load_state_dict(model.component.state_dict())
    plan = ShardingPlanner().plan(model, device_mesh, tp_size=tp_size, cp_size=cp_size,
                                  sequence_parallel=sequence_parallel)
    placements = tuple(resolve_placements(plan.modules["component"].in_dst["hidden_streams"],
                                          device_mesh.mesh_dim_names))
    model, _ = apply_sharding_plan(model, plan, mesh, validate_mode=True)

    prefix = (1, 256 if fused else 8)
    dtype = torch.bfloat16 if fused else torch.float32
    generator = torch.Generator().manual_seed(43)
    shapes = ((128,), (4, 128), (4,), (4,), (4, 4))
    state = [torch.randn(*prefix, *shape, generator=generator).to(device, dtype if index < 2 else torch.float32)
             for index, shape in enumerate(shapes)]
    state[-1] = state[-1].softmax(-1)
    full = tuple(value.requires_grad_() for value in state)
    rank = dist.get_rank()
    local = tuple(value.detach().chunk(2, dim=1)[rank].clone().requires_grad_() for value in full)
    inputs = tuple(DTensor.from_local(value, device_mesh, placements) for value in local)
    norm = torch.ones(128, device=device, dtype=dtype)
    expected = reference.advance(*full, norm)
    actual = model.component.advance(*inputs, norm)
    options = {"rtol": 4e-2, "atol": 5e-3} if fused else {"rtol": 3e-4, "atol": 3e-5}
    for output, target in zip(actual, expected):
        assert output.placements == placements, f"Shifted output placements {output.placements}, expected {placements}"
        torch.testing.assert_close(output.to_local(), target.chunk(2, dim=1)[rank], **options)
    sum(output.to_local().float().square().sum() for output in actual).backward()
    sum(output.float().square().sum() for output in expected).backward()
    for value, target in zip(local, full):
        torch.testing.assert_close(value.grad, target.grad.chunk(2, dim=1)[rank], **options)
    for name, parameter in model.component.named_parameters():
        gradient = parameter.grad
        if isinstance(gradient, DTensor):
            gradient = gradient.to_local()
        dist.all_reduce(gradient)
        torch.testing.assert_close(gradient, reference.get_parameter(name).grad, **options)


class _TiedLanguageModel(nn.Module):
    """Exercise the embedding, dense, norm and output families together under TP/SP."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="tied_family_test", tie_word_embeddings=True)
        self.embed_tokens = nn.Embedding(32, 16)
        mlp_config = SimpleNamespace(hidden_size=16, intermediate_size=32, bias=True)
        self.mlp = MLP(config=mlp_config)
        self.situ = MLP(config=mlp_config, activation="situ", state_layout="w1_w3_w2")
        self.norm = RMSNorm(config=SimpleNamespace(hidden_size=16, eps=1e-6))
        self.lm_head = CausalLMHead(config=SimpleNamespace(hidden_size=16, vocab_size=32))
        self.lm_head.weight = self.embed_tokens.weight

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Project logits through a weight shared with the vocabulary lookup."""
        states = self.mlp(x=self.embed_tokens(token_ids))
        return self.lm_head(self.norm(self.situ(states)))


def _check_tied_language_model(device: torch.device) -> None:
    """Compare tied vocab sharding and dense TP with and without loss parallelism."""
    tokens = torch.tensor([[0, 16, 6, 24, 10, 31, 2, 4]], device=device)
    torch.manual_seed(47)
    reference = _TiedLanguageModel().to(device)
    expected = reference(tokens)
    for validate_mode, loss_parallel in ((False, False), (True, False), (False, True), (True, True)):
        model = _TiedLanguageModel().to(device)
        model.load_state_dict(reference.state_dict())
        mesh = MeshContext(tp_size=2, sequence_parallel=True, loss_parallel=loss_parallel)
        mesh.build_meshs(device.type, dist.get_world_size())
        plan = ShardingPlanner().plan(model, mesh.device_mesh, tp_size=2, loss_parallel=loss_parallel)
        model, _ = apply_sharding_plan(model, plan, mesh, validate_mode=validate_mode)
        assert model.lm_head.weight is model.embed_tokens.weight
        output = model(tokens)
        if loss_parallel:
            assert isinstance(output, DTensor)
            torch.testing.assert_close(output.to_local(), expected.chunk(2, dim=-1)[dist.get_rank()],
                                       rtol=3e-4, atol=5e-5)
        else:
            assert not isinstance(output, DTensor)
            torch.testing.assert_close(output, expected, rtol=3e-4, atol=5e-5)


def _run(device_type: str) -> None:
    """Initialize only this worker group's resources and always release them."""
    if device_type == "npu":
        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device(device_type, int(os.environ["LOCAL_RANK"])) if device_type == "npu" else torch.device("cpu")
    dist.init_process_group("hccl" if device_type == "npu" else "gloo", timeout=timedelta(seconds=180))
    try:
        _check_tied_language_model(device)
        _check_mhc(device, sequence_parallel=False)
        _check_mhc(device, sequence_parallel=True)
        _check_shifted_mhc(device, sequence_parallel=False)
        _check_shifted_mhc(device, sequence_parallel=True)
        _check_engram(device, context_parallel=False)
        _check_engram(device, context_parallel=True)
    finally:
        dist.destroy_process_group()


def test_owned_module_layouts_gloo() -> None:
    """Run the two-rank CPU planner/application regression."""
    _run("cpu")


def test_owned_module_layouts_hccl() -> None:
    """Run the same two-rank regression on Ascend HCCL."""
    _run("npu")
