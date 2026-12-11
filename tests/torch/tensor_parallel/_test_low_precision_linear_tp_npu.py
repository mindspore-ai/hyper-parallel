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
"""Real Ascend A5 NPU verification worker for LowPrecisionLinear TP/SP/FSDP2 (MXFP8 & HiFloat8)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
import copy
import os
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from torch import nn

from hyper_parallel import init_device_mesh
from hyper_parallel.components.modules.linear import (
    LowPrecisionLinear,
    replace_hif8_linear,
    replace_mxfp8_linear,
)
from hyper_parallel.components.optim.mixed_precision_optimizer import Float16OptimizerWithFloat16Params
from hyper_parallel.components.optim.quantized_parameters import (
    build_quantized_shard_placement,
    prepare_quantized_parameters,
)
from hyper_parallel.components.quantization.functional.hifloat8_linear_func import HiFloat8LinearStrategy
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.tensor.quantized_tensor import QuantizedTensor
from hyper_parallel.core.distributed_checkpoint.async_persist import build_staged_state_dict
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.apply import apply_sharding_plan
from hyper_parallel.distributed.mesh import MeshContext, ParallelTopologySpec, resolve_parallel_layout
from hyper_parallel.models.build_options import FSDP2Config


@pytest.fixture(scope="module", name="a5_hccl_ready")
def _a5_hccl_ready() -> Iterator[int]:
    """Require real Ascend A5 hardware and initialize HCCL for the requested rank count."""
    clear_device_mesh_cache()
    if not torch_npu.npu.is_available():
        pytest.skip("Ascend NPU is unavailable")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch_npu.npu.set_device(local_rank)
    device_name = torch_npu.npu.get_device_name()
    if not any(marker in device_name for marker in ("Ascend950", "Ascend910_95")):
        pytest.skip(f"Real MXFP8/HiFloat8 Linear TP verification requires Ascend A5, got {device_name}")
    dist.init_process_group("hccl")
    yield dist.get_rank()
    clear_device_mesh_cache()
    dist.destroy_process_group()


class _A5SwiGLUMLP(nn.Module):
    """Transformer SwiGLU MLP with separate Colwise and Rowwise projections."""

    def __init__(self, hidden_size: int = 128, intermediate_size: int = 256, bias: bool = True) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute SwiGLU projection."""
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class _A5BlockModel(nn.Module):
    """Single-block model using standard HF FQN layout."""

    def __init__(self, hidden_size: int = 128, intermediate_size: int = 256, bias: bool = True) -> None:
        super().__init__()
        self.mlp = _A5SwiGLUMLP(hidden_size=hidden_size, intermediate_size=intermediate_size, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward hidden states through the MLP block."""
        return self.mlp(hidden_states)


def _convert_model_recipe(model: _A5BlockModel, recipe: str, tp_size: int) -> _A5BlockModel:
    """Replace all MLP Linear leaves with real A5 MXFP8 or HiFloat8 LowPrecisionLinear modules."""
    replacer = replace_mxfp8_linear if recipe == "mxfp8" else replace_hif8_linear
    context = {"tp_size": tp_size}
    for proj_name in ("gate_proj", "up_proj", "down_proj"):
        fqn = f"model.layers.0.mlp.{proj_name}"
        converted = replacer(module=getattr(model.mlp, proj_name), module_fqn=fqn, context=context)
        setattr(model.mlp, proj_name, converted)
    return model


def _cosine_sim(lhs: torch.Tensor, rhs: torch.Tensor) -> float:
    """Compute flattened FP32 cosine similarity between two tensors."""
    lhs_flat = lhs.float().flatten()
    rhs_flat = rhs.float().flatten()
    return float((torch.dot(lhs_flat, rhs_flat) / (lhs_flat.norm() * rhs_flat.norm())).item())


@pytest.mark.parametrize("recipe", ["mxfp8", "hif8"])
def test_a5_single_card_kernels_and_dtensor_unwrap(a5_hccl_ready: int, recipe: str) -> None:
    """Verify real A5 MXFP8/HiFloat8 kernels, TP=2 shard math, and persistent DTensor(QuantizedTensor) unwrap."""
    del a5_hccl_ready
    torch.manual_seed(2026)
    bf16_model = _A5BlockModel(hidden_size=128, intermediate_size=256, bias=True).to(device="npu", dtype=torch.bfloat16)
    lp_model = _convert_model_recipe(copy.deepcopy(bf16_model), recipe=recipe, tp_size=2)

    x_bf16 = torch.randn(2, 16, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
    x_lp = x_bf16.detach().clone().requires_grad_(True)

    out_bf16 = bf16_model(x_bf16)
    out_bf16.float().square().mean().backward()
    out_lp = lp_model(x_lp)
    out_lp.float().square().mean().backward()

    assert _cosine_sim(out_lp, out_bf16) > 0.995
    assert _cosine_sim(x_lp.grad, x_bf16.grad) > 0.995

    # Verify exact TP=2 Colwise + Rowwise shard equivalence on real A5 hardware kernels:
    # MXFP8 1x32 block scaling is invariant along Colwise Shard(0) and 32-aligned Rowwise Shard(1)!
    if recipe == "mxfp8":
        partial_sum = torch.zeros_like(out_lp)
        for tp_rank in range(2):
            g_w = lp_model.mlp.gate_proj.weight.detach().chunk(2, dim=0)[tp_rank]
            g_b = lp_model.mlp.gate_proj.bias.detach().chunk(2, dim=0)[tp_rank]
            u_w = lp_model.mlp.up_proj.weight.detach().chunk(2, dim=0)[tp_rank]
            u_b = lp_model.mlp.up_proj.bias.detach().chunk(2, dim=0)[tp_rank]
            d_w = lp_model.mlp.down_proj.weight.detach().chunk(2, dim=1)[tp_rank]

            g_layer = LowPrecisionLinear(128, 128, bias=True, strategy=MXFP8LinearStrategy()).to("npu", torch.bfloat16)
            u_layer = LowPrecisionLinear(128, 128, bias=True, strategy=MXFP8LinearStrategy()).to("npu", torch.bfloat16)
            d_layer = LowPrecisionLinear(128, 128, bias=False, strategy=MXFP8LinearStrategy()).to("npu", torch.bfloat16)
            g_layer.weight.data.copy_(g_w)
            g_layer.bias.data.copy_(g_b)
            u_layer.weight.data.copy_(u_w)
            u_layer.bias.data.copy_(u_b)
            d_layer.weight.data.copy_(d_w)
            partial_sum = partial_sum + d_layer(F.silu(g_layer(x_lp.detach())) * u_layer(x_lp.detach()))
        partial_sum = partial_sum + lp_model.mlp.down_proj.bias.detach()
        torch.testing.assert_close(partial_sum, out_lp.detach(), rtol=1e-2, atol=1e-2)

    # Verify persistent DTensor(QuantizedTensor) unwrapping with real A5 quantized tensors and zero forward quant.
    fake_tp_mesh = init_device_mesh("npu", (2,), mesh_dim_names=("tp",), rank_list=(0, 1), init_backend=False)
    strategy = MXFP8LinearStrategy() if recipe == "mxfp8" else HiFloat8LinearStrategy()
    dt_layer = LowPrecisionLinear(128, 128, bias=False, strategy=strategy).to(device="npu", dtype=torch.bfloat16)
    _, quantizer, _ = dt_layer.quantized_parameter_specs()[0]
    raw_shard = torch.randn(64, 128, device="npu", dtype=torch.bfloat16)
    qweight = quantizer.quantize_parameter(raw_shard)
    qweight.requires_grad_(True)
    dt_layer.weight = nn.Parameter(DTensor.from_local(qweight, fake_tp_mesh, (Shard(0),)), requires_grad=True)

    act = torch.randn(2, 16, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
    with patch.object(
        quantizer,
        "quantize_parameter",
        side_effect=AssertionError("Persistent A5 QuantizedTensor must not be re-quantized in forward"),
    ):
        y = dt_layer(act)
        y.float().square().mean().backward()
    assert y.shape == (2, 16, 64)
    assert act.grad is not None and dt_layer.weight.grad is not None
    assert tuple(dt_layer.weight.grad.shape) == (64, 128)

    # Verify real A5 FSDP2 + persistent quantized weights + multi-step optimizer update + checkpoint resume.
    spec = ParallelTopologySpec(
        tp_size=1, cp_size=1, pp_size=1, ep_size=1,
        dp_shard_size=1, edp_shard_size=1,
        sequence_parallel=False, loss_parallel=False,
    )
    mesh_ctx = MeshContext.from_layout(resolve_parallel_layout(spec, world_size=1))
    mesh_ctx.build_meshs("npu", world_size=1)
    fsdp_model, optimizer = _build_a5_fsdp2_tp(
        mesh_ctx, recipe, tp_size=1, sequence_parallel=False, validate_mode=False,
    )
    qparams = [p for p in fsdp_model.parameters() if isinstance(p.to_local(), QuantizedTensor)]
    assert len(qparams) == 3
    for _ in range(2):
        optimizer.zero_grad()
        loss = fsdp_model(x_lp.detach().requires_grad_(True)).float().square().mean()
        loss.backward()
        optimizer.step()
    model_state = build_staged_state_dict(fsdp_model.state_dict())
    restored, _ = _build_a5_fsdp2_tp(mesh_ctx, recipe, tp_size=1, sequence_parallel=False, validate_mode=False)
    restored.load_state_dict(model_state)
    with torch.no_grad():
        torch.testing.assert_close(
            restored(x_lp.detach()).float().square().mean(),
            fsdp_model(x_lp.detach()).float().square().mean(),
            rtol=0,
            atol=0,
        )


def _build_a5_fsdp2_tp(
    mesh_ctx: MeshContext, recipe: str, *, tp_size: int, sequence_parallel: bool, validate_mode: bool,
):
    """Build an A5 FSDP2 x TP model with persistent quantized weights."""
    torch.manual_seed(719)
    model = _A5BlockModel(hidden_size=128, intermediate_size=256, bias=False).to(device="npu", dtype=torch.bfloat16)
    model = _convert_model_recipe(model, recipe=recipe, tp_size=tp_size)
    if tp_size > 1:
        plan = ShardingPlanner().plan(model, mesh_ctx, tp_size=tp_size, sequence_parallel=sequence_parallel)
        model, source_shard_info = apply_sharding_plan(model, plan, mesh_ctx, validate_mode=validate_mode)
    else:
        source_shard_info = None

    fsdp_cfg = FSDP2Config(dp_shard_size=1, edp_shard_size=1, wrapper_class=["_A5SwiGLUMLP"], comm_fusion=False)
    manager = FSDP2Manager(fsdp_cfg, mesh_ctx, fp32_main_params=True)
    manager.parallelize(model, source_shard_info=source_shard_info, placement_factory=build_quantized_shard_placement)

    for name, parameter in model.named_parameters():
        parameter.model_name = name
        parameter.main_grad = None
    leaf = AdamW(model.parameters(), lr=1e-2)
    raw = ChainedOptimizer(model, {"adamw": leaf})
    optimizer = Float16OptimizerWithFloat16Params(raw, model)
    prepare_quantized_parameters(model)
    return model, optimizer


@pytest.mark.parametrize("recipe", ["mxfp8", "hif8"])
def test_a5_two_card_hccl_tp_sp_and_fsdp2(a5_hccl_ready: int, recipe: str) -> None:
    """Run real 2-card A5 HCCL TP=2 + SP=False/True + dual-mode + FSDP2 persistent quantized weight training."""
    rank = a5_hccl_ready
    tp_mesh = init_device_mesh("npu", (2,), mesh_dim_names=("tp",))

    torch.manual_seed(2026)
    ref_model = _A5BlockModel(hidden_size=128, intermediate_size=256, bias=True).to(device="npu", dtype=torch.bfloat16)
    ref_model = _convert_model_recipe(ref_model, recipe=recipe, tp_size=1)
    full_x = torch.randn(2, 16, 128, device="npu", dtype=torch.bfloat16, requires_grad=True)
    ref_out = ref_model(full_x)
    ref_out.float().square().sum().backward()

    for sequence_parallel in (False, True):
        for validate_mode in (False, True):
            model = copy.deepcopy(ref_model)
            model.zero_grad(set_to_none=True)
            plan = ShardingPlanner().plan(model, tp_mesh, tp_size=2, sequence_parallel=sequence_parallel)
            apply_sharding_plan(model, plan, tp_mesh, validate_mode=validate_mode)
            if sequence_parallel:
                local_x = full_x.detach().chunk(2, dim=1)[rank].contiguous().requires_grad_(True)
                expected_out = ref_out.detach().chunk(2, dim=1)[rank]
            else:
                local_x = full_x.detach().clone().requires_grad_(True)
                expected_out = ref_out.detach()
            out = model(local_x)
            assert _cosine_sim(out, expected_out) > 0.999
            out.float().square().sum().backward()
            assert local_x.grad is not None and torch.isfinite(local_x.grad).all()

    for sequence_parallel in (False, True):
        spec = ParallelTopologySpec(
            tp_size=2, cp_size=1, pp_size=1, ep_size=1,
            dp_shard_size=1, edp_shard_size=1,
            sequence_parallel=sequence_parallel, loss_parallel=False,
        )
        mesh_ctx = MeshContext.from_layout(resolve_parallel_layout(spec, world_size=2))
        mesh_ctx.build_meshs("npu", world_size=2)
        model, optimizer = _build_a5_fsdp2_tp(
            mesh_ctx, recipe, tp_size=2, sequence_parallel=sequence_parallel, validate_mode=False,
        )
        qparams = [p for p in model.parameters() if isinstance(p.to_local(), QuantizedTensor)]
        assert len(qparams) == 3
        before = [p.main_param.to_local().detach().clone() for p in qparams]

        torch.manual_seed(910)
        batch = torch.randn(2, 16, 128, device="npu", dtype=torch.bfloat16)
        local_batch = batch.chunk(2, dim=1)[rank].contiguous() if sequence_parallel else batch

        for _ in range(2):
            optimizer.zero_grad()
            with ExitStack() as stack:
                for param in qparams:
                    stack.enter_context(
                        patch.object(
                            param.to_local().quantizer,
                            "quantize_parameter",
                            side_effect=AssertionError("Persistent A5 weight must not re-quantize in forward"),
                        )
                    )
                loss = model(local_batch.detach().requires_grad_(True)).float().square().mean()
                loss.backward()
            assert torch.isfinite(loss)
            optimizer.step()

        for param, initial in zip(qparams, before):
            assert not torch.equal(initial, param.main_param.to_local())

        model_state = build_staged_state_dict(model.state_dict())
        opt_state = build_staged_state_dict(optimizer.state_dict())
        with torch.no_grad():
            expected_loss = model(local_batch).float().square().mean()
        restored, restored_opt = _build_a5_fsdp2_tp(
            mesh_ctx, recipe, tp_size=2, sequence_parallel=sequence_parallel, validate_mode=False,
        )
        restored.load_state_dict(model_state)
        restored_opt.load_state_dict(opt_state)
        with torch.no_grad():
            actual_loss = restored(local_batch).float().square().mean()
        torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
