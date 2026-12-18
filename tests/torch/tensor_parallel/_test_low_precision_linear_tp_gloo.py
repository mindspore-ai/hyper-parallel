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
"""CPU Gloo integration worker for LowPrecisionLinear TP/SP dual-mode and FSDP2+TP persistent weights."""

from __future__ import annotations

from contextlib import ExitStack
import copy
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from hyper_parallel import init_device_mesh
from hyper_parallel.components.modules.linear import LowPrecisionLinear
from hyper_parallel.components.optim.mixed_precision_optimizer import Float16OptimizerWithFloat16Params
from hyper_parallel.components.optim.quantized_parameters import (
    build_quantized_shard_placement,
    prepare_quantized_parameters,
)
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.components.quantization.tensor.mxfp8_tensor import MXFP8Tensor
from hyper_parallel.components.quantization.tensor.quantized_tensor import QuantizedTensor
from hyper_parallel.core.distributed_checkpoint.async_persist import build_staged_state_dict
from hyper_parallel.core.dtensor.device_mesh import clear_device_mesh_cache
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.distributed._builder.fsdp_adapter import FSDP2Manager
from hyper_parallel.distributed._builder.planner import ShardingPlanner
from hyper_parallel.distributed.apply import apply_sharding_plan
from hyper_parallel.distributed.mesh import MeshContext, ParallelTopologySpec, resolve_parallel_layout
from hyper_parallel.models.build_options import FSDP2Config
from tests.torch.utils import init_dist_gloo
from tests.ut.components.quantization.test_mxfp8_memory import IdentityMXOps


class _PhysicalIdentityMXOps(IdentityMXOps):
    """CPU identity MX ops emitting CANN-shaped paired scale buffers for FSDP byte packing."""

    @staticmethod
    def dynamic_mx_quant(tensor: torch.Tensor, *, axis: int = -1, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a detached payload copy and a paired-scale tensor matching physical_shapes."""
        del kwargs
        _, row_scale_shape, _, col_scale_shape = MXFP8Tensor.physical_shapes(tensor.shape)
        scale_shape = row_scale_shape if (axis % tensor.ndim) == tensor.ndim - 1 else col_scale_shape
        return tensor.detach().clone(), torch.ones(scale_shape, dtype=torch.uint8, device=tensor.device)

    @classmethod
    def dynamic_mx_quant_dual_axis(cls, tensor: torch.Tensor, **kwargs) -> tuple[torch.Tensor, ...]:
        """Return rowwise and colwise identity payloads with physical paired-scale shapes."""
        del kwargs
        return (*cls.dynamic_mx_quant(tensor, axis=-1), *cls.dynamic_mx_quant(tensor, axis=-2))


def _cpu_mxfp8_strategy() -> MXFP8LinearStrategy:
    """Build an MXFP8 strategy backed by deterministic CPU identity operators."""
    return MXFP8LinearStrategy(MXFP8Quantizer(npu_ops=_PhysicalIdentityMXOps()))


class _ToyMLP(nn.Module):
    """Minimal SwiGLU MLP exercising Colwise + Rowwise Linear TP boundaries and D-22 deferred bias."""

    def __init__(self, hidden_size: int = 128, intermediate_size: int = 256, bias: bool = True) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Evaluate SwiGLU with separate Colwise and Rowwise projections."""
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class _ToyBlockModel(nn.Module):
    """Wrap one MLP under HF naming so ShardingPlanner and FSDP2Manager discover it."""

    def __init__(self, hidden_size: int = 128, intermediate_size: int = 256, bias: bool = True) -> None:
        super().__init__()
        self.mlp = _ToyMLP(hidden_size=hidden_size, intermediate_size=intermediate_size, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward hidden states through the MLP block."""
        return self.mlp(hidden_states)


def _convert_mlp_to_mxfp8(model: _ToyBlockModel) -> _ToyBlockModel:
    """Convert all three MLP projections to LowPrecisionLinear in place."""
    for proj_name in ("gate_proj", "up_proj", "down_proj"):
        setattr(
            model.mlp,
            proj_name,
            LowPrecisionLinear.from_linear(getattr(model.mlp, proj_name), strategy=_cpu_mxfp8_strategy()),
        )
    return model


def _verify_tp2_mode(
    ref_model: _ToyBlockModel,
    full_x: torch.Tensor,
    ref_out: torch.Tensor,
    mesh,
    rank: int,
    *,
    sequence_parallel: bool,
    validate_mode: bool,
) -> dict[str, torch.Tensor]:
    """Run one TP=2 configuration and verify outputs and gradients against single-rank reference."""
    model = copy.deepcopy(ref_model)
    model.zero_grad(set_to_none=True)
    plan = ShardingPlanner().plan(model, mesh, tp_size=2, sequence_parallel=sequence_parallel)
    apply_sharding_plan(model, plan, mesh, validate_mode=validate_mode)

    if sequence_parallel:
        local_x = full_x.detach().chunk(2, dim=1)[rank].clone().requires_grad_(True)
        expected_out = ref_out.detach().chunk(2, dim=1)[rank]
        expected_x_grad = full_x.grad.detach().chunk(2, dim=1)[rank]
        loss_scale = 1.0
    else:
        local_x = full_x.detach().clone().requires_grad_(True)
        expected_out = ref_out.detach()
        expected_x_grad = full_x.grad.detach()
        # Replicated output is evaluated on all TP ranks; normalize local objective so sum_r L_r == L_global.
        loss_scale = 0.5

    out = model(local_x)
    torch.testing.assert_close(out, expected_out, rtol=1e-5, atol=1e-5)

    (out.square().sum() * loss_scale).backward()
    if sequence_parallel:
        torch.testing.assert_close(local_x.grad, expected_x_grad, rtol=1e-5, atol=1e-5)
    else:
        reduced_x_grad = local_x.grad.detach().clone()
        dist.all_reduce(reduced_x_grad, op=dist.ReduceOp.SUM)
        torch.testing.assert_close(reduced_x_grad, expected_x_grad, rtol=1e-5, atol=1e-5)

    for proj_name in ("gate_proj", "up_proj"):
        proj = getattr(model.mlp, proj_name)
        ref_proj = getattr(ref_model.mlp, proj_name)
        torch.testing.assert_close(proj.weight.grad, ref_proj.weight.grad.chunk(2, dim=0)[rank], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(proj.bias.grad, ref_proj.bias.grad.chunk(2, dim=0)[rank], rtol=1e-5, atol=1e-5)

    torch.testing.assert_close(
        model.mlp.down_proj.weight.grad,
        ref_model.mlp.down_proj.weight.grad.chunk(2, dim=1)[rank],
        rtol=1e-5,
        atol=1e-5,
    )
    bias_grad = model.mlp.down_proj.bias.grad.detach().clone()
    dist.all_reduce(bias_grad, op=dist.ReduceOp.SUM)
    torch.testing.assert_close(bias_grad, ref_model.mlp.down_proj.bias.grad, rtol=1e-5, atol=1e-5)
    return {name: param.grad.detach().clone() for name, param in model.named_parameters()}


def test_tp2_sp_and_dual_mode_parity() -> None:
    """Verify 2-rank TP=2 (SP=False/True, production & validate) against single-rank reference."""
    clear_device_mesh_cache()
    rank = init_dist_gloo()
    mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("tp",))
    torch.manual_seed(2026)
    ref_model = _convert_mlp_to_mxfp8(_ToyBlockModel(hidden_size=128, intermediate_size=256, bias=True)).float()
    full_x = torch.randn(2, 8, 128, dtype=torch.float32, requires_grad=True)
    ref_out = ref_model(full_x)
    ref_out.square().sum().backward()

    for sequence_parallel in (False, True):
        prod_grads = _verify_tp2_mode(
            ref_model, full_x, ref_out, mesh, rank, sequence_parallel=sequence_parallel, validate_mode=False,
        )
        val_grads = _verify_tp2_mode(
            ref_model, full_x, ref_out, mesh, rank, sequence_parallel=sequence_parallel, validate_mode=True,
        )
        for name, prod_grad in prod_grads.items():
            torch.testing.assert_close(prod_grad, val_grads[name], rtol=1e-5, atol=1e-5)

    # Also verify dp_shard_size=1 x tp_size=2 FSDP2 (single-axis forward -> dual-axis backward buffer transition).
    dp1_spec = ParallelTopologySpec(
        tp_size=2, cp_size=1, pp_size=1, ep_size=1,
        dp_shard_size=1, edp_shard_size=1,
        sequence_parallel=False, loss_parallel=False,
    )
    dp1_ctx = MeshContext.from_layout(resolve_parallel_layout(dp1_spec, world_size=2))
    dp1_ctx.build_meshs("cpu", world_size=2)
    dp1_model, dp1_opt = _build_fsdp2_tp2_setup(dp1_ctx, validate_mode=False, dp_shard_size=1)
    dp1_opt.zero_grad()
    dp1_model(full_x.detach().to(torch.bfloat16).requires_grad_(True)).float().square().mean().backward()
    dp1_opt.step()


def _build_fsdp2_tp2_setup(mesh_ctx: MeshContext, *, validate_mode: bool, dp_shard_size: int = 2):
    """Build an FSDP2 x TP=2 LowPrecisionLinear model and optimizer."""
    torch.manual_seed(719)
    model = _convert_mlp_to_mxfp8(_ToyBlockModel(hidden_size=128, intermediate_size=256, bias=False))
    model = model.to(dtype=torch.bfloat16)
    plan = ShardingPlanner().plan(model, mesh_ctx, tp_size=2, sequence_parallel=False)
    model, source_shard_info = apply_sharding_plan(model, plan, mesh_ctx, validate_mode=validate_mode)

    fsdp_cfg = FSDP2Config(
        dp_shard_size=dp_shard_size,
        edp_shard_size=dp_shard_size,
        wrapper_class=["_ToyMLP"],
        comm_fusion=False,
    )
    manager = FSDP2Manager(fsdp_cfg, mesh_ctx, fp32_main_params=True)
    with patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh", return_value=torch.device("cpu")):
        manager.parallelize(
            model,
            source_shard_info=source_shard_info,
            placement_factory=build_quantized_shard_placement,
        )

    for name, parameter in model.named_parameters():
        parameter.model_name = name
        parameter.main_grad = None
    leaf = AdamW(model.parameters(), lr=1e-2)
    raw = ChainedOptimizer(model, {"adamw": leaf})
    optimizer = Float16OptimizerWithFloat16Params(raw, model)
    prepare_quantized_parameters(model)
    return model, optimizer


def test_fsdp2_tp2_persistent_quantized_weights() -> None:
    """Verify 4-rank FSDP2(dp_shard=2) x TP=2 training with persistent QuantizedTensor weights in DTensor."""
    clear_device_mesh_cache()
    rank = init_dist_gloo()
    dp_rank = rank // 2

    spec = ParallelTopologySpec(
        tp_size=2,
        cp_size=1,
        pp_size=1,
        ep_size=1,
        dp_shard_size=2,
        edp_shard_size=1,
        sequence_parallel=False,
        loss_parallel=False,
    )
    mesh_ctx = MeshContext.from_layout(resolve_parallel_layout(spec, world_size=4))
    mesh_ctx.build_meshs("cpu", world_size=4)

    for validate_mode in (False, True):
        model, optimizer = _build_fsdp2_tp2_setup(mesh_ctx, validate_mode=validate_mode)
        qparams = [param for param in model.parameters() if isinstance(param.to_local(), QuantizedTensor)]
        assert len(qparams) == 3
        before = [param.main_param.to_local().detach().clone() for param in qparams]

        torch.manual_seed(900 + dp_rank)
        local_batch = torch.randn(2, 8, 128, dtype=torch.bfloat16)

        for _ in range(2):
            optimizer.zero_grad()
            with ExitStack() as stack:
                for param in qparams:
                    stack.enter_context(
                        patch.object(
                            param.to_local().quantizer,
                            "quantize_parameter",
                            side_effect=AssertionError("Persistent weight must not be re-quantized during forward"),
                        )
                    )
                out = model(local_batch.detach().requires_grad_(True))
                for owner in model.mlp.hsdp_scheduler.hsdp_state.hsdp_params:
                    # Under TP > 1, origin_is_dtensor=True causes FSDP2 to wrap QuantizedTensor in DTensor.
                    assert isinstance(owner.sharded_param, DTensor)
                loss = out.float().square().mean()
                loss.backward()
            assert torch.isfinite(loss)
            optimizer.step()

        for param, initial in zip(qparams, before):
            assert not torch.equal(initial, param.main_param.to_local())

        model_state = build_staged_state_dict(model.state_dict())
        optimizer_state = build_staged_state_dict(optimizer.state_dict())
        assert all(not isinstance(value.to_local(), QuantizedTensor) for value in model_state.values())

        with torch.no_grad():
            expected_loss = model(local_batch).float().square().mean()
        restored, restored_opt = _build_fsdp2_tp2_setup(mesh_ctx, validate_mode=validate_mode)
        restored.load_state_dict(model_state)
        restored_opt.load_state_dict(optimizer_state)
        with torch.no_grad():
            actual_loss = restored(local_batch).float().square().mean()
        torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
