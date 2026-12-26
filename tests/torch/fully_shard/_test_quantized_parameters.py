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
"""A5 FSDP training with optimizer-maintained weights for every quantized recipe."""

import os
from collections.abc import Iterator
from contextlib import ExitStack
from typing import Optional
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch_npu
from torch import nn

from hyper_parallel import DeviceMesh, fully_shard, init_device_mesh
from hyper_parallel.components.quantization.functional.base_gmm_func import GroupedLinear
from hyper_parallel.components.modules.linear import LowPrecisionLinear
from hyper_parallel.components.modules.moe.grouped_experts.quantized_grouped_experts import (
    QuantizedGroupedExperts,
)
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.components.optim.quantized_parameters import (
    prepare_quantized_parameters,
)
from hyper_parallel.components.optim.mixed_precision_optimizer import Float16OptimizerWithFloat16Params
from hyper_parallel.components.quantization.functional.fake_w4a8_gmm_func import FakeW4A8GroupedLinear
from hyper_parallel.components.quantization.functional.hifloat8_gmm_func import HiFloat8GroupedLinear
from hyper_parallel.components.quantization.functional.hifloat8_linear_func import HiFloat8LinearStrategy
from hyper_parallel.components.quantization.functional.mxfp8_gmm_func import MXFP8GroupedLinear
from hyper_parallel.components.quantization.functional.mxfp8_linear_func import MXFP8LinearStrategy
from hyper_parallel.components.quantization.functional.w4a8_gmm_func import W4A8GroupedLinear
from hyper_parallel.components.quantization.quantizers.mxfp8 import MXFP8Quantizer
from hyper_parallel.components.quantization.tensor.quantized_tensor import QuantizedTensor
from hyper_parallel.core.distributed_checkpoint.async_persist import build_staged_state_dict
from hyper_parallel.core.activation_memory import checkpoint_wrapper
from hyper_parallel.core.fully_shard.extension import FSDPGatherContext
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer


@pytest.fixture(scope="module", name="fsdp_mesh")
def _fsdp_mesh() -> Iterator[DeviceMesh]:
    """Require real A5 kernels and initialize the two-rank HCCL group."""
    if not torch_npu.npu.is_available():
        pytest.skip("Native quantized parameter training requires Ascend A5")
    torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
    name = torch_npu.npu.get_device_name()
    if not any(marker in name for marker in ("Ascend950", "Ascend910_95")):
        pytest.skip(f"Native quantized parameter training requires A5, got {name}")
    dist.init_process_group("hccl")
    mesh = init_device_mesh("npu", (dist.get_world_size(),), mesh_dim_names=("fsdp",))
    yield mesh
    dist.destroy_process_group()


class ExpertModel(nn.Module):
    """Exercise expert-major computation under a root FSDP boundary."""

    def __init__(self, strategy: GroupedLinear, experts: int) -> None:
        """Construct expert parameters with a replacement-selected compute recipe."""
        super().__init__()
        self.experts = QuantizedGroupedExperts(
            config=GroupedExpertsConfig(
                num_experts=experts, hidden_size=64, intermediate_size=128, num_layers=1, routing_weight_mode="output",
            ),
            strategy=strategy,
        )
        nn.init.normal_(self.experts.gate_up_proj, std=0.02)
        nn.init.normal_(self.experts.down_proj, std=0.02)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Use two routed tokens per expert, including uneven expert sharding.

        Args:
            inputs: Current input activations.
        """
        counts = torch.full((self.experts.config.num_experts,), 2, dtype=torch.int64, device=inputs.device)
        return self.experts.forward_expert_major(inputs, counts)


def _build(mesh, recipe: str, experts: Optional[int], fp32_main_params: bool, dtype: torch.dtype,
           reshard_after_forward: bool = True, recompute: bool = False):
    """Create real computation modules and bind floating optimizer weights."""
    torch.manual_seed(719)
    strategies = {
        "mxfp8": MXFP8GroupedLinear, "fake_w4a8": FakeW4A8GroupedLinear,
        "w4a8": W4A8GroupedLinear, "hif8": HiFloat8GroupedLinear,
    }
    if recipe == "mxfp8_2d":
        quantizer = MXFP8Quantizer(enable_2d_quantization=True)
        strategy = MXFP8LinearStrategy(quantizer) if experts is None else MXFP8GroupedLinear(quantizer)
    elif experts is None:
        strategy = HiFloat8LinearStrategy() if recipe == "hif8" else MXFP8LinearStrategy()
    else:
        strategy = strategies[recipe]()
    if experts is None:
        # HiF8 deliberately splits an unaligned matrix and must share its scale.
        rows = 129 if recipe == "hif8" else 128
        model = nn.Sequential(LowPrecisionLinear(64, rows, strategy=strategy))
        tokens = 8
    else:
        model = ExpertModel(strategy, experts)
        tokens = experts * 2
    model = model.to(device="npu", dtype=dtype)
    for parameter in model.parameters():
        parameter.fsdp_full_recompute = recompute
    if recompute:
        model = checkpoint_wrapper(model)
    fully_shard(model, mesh=mesh, reshard_after_forward=reshard_after_forward,
                mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16), comm_fusion=False)
    for name, parameter in model.named_parameters():
        parameter.model_name = name
        parameter.main_grad = None
    leaf = AdamW(model.parameters(), lr=1e-3)
    raw = ChainedOptimizer(model, {"adamw": leaf})
    optimizer = Float16OptimizerWithFloat16Params(raw, model) if fp32_main_params else raw
    prepare_quantized_parameters(model)
    inputs = torch.randn(tokens, 64, dtype=torch.bfloat16, device="npu")
    return model, optimizer, inputs


def _train_and_resume(mesh, recipe: str, experts: Optional[int], fp32_main_params: bool, dtype: torch.dtype,
                      reshard_after_forward: bool, recompute: bool) -> None:
    """Check training without forward weight quantization and exact resume loss."""
    model, optimizer, inputs = _build(mesh, recipe, experts, fp32_main_params, dtype, reshard_after_forward, recompute)
    parameters = [parameter for parameter in model.parameters()
                  if isinstance(parameter.to_local(), QuantizedTensor)]
    local_weights = [parameter.to_local() for parameter in parameters]
    assert all(weight.dtype == torch.bfloat16 for weight in local_weights)
    if recipe == "mxfp8_2d":
        assert local_weights
        assert all(weight.row_data is weight.col_data for weight in local_weights)
    for parameter in parameters:
        assert parameter.requires_grad
        assert parameter.main_param is not parameter
        assert parameter.main_param.dtype == torch.float32
        assert parameter.main_param.to_local().untyped_storage().nbytes() > 0 or not parameter.to_local().numel()
    before = [parameter.main_param.to_local().detach().clone() for parameter in parameters]
    for _ in range(2):
        optimizer.zero_grad()
        with ExitStack() as stack:
            for weight in local_weights:
                stack.enter_context(patch.object(
                    weight.quantizer, "quantize_parameter",
                    side_effect=AssertionError("Unexpected weight quantization"),
                ))
            loss = model(inputs.detach().requires_grad_()).float().square().mean()
            for owner in model.hsdp_scheduler.hsdp_state.hsdp_params:
                if owner.uses_fsdp_extension:
                    names = owner.sharded_param.to_local().fsdp_gather_names(owner._extension_gather_context)
                    full = owner.unsharded_param
                    full = full.to_local() if isinstance(full, DTensor) else full
                    for name in names:
                        assert (getattr(full, name) is not None) == (not reshard_after_forward)
            loss.backward()
            for owner in model.hsdp_scheduler.hsdp_state.hsdp_params:
                if owner.uses_fsdp_extension:
                    full = owner.unsharded_param
                    full = full.to_local() if isinstance(full, DTensor) else full
                    assert all(buffer.untyped_storage().nbytes() == 0 for buffer in full._fsdp_gather_buffers)
        assert torch.isfinite(loss)
        optimizer.step()
        if recipe == "mxfp8_2d":
            for parameter in parameters:
                weight = parameter.to_local()
                assert weight.row_data is weight.col_data
                reference = weight.quantizer.quantize_parameter(parameter.main_param.to_local().bfloat16())
                for name in ("row_data", "row_scale", "col_scale"):
                    actual = getattr(weight, name).view(torch.uint8)
                    assert torch.equal(actual, getattr(reference, name).view(torch.uint8))
    for parameter, initial in zip(parameters, before):
        if initial.numel():
            assert not torch.equal(initial, parameter.main_param.to_local())
    model_state = build_staged_state_dict(model.state_dict())
    optimizer_state = build_staged_state_dict(optimizer.state_dict())
    assert all(not isinstance(value.to_local(), QuantizedTensor) for value in model_state.values())
    with torch.no_grad():
        expected = model(inputs).float().square().mean()
    restored, restored_optimizer, _ = _build(
        mesh, recipe, experts, fp32_main_params, dtype, reshard_after_forward, recompute,
    )
    restored.load_state_dict(model_state)
    restored_optimizer.load_state_dict(optimizer_state)
    with torch.no_grad():
        actual = restored(inputs).float().square().mean()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("recipe,experts,fp32_main_params,dtype,reshard_after_forward,recompute", [
    (recipe, experts, main, torch.bfloat16, True, False)
    for recipe in ("mxfp8", "fake_w4a8", "w4a8", "hif8")
    for experts, main in ((1, True), (3, True))
] + [("mxfp8", None, True, torch.bfloat16, True, False),
     ("hif8", None, True, torch.bfloat16, True, False),
     ("mxfp8", 3, True, torch.float16, True, False)] + [
    ("mxfp8", experts, True, torch.bfloat16, reshard, replay)
    for experts in (None, 3)
    for reshard, replay in ((False, False), (True, True), (False, True))
] + [
    ("mxfp8_2d", experts, True, torch.bfloat16, reshard, replay)
    for experts, reshard, replay in ((None, True, False), (1, True, False), (3, False, False), (3, True, True))
])
def test_persistent_weights(
    fsdp_mesh: DeviceMesh, recipe: str, experts: Optional[int], fp32_main_params: bool, dtype: torch.dtype,
    reshard_after_forward: bool, recompute: bool,
) -> None:
    """Train and resume expert/Dense weights, including empty and uneven shards.

    Args:
        fsdp_mesh: Two-rank NPU mesh.
        recipe: Weight format under test.
        experts: Expert count, or None for Dense.
        fp32_main_params: Retain FP32 update weights when True.
        dtype: Original model parameter dtype.
        reshard_after_forward: Release complete forward payloads when True.
        recompute: Replay forward through activation checkpointing.
    """
    _train_and_resume(fsdp_mesh, recipe, experts, fp32_main_params, dtype, reshard_after_forward, recompute)


@pytest.mark.parametrize("experts", [1, 3, 4])
def test_w4a8_native_gather(fsdp_mesh: DeviceMesh, experts: int) -> None:
    """Compare actual HCCL reshard and rebuild against unsharded native GMM in both directions.

    Args:
        fsdp_mesh: Two-rank HCCL mesh.
        experts: Empty, padded or evenly divided expert shards.
    """
    world = fsdp_mesh.size()
    width = (experts + world - 1) // world
    start = dist.get_rank() * width
    generator = torch.Generator().manual_seed(719)
    weight = torch.randn(experts, 128, 256, generator=generator, dtype=torch.bfloat16).to("npu")
    strategy = W4A8GroupedLinear()
    quantizer = strategy.quantizer
    direct = quantizer.quantize(weight, role="weight", rowwise=True, colwise=True)
    shard = quantizer.quantize_parameter(weight[start:start + width])
    shard.fsdp_full_recompute = True
    offsets = torch.arange(1, experts + 1, dtype=torch.int64, device="npu") * 16
    full = None
    saved_row = None
    for phase in ("forward", "backward"):
        context = FSDPGatherContext(tuple(weight.shape), (width, 128, 256), phase, True, world)
        packet, metadata = shard.fsdp_pre_all_gather(context)
        gathered = torch.empty(packet.numel() * world, dtype=packet.dtype, device=packet.device)
        dist.all_gather_into_tensor(gathered, packet)
        previous = full
        full = shard.fsdp_post_all_gather(gathered, metadata, out=previous)
        if previous is not None:
            assert previous is full, f"Expected stable parameter {id(previous)}, got {id(full)}"
            assert full.row_data is not saved_row, f"Reused released NZ operand {id(saved_row)}"
        directions = (("row", "NT", 256),) if phase == "forward" else (("row", "NT", 256), ("col", "NN", 128))
        for direction, layout, features in directions:
            actual_scale = getattr(full, f"{direction}_scale")
            reference_scale = getattr(direct, f"{direction}_scale")
            torch.testing.assert_close(actual_scale, reference_scale, rtol=0, atol=0, check_stride=True)
            inputs = torch.randn(experts * 16, features, generator=generator, dtype=torch.bfloat16).to("npu")
            activation = quantizer.quantize(inputs, rowwise=True)
            kwargs = {
                "layout": layout,
                "group_list": offsets,
                "group_type": 0,
                "group_list_type": 0,
                "output_dtype": torch.bfloat16,
            }
            expected = strategy.grouped_matmul(activation, direct, **kwargs)
            actual = strategy.grouped_matmul(activation, full, **kwargs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        saved_row = full.row_data
        size = saved_row.untyped_storage().nbytes()
        full.fsdp_free_unsharded()
        assert full.row_data is None and full.col_data is None, f"Expected released NZ weights in {phase}"
        remaining = saved_row.untyped_storage().nbytes()
        assert remaining == size > 0, f"Expected live saved NZ storage of {size} bytes, got {remaining}"
        for buffer in full._fsdp_gather_buffers:
            allocated = buffer.untyped_storage().nbytes()
            assert allocated == 0, f"Expected zero bytes after releasing the ND buffer, got {allocated}"
