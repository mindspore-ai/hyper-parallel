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
"""FP32 main-parameter offload system-test workers."""

import gc
from typing import Any, Dict, Tuple

import torch
import torch.distributed as dist

from hyper_parallel import SkipDTensorDispatch, init_device_mesh
from hyper_parallel.components.optim.mixed_precision_optimizer import Float16OptimizerWithFloat16Params
from hyper_parallel.core.fully_shard.api import fully_shard
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.core.optimizer import Muon
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.core.optimizer.swap_optimizer import is_swap_optimizer
from hyper_parallel.trainer.base import _attach_optimizer_swap
from hyper_parallel.trainer.config.optimization import OptimizerSwapConfig
from tests.torch.utils import init_dist

_INPUT_DIM = 8
_HIDDEN_DIM = 16
_OUTPUT_DIM = 8
_TRAIN_STEPS = 3
_MODEL_SEED = 217
_RTOL = 1e-5
_ATOL = 1e-6


class _MatrixNet(torch.nn.Module):
    """Small matrix-only network shared by AdamW and Muon cases."""

    def __init__(self) -> None:
        """Create two trainable matrices suitable for either optimizer."""
        super().__init__()
        self.weight0 = torch.nn.Parameter(torch.empty(_HIDDEN_DIM, _INPUT_DIM))
        self.weight1 = torch.nn.Parameter(torch.empty(_OUTPUT_DIM, _HIDDEN_DIM))
        torch.nn.init.uniform_(self.weight0, -0.08, 0.08)
        torch.nn.init.uniform_(self.weight1, -0.08, 0.08)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply two projections with a nonlinear hidden layer."""
        return self.weight1 @ torch.relu(self.weight0 @ inputs)


def _cpu_local(tensor: torch.Tensor) -> torch.Tensor:
    """Return an owning CPU copy of a local tensor or DTensor shard."""
    return to_local_if_dtensor(tensor).detach().cpu().clone()


def _make_optimizer(
        model: torch.nn.Module,
        optimizer_name: str,
) -> Float16OptimizerWithFloat16Params:
    """Build an FP32-main optimizer with optional main-parameter offload."""
    if optimizer_name == "adamw":
        leaf_optimizer = AdamW(model.parameters(), lr=0.01, weight_decay=0.02)
        leaf_name = "adamw"
    elif optimizer_name == "muon":
        leaf_optimizer = Muon(model.parameters(), lr=0.01, weight_decay=0.02, momentum=0.9)
        leaf_name = "muon"
    else:
        raise ValueError(f"Unsupported optimizer test case {optimizer_name!r}")

    chained = ChainedOptimizer(model, {leaf_name: leaf_optimizer})
    return Float16OptimizerWithFloat16Params(chained, model)


def _build_model_and_optimizer(
        mesh: Any,
        optimizer_name: str,
        fp32_main_offload: bool,
        packed_swap: bool,
) -> Tuple[torch.nn.Module, Float16OptimizerWithFloat16Params]:
    """Build the mixed-precision FSDP model and trainer optimizer composition."""
    torch.manual_seed(_MODEL_SEED)
    model = _MatrixNet().to(device="npu", dtype=torch.bfloat16)
    fully_shard(
        model,
        mesh=mesh,
        reshard_after_forward=True,
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            apply_grad_on_fp32_main_grad=True,
        ),
    )
    optimizer = _make_optimizer(model, optimizer_name)
    if fp32_main_offload:
        _attach_optimizer_swap(
            optimizer,
            OptimizerSwapConfig(
                enabled=True,
                fp32_main_offload=True,
                swap_times=2,
                min_numel=1,
                packed_swap=packed_swap,
            ),
        )
    return model, optimizer


def _make_batch(step: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create a deterministic batch on the NPU."""
    inputs = torch.arange(_INPUT_DIM * 4, dtype=torch.float32).reshape(_INPUT_DIM, 4)
    targets = torch.arange(_OUTPUT_DIM * 4, dtype=torch.float32).reshape(_OUTPUT_DIM, 4)
    inputs = inputs / inputs.numel() + (step + 1) * 0.003
    targets = targets / targets.numel() - (step + 1) * 0.002
    return inputs.to(device="npu", dtype=torch.bfloat16), targets.to(device="npu", dtype=torch.bfloat16)


def _parameter_and_state_snapshot(
        model: torch.nn.Module,
        optimizer: Float16OptimizerWithFloat16Params,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, Any]]]:
    """Copy FP32 main parameters and leaf state to CPU, including offloaded values."""
    leaf = optimizer.chained_optimizers[0]
    parameter_slots = getattr(leaf, "parameter_slots", {})
    slots_by_parameter = {id(slot.optimizer_param): slot for slot in parameter_slots.values()}
    leaf_state_dict = leaf.state_dict()
    state_by_parameter = {
        param: leaf_state_dict["state"].get(param_id, {})
        for group, saved_group in zip(leaf.param_groups, leaf_state_dict["param_groups"])
        for param, param_id in zip(group["params"], saved_group["params"])
    }
    main_params = {}
    optimizer_state = {}
    for name, model_param in model.named_parameters():
        main_param = model_param.main_param
        slot = slots_by_parameter.get(id(main_param))
        if slot is not None:
            assert slot.cpu_mirror is not None, f"main parameter {name} has no host mirror"
            main_params[name] = slot.cpu_mirror.detach().cpu().clone()
        else:
            main_params[name] = _cpu_local(main_param)

        optimizer_state[name] = {
            key: _cpu_local(value) if isinstance(value, torch.Tensor) else value
            for key, value in state_by_parameter.get(main_param, {}).items()
        }
    return main_params, optimizer_state


def _assert_offload_lifecycle(
        model: torch.nn.Module,
        optimizer: Float16OptimizerWithFloat16Params,
        optimizer_name: str,
        require_optimizer_state: bool,
) -> None:
    """Check all independent main parameters and created optimizer states are host-resident."""
    leaf = optimizer.chained_optimizers[0]
    assert is_swap_optimizer(leaf), "expected the optimizer leaf to use state swap"
    parameter_slots = tuple(leaf.parameter_slots.values())
    model_params = tuple(model.parameters())
    assert len(parameter_slots) == len(model_params), (
        f"expected one main-parameter slot per model parameter, got {len(parameter_slots)}"
    )
    assert all(slot.residency == "host" for slot in parameter_slots)
    assert all(slot.cpu_mirror is not None for slot in parameter_slots)
    for slot in parameter_slots:
        local_main = to_local_if_dtensor(slot.optimizer_param)
        assert local_main.dtype == torch.float32, f"main parameter {slot.name} is not FP32"
        assert local_main.untyped_storage().size() == 0, (
            f"main parameter {slot.name} retained device storage"
        )

    state_slots = tuple(leaf.adapter.all_slots())
    assert all(slot.state == "host" for slot in state_slots)
    assert all(slot.cpu_tensor is not None for slot in state_slots)
    expected_state_name = "momentum_buffer" if optimizer_name == "muon" else "exp_avg"
    assert all(slot.name == expected_state_name or (
        optimizer_name == "adamw" and slot.name == "exp_avg_sq"
    ) for slot in state_slots), f"unexpected state slots: {[slot.name for slot in state_slots]}"
    if leaf.runtime.packed_enabled:
        assert all(slot.packed for slot in state_slots)
        assert all(slot.tensor is slot.cpu_tensor for slot in state_slots)
    else:
        for slot in state_slots:
            local_state = to_local_if_dtensor(slot.tensor)
            assert local_state.untyped_storage().size() == 0, (
                f"optimizer state {slot.name} retained device storage"
            )

    local_state_count = torch.tensor([len(state_slots)], dtype=torch.int64, device="npu")
    dist.all_reduce(local_state_count, op=dist.ReduceOp.SUM)
    if require_optimizer_state:
        assert local_state_count.item() > 0, "no optimizer state slots were created across ranks"


def _train_and_snapshot(
        mesh: Any,
        optimizer_name: str,
        fp32_main_offload: bool,
        packed_swap: bool,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, Dict[str, Any]], list[torch.Tensor]]:
    """Train one optimizer configuration and return comparable CPU snapshots."""
    model, optimizer = _build_model_and_optimizer(
        mesh,
        optimizer_name,
        fp32_main_offload,
        packed_swap,
    )
    if fp32_main_offload:
        _assert_offload_lifecycle(model, optimizer, optimizer_name, require_optimizer_state=False)

    losses = []
    for step in range(_TRAIN_STEPS):
        inputs, targets = _make_batch(step)
        loss = torch.nn.functional.mse_loss(model(inputs).float(), targets.float())
        loss.backward()
        with SkipDTensorDispatch(no_skip={torch.zeros_like}):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        losses.append(loss.detach().cpu().clone())
        if fp32_main_offload:
            _assert_offload_lifecycle(model, optimizer, optimizer_name, require_optimizer_state=True)

    model_params = {name: _cpu_local(param) for name, param in model.named_parameters()}
    main_params, state = _parameter_and_state_snapshot(model, optimizer)
    del optimizer, model
    gc.collect()
    torch.npu.empty_cache()
    return model_params, main_params, state, losses


def _assert_nested_state_close(expected: Any, actual: Any, path: str) -> None:
    """Compare nested optimizer states with useful parameter/key context."""
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor), f"{path} type mismatch: {type(actual)!r}"
        torch.testing.assert_close(actual, expected, rtol=_RTOL, atol=_ATOL, msg=path)
        return
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path} type mismatch: {type(actual)!r}"
        assert expected.keys() == actual.keys(), f"{path} keys mismatch"
        for key in expected:
            _assert_nested_state_close(expected[key], actual[key], f"{path}.{key}")
        return
    assert expected == actual, f"{path} mismatch: {expected!r} != {actual!r}"


def _run_case(optimizer_name: str, expected_world_size: int) -> None:
    """Compare FP32 main parameter offload with resident FP32 main parameters."""
    init_dist()
    world_size = dist.get_world_size()
    assert world_size == expected_world_size, f"expected {expected_world_size} ranks, got {world_size}"
    mesh = init_device_mesh("npu", (world_size,), mesh_dim_names=("dp",))

    baseline_params, baseline_main, baseline_state, baseline_losses = _train_and_snapshot(
        mesh,
        optimizer_name,
        fp32_main_offload=False,
        packed_swap=False,
    )
    for packed_swap in (False, True):
        params, main_params, state, losses = _train_and_snapshot(
            mesh,
            optimizer_name,
            fp32_main_offload=True,
            packed_swap=packed_swap,
        )
        assert params.keys() == baseline_params.keys()
        for name in baseline_params:
            torch.testing.assert_close(params[name], baseline_params[name], rtol=_RTOL, atol=_ATOL)
            torch.testing.assert_close(main_params[name], baseline_main[name], rtol=_RTOL, atol=_ATOL)
        _assert_nested_state_close(baseline_state, state, f"{optimizer_name}.state")
        assert len(losses) == len(baseline_losses)
        for step, (expected_loss, actual_loss) in enumerate(zip(baseline_losses, losses)):
            torch.testing.assert_close(
                actual_loss,
                expected_loss,
                rtol=_RTOL,
                atol=_ATOL,
                msg=f"{optimizer_name} loss at step {step}, packed_swap={packed_swap}",
            )


def test_fp32_main_param_offload_adamw_single_card() -> None:
    """Compare AdamW state and main-parameter offload with one NPU."""
    _run_case("adamw", expected_world_size=1)


def test_fp32_main_param_offload_adamw_multi_card() -> None:
    """Compare sharded AdamW state and main-parameter offload across two NPUs."""
    _run_case("adamw", expected_world_size=2)


def test_fp32_main_param_offload_muon_single_card() -> None:
    """Compare Muon momentum and main-parameter offload with one NPU."""
    _run_case("muon", expected_world_size=1)


def test_fp32_main_param_offload_muon_multi_card() -> None:
    """Compare sharded Muon momentum and main-parameter offload across two NPUs."""
    _run_case("muon", expected_world_size=2)


def test_fp32_main_param_offload_muon_8_card() -> None:
    """Compare sharded Muon momentum and main-parameter offload across eight NPUs."""
    _run_case("muon", expected_world_size=8)
