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
"""PP/HSDP policy, split backward, checkpointing, and concurrent-overlap parity."""
# pylint: disable=W0611,C0413,C0412,W0613,W0612
from __future__ import annotations

import copy
import os
from contextlib import nullcontext
from functools import partial
from unittest.mock import patch


from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch import nn, optim
from torch.utils.checkpoint import checkpoint

from hyper_parallel import DTensor, SkipDTensorDispatch, init_device_mesh
from hyper_parallel.core.pipeline_parallel.scheduler import ScheduleGPipe, Schedule1F1B, ScheduleInterleaved1F1B
from hyper_parallel.core.fully_shard.api import fully_shard
from hyper_parallel.core.pipeline_parallel import PipelineStage

from tests.torch.pipeline_parallel.hsdp_overlap import initialize_device, register_hsdp_overlap

_D_HID = 8
_NUM_STAGES = 4
_NUM_MICROBATCHES = 4
_LR = 0.01
_INIT_SEED = 42
_DATA_SEED = 2026
_RTOL = 1e-5
_ATOL = 1e-6

_PP_SIZE = int(os.environ.get("HSDP_VPP_PP_SIZE", "2"))
_DP_SIZE = int(os.environ.get("HSDP_VPP_DP_SIZE", "2"))      # HSDP replicate dim
_FSDP_SIZE = int(os.environ.get("HSDP_VPP_FSDP_SIZE", "2"))  # HSDP shard dim
_STEPS = int(os.environ.get("HSDP_VPP_STEPS", "5"))


class MLPModule(nn.Module):
    """Two-layer MLP block (mirrors the composite reference)."""

    def __init__(self, d_hid: int) -> None:
        super().__init__()
        self.net1 = nn.Linear(d_hid, d_hid)
        self.net2 = nn.Linear(d_hid, d_hid)
        self.net2.output_scale_weight = nn.Parameter(torch.ones(d_hid + 1, d_hid))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the two dense layers."""
        hidden_states = self.net2(self.net1(x))
        return hidden_states * self.net2.output_scale_weight.mean(dim=0)


class StageModel(nn.Module):
    """One pipeline (virtual) stage: a contiguous slice of MLP layers."""

    def __init__(self, layers, checkpointing=False) -> None:
        super().__init__()
        self.layers = nn.ModuleList(list(layers))
        self.checkpointing = checkpointing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward received activations through the owned layers."""
        for layer in self.layers:
            x = checkpoint(layer, x, use_reentrant=False) if self.checkpointing else layer(x)
        return x


def _owned_virtual_stages(pp_rank: int) -> List[int]:
    """Loop layout: virtual stage ``v`` is owned by ``v % pp_size``."""
    return list(range(pp_rank, _NUM_STAGES, _PP_SIZE))


def _to_numpy(tensor) -> np.ndarray:
    """Convert a Tensor / DTensor gradient to a host numpy array."""
    local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
    return local.detach().float().cpu().numpy()


def _build_global_inputs(device: torch.device, total_dp: int, step: int) -> torch.Tensor:
    """Deterministic ``(total_dp * num_microbatches, D_HID)`` global batch, identical on all ranks."""
    generator = torch.Generator(device="cpu").manual_seed(_DATA_SEED + step)
    rows = total_dp * _NUM_MICROBATCHES
    return torch.randn(rows, _D_HID, generator=generator).to(device=device)


def _run_reference_step(
    ref_layers: nn.ModuleList,
    global_inputs: torch.Tensor,
    total_microbatches: int,
) -> float:
    """Serial full-model run over every micro-batch under loss ``sum(output)``; returns total loss."""
    micro = global_inputs.shape[0] // total_microbatches
    total_loss = 0.0
    for mb_idx in range(total_microbatches):
        x = global_inputs[mb_idx * micro : (mb_idx + 1) * micro]
        for layer in ref_layers:
            x = layer(x)
        loss = x.sum()
        loss.backward()
        total_loss += float(loss.detach().cpu().item())
    return total_loss


def _wrap_stage_with_hsdp(stage_model: StageModel, hsdp_mesh) -> StageModel:
    """``fully_shard`` the stage over the 2-D HSDP mesh, reducing grads with SUM.

    Multiple layers have independent management units under an empty HSDP root.
    Single-layer stages let their root manage the layer's parameters directly.
    """
    if len(stage_model.layers) > 1:
        for layer in stage_model.layers:
            fully_shard(layer, mesh=hsdp_mesh, reshard_after_forward=True)
            layer.set_reduce_op_type("sum")
    fully_shard(stage_model, mesh=hsdp_mesh, reshard_after_forward=True)
    stage_model.set_reduce_op_type("sum")
    return stage_model


def _build_stages(
    base_layers: List[MLPModule],
    pp_rank: int,
    pp_mesh,
    hsdp_mesh,
    device: torch.device,
    module_settings: dict,
    checkpointing: bool,
    layers_per_stage: int,
) -> Tuple[List[StageModel], List[PipelineStage], Dict[str, torch.nn.Parameter]]:
    """Realise this pp_rank's owned virtual stages into HSDP-wrapped stages + PipelineStages.

    Returns the wrapped stage models, their PipelineStage wrappers (in execution order),
    and a ``{global_layer_idx}.<sub_name> -> param`` map for grad-parity comparison.
    """
    stages: List[StageModel] = []
    pipeline_stages: List[PipelineStage] = []
    param_map: Dict[str, torch.nn.Parameter] = {}
    for virtual_stage_idx in _owned_virtual_stages(pp_rank):
        layer_start = virtual_stage_idx * layers_per_stage
        owned_layers = [copy.deepcopy(layer).to(device=device)
                        for layer in base_layers[layer_start:layer_start + layers_per_stage]]
        stage_model = _wrap_stage_with_hsdp(StageModel(owned_layers, checkpointing), hsdp_mesh)
        stage_model.set_reshard_after_forward(module_settings["reshard_after_forward"])
        stage_model.set_reshard_after_backward(module_settings["reshard_after_backward"])
        stage_model.set_requires_gradient_sync(module_settings["requires_gradient_sync"])
        pipeline_stage = PipelineStage(
            stage_model,
            stage_index=virtual_stage_idx,
            stage_num=_NUM_STAGES,
            group=pp_mesh.get_group(),
            mesh=pp_mesh,
            device=device,
        )
        stages.append(stage_model)
        pipeline_stages.append(pipeline_stage)
        for layer_index, layer in enumerate(stage_model.layers):
            for sub_name, param in layer.named_parameters():
                param_map[f"{layer_start + layer_index}.{sub_name}"] = param
    return stages, pipeline_stages, param_map


def _assert_grad_parity(
    case_name: str,
    rank: int,
    step: int,
    fsdp_rank: int,
    fsdp_size: int,
    stage_param_map: Dict[str, torch.nn.Parameter],
    ref_param_map: Dict[str, torch.nn.Parameter],
) -> None:
    """Compare every owned reduced gradient against the reference gradient shard.

    Each parameter is sharded dim-0 over the ``fsdp`` (shard) dim only; the ``dp``
    (replicate) dim is all-reduced, so the local reduced grad must equal the full
    serial reference grad sliced to ``[fsdp_rank * shard, (fsdp_rank + 1) * shard]``.
    A drain that never ran leaves ``stage_param.grad is None`` and trips here.
    """
    for fqn, stage_param in stage_param_map.items():
        if stage_param.grad is None:
            raise AssertionError(
                f"{case_name}: rank {rank} step {step} param {fqn!r} grad is None "
                "-- HSDP drain did not run for this stage."
            )
        stage_grad_tensor = stage_param.grad
        is_ragged_grad = (
            isinstance(stage_grad_tensor, DTensor)
            and any(placement.is_ragged_shard() for placement in stage_grad_tensor.placements)
        )
        stage_grad = _to_numpy(stage_grad_tensor)
        ref_grad_full = _to_numpy(ref_param_map[fqn].grad)
        dim0_shard_size = (ref_grad_full.shape[0] + fsdp_size - 1) // fsdp_size
        shard_offset = min(fsdp_rank * dim0_shard_size, ref_grad_full.shape[0])
        actual_shard_size = min(dim0_shard_size, ref_grad_full.shape[0] - shard_offset)
        ref_grad = ref_grad_full[shard_offset : shard_offset + actual_shard_size]
        if is_ragged_grad:
            stage_grad = stage_grad.flatten()
            ref_grad = ref_grad.flatten()
            if stage_grad.size != ref_grad.size:
                raise AssertionError(
                    f"{case_name}: rank {rank} step {step} param {fqn!r} ragged grad numel mismatch "
                    f"(actual={stage_grad.size}, expected={ref_grad.size})."
                )
        elif stage_grad.shape != ref_grad.shape:
            raise AssertionError(
                f"{case_name}: rank {rank} step {step} param {fqn!r} grad shape mismatch "
                f"(actual={stage_grad.shape}, expected={ref_grad.shape})."
            )
        if not np.allclose(stage_grad, ref_grad, rtol=_RTOL, atol=_ATOL):
            abs_err = float(np.abs(stage_grad - ref_grad).max())
            raise AssertionError(
                f"{case_name}: rank {rank} step {step} param {fqn!r} grad mismatch "
                f"(max_abs_err={abs_err:.3e}, rtol={_RTOL}, atol={_ATOL})."
            )


def _assert_hsdp_loss_parity(losses, reference_loss, device, dp_mesh, fsdp_mesh, context: str) -> None:
    """Compare the summed HSDP loss across the shard and replicate axes."""
    local_loss = torch.zeros(1, dtype=torch.float32, device=device)
    for sub_loss in losses:
        activation = sub_loss[0] if isinstance(sub_loss, (list, tuple)) else sub_loss
        local_loss += activation.sum()
    dist.all_reduce(local_loss, op=dist.ReduceOp.SUM, group=dp_mesh.get_group())
    dist.all_reduce(local_loss, op=dist.ReduceOp.SUM, group=fsdp_mesh.get_group())
    global_loss = float(local_loss.item())
    if not np.isfinite(global_loss) or not np.isfinite(reference_loss):
        raise AssertionError(f"{context} non-finite loss (global={global_loss}, ref={reference_loss}).")
    np.testing.assert_allclose(global_loss, reference_loss, rtol=_RTOL, atol=_ATOL, err_msg=context)


def _assert_hsdp_weight_parity(stage_params, reference_params, fsdp_rank: int, fsdp_size: int, context: str) -> None:
    """Compare each optimizer update against the corresponding reference shard."""
    for fqn, param in stage_params.items():
        reference_weight = _to_numpy(reference_params[fqn])
        shard_rows = (reference_weight.shape[0] + fsdp_size - 1) // fsdp_size
        reference_shard = reference_weight[fsdp_rank * shard_rows:(fsdp_rank + 1) * shard_rows]
        np.testing.assert_allclose(
            _to_numpy(param).reshape(-1), reference_shard.reshape(-1), rtol=_RTOL, atol=_ATOL,
            err_msg=f"{context} parameter={fqn}",
        )


def _check_hsdp_topology(case_name: str, world_size: int, rank: int) -> bool:
    """Check that the worker count and model dimensions match the mesh."""
    expected_world = _PP_SIZE * _DP_SIZE * _FSDP_SIZE
    if world_size != expected_world:
        if rank == 0:
            print(f"Skip {case_name}: requires world_size={expected_world}, got {world_size}.")
        return False
    if _NUM_STAGES % _PP_SIZE != 0:
        raise AssertionError(f"NUM_STAGES ({_NUM_STAGES}) must be divisible by pp_size ({_PP_SIZE}).")
    if _D_HID % _FSDP_SIZE != 0:
        raise AssertionError(f"D_HID ({_D_HID}) must be divisible by fsdp_size ({_FSDP_SIZE}).")
    return True


def _build_hsdp_reference(base_layers, device):
    """Build independent serial layers and their parameter lookup."""
    layers = nn.ModuleList(copy.deepcopy(layer) for layer in base_layers).to(device=device)
    return layers, dict(layers.named_parameters())


def _assert_pp_hsdp_vpp_matches_reference(
    case_name: str, schedule_factory=ScheduleInterleaved1F1B, *,
    module_settings=None, checkpointing=False, concurrent_overlap=False, layers_per_stage=1,
) -> None:
    """Drive PP + HSDP + Interleaved 1F1B and assert loss + grad parity vs single-card."""
    device = initialize_device()
    rank = dist.get_rank()
    if module_settings is None:
        module_settings = {
            "reshard_after_forward": True,
            "reshard_after_backward": True,
            "requires_gradient_sync": True,
        }
    if not _check_hsdp_topology(case_name, dist.get_world_size(), rank):
        return

    mesh = init_device_mesh(
        device_type=device.type,
        mesh_shape=(_PP_SIZE, _DP_SIZE, _FSDP_SIZE),
        mesh_dim_names=("pp", "dp", "fsdp"),
    )
    pp_mesh = mesh["pp"]
    dp_mesh = mesh["dp"]
    fsdp_mesh = mesh["fsdp"]
    hsdp_mesh = mesh["dp", "fsdp"]  # 2-D (replicate, shard) submesh for fully_shard
    pp_rank = mesh.get_local_rank("pp")
    dp_rank = mesh.get_local_rank("dp")
    fsdp_rank = mesh.get_local_rank("fsdp")
    is_last_stage = pp_rank == _PP_SIZE - 1

    total_dp = _DP_SIZE * _FSDP_SIZE
    hsdp_idx = dp_rank * _FSDP_SIZE + fsdp_rank  # flat data-parallel index over the HSDP group
    total_microbatches = total_dp * _NUM_MICROBATCHES

    torch.manual_seed(_INIT_SEED)
    base_layers = [MLPModule(_D_HID) for _ in range(_NUM_STAGES * layers_per_stage)]

    # The public API targets accelerators. An explicit CPU test substitutes only
    # device resolution; process groups, collectives, autograd, and P2P stay real.
    device_resolution = (
        patch("hyper_parallel.core.fully_shard.api._get_device_from_mesh", return_value=device)
        if device.type == "cpu" else nullcontext()
    )
    with device_resolution:
        stages, pipeline_stages, stage_param_map = _build_stages(
            base_layers, pp_rank, pp_mesh, hsdp_mesh, device, module_settings, checkpointing, layers_per_stage
        )
    schedule = schedule_factory(pipeline_stages, _NUM_MICROBATCHES)
    if concurrent_overlap:
        register_hsdp_overlap(schedule, pipeline_stages, device)
    # Keep the SGD step size independent of the number of summed microbatches.
    learning_rate = _LR / total_microbatches
    stage_optimizers = [optim.SGD(stage.parameters(), lr=learning_rate) for stage in stages]

    ref_layers, ref_param_map = _build_hsdp_reference(base_layers, device)
    ref_optimizer = optim.SGD(ref_layers.parameters(), lr=learning_rate)

    for step in range(_STEPS):
        for optimizer in stage_optimizers:
            optimizer.zero_grad(set_to_none=True)
        ref_optimizer.zero_grad(set_to_none=True)

        global_inputs = _build_global_inputs(device, total_dp, step)
        local_inputs = global_inputs[hsdp_idx * _NUM_MICROBATCHES : (hsdp_idx + 1) * _NUM_MICROBATCHES]

        losses = schedule.run(local_inputs) if pp_rank == 0 else schedule.run()
        ref_total_loss = _run_reference_step(ref_layers, global_inputs, total_microbatches)

        context = f"{case_name}: rank={rank}, step={step}"
        if is_last_stage:
            _assert_hsdp_loss_parity(losses, ref_total_loss, device, dp_mesh, fsdp_mesh, context)

        _assert_grad_parity(
            case_name, rank, step, fsdp_rank, _FSDP_SIZE, stage_param_map, ref_param_map
        )

        with SkipDTensorDispatch():
            for optimizer in stage_optimizers:
                optimizer.step()
            ref_optimizer.step()
        _assert_hsdp_weight_parity(stage_param_map, ref_param_map, fsdp_rank, _FSDP_SIZE, context)

    if rank == 0:
        print(
            f"[Rank {rank}] {case_name} ok "
            f"(pp={_PP_SIZE}, dp={_DP_SIZE}, fsdp={_FSDP_SIZE}, "
            f"virtual_stages={_NUM_STAGES}, layers_per_stage={layers_per_stage}, "
            f"micro_batches={_NUM_MICROBATCHES}, steps={_STEPS})"
        )


def test_pp_hsdp_vpp_interleaved_1f1b_matches_reference() -> None:
    """
    Feature: ``PP + HSDP`` under ``ScheduleInterleaved1F1B`` vs single-card baseline.
    Description:
        1. Build mesh ``(pp=2, dp=2, fsdp=2)`` on 8 ranks; hand the 2-D ``(dp, fsdp)``
           submesh to ``fully_shard`` so each stage runs HSDP (replicate + shard).
        2. Use the VPP loop layout (2 single-layer virtual stages per pp_rank) under
           ``ScheduleInterleaved1F1B``.
        3. Each step asserts the HSDP-reduced global loss and every owned reduced
           gradient match a full-model serial single-card reference (additive loss),
           directly exercising the PP-driven HSDP gradient drain.
    Expectation:
        Every step's global loss and every owned gradient match the reference within
        ``rtol=1e-5`` / ``atol=1e-6``.
    """
    _assert_pp_hsdp_vpp_matches_reference("pp_hsdp_vpp_interleaved_1f1b")


def test_pp_hsdp_vpp_dxdw_split_matches_reference() -> None:
    """Torch PP+HSDP split backward should match the full-model reference."""
    _assert_pp_hsdp_vpp_matches_reference(
        "pp_hsdp_vpp_dxdw_split",
        schedule_factory=partial(ScheduleInterleaved1F1B, overlap_b_f=True, enable_dxdw_split=True),
    )


def test_pp_hsdp_policies_checkpoint_overlap_matches_reference() -> None:
    """Exercise all residency and sync policies with checkpointing and BF overlap."""
    for reshard_after_forward, reshard_after_backward, gradient_sync in (
        (False, False, False), (False, False, True), (True, True, True), (True, True, False),
    ):
        for split in (False, True):
            _assert_pp_hsdp_vpp_matches_reference(
                "pp_hsdp_policies_checkpoint_overlap",
                schedule_factory=partial(ScheduleInterleaved1F1B, overlap_b_f=True, enable_dxdw_split=split),
                module_settings={
                    "reshard_after_forward": reshard_after_forward,
                    "reshard_after_backward": reshard_after_backward,
                    "requires_gradient_sync": gradient_sync,
                },
                checkpointing=True, concurrent_overlap=True,
            )


def test_pp_hsdp_gpipe_1f1b_matches_reference() -> None:
    """Check PP=4/HSDP=(1,2) across ordinary schedules and final-microbatch sync."""
    if (_PP_SIZE, _DP_SIZE, _FSDP_SIZE) != (4, 1, 2):
        raise ValueError("Set HSDP_VPP_PP_SIZE=4, HSDP_VPP_DP_SIZE=1, HSDP_VPP_FSDP_SIZE=2")
    for schedule_factory in (ScheduleGPipe, Schedule1F1B):
        _assert_pp_hsdp_vpp_matches_reference("pp_hsdp_gpipe_1f1b", schedule_factory=schedule_factory)
    _assert_pp_hsdp_vpp_matches_reference(
        "pp_hsdp_rebuild_last_sync",
        schedule_factory=Schedule1F1B,
        module_settings={
            "reshard_after_forward": True,
            "reshard_after_backward": True,
            "requires_gradient_sync": False,
        },
    )


def test_pp_hsdp_nested_units_checkpoint_matches_reference() -> None:
    """Compare real nested-unit HSDP gradients under full and split backward."""
    for split in (False, True):
        _assert_pp_hsdp_vpp_matches_reference(
            "pp_hsdp_nested_units_checkpoint",
            schedule_factory=partial(ScheduleInterleaved1F1B, overlap_b_f=True, enable_dxdw_split=split),
            checkpointing=True, layers_per_stage=2,
        )


class ConditionalProjection(nn.Module):
    """Apply an optional projection according to the microbatch's first feature."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.base = nn.Linear(width, width)
        self.branch = nn.Linear(width, width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.base(inputs)
        if inputs[0, 0].item() > 0:
            output = output + self.branch(inputs)
        return output


def _assert_conditional_grad_parity(device, replica_size, shard_size, *, reduce_op, reshard) -> None:
    """Verify early-microbatch gradients across successive updates from equal weights."""
    mesh = init_device_mesh(device.type, (2, replica_size, shard_size), mesh_dim_names=("pp", "replica", "shard"))
    stage_index = mesh.get_local_rank("pp")
    shard_rank = mesh.get_local_rank("shard")
    data_rank = mesh.get_local_rank("replica") * shard_size + shard_rank
    data_parallel_size = replica_size * shard_size
    torch.manual_seed(_INIT_SEED)
    reference = nn.Sequential(ConditionalProjection(_D_HID), nn.Linear(_D_HID, _D_HID)).to(device)
    stage_module = copy.deepcopy(reference[stage_index])
    fully_shard(stage_module, mesh=mesh["replica", "shard"])
    stage_module.set_reshard_after_forward(reshard)
    stage_module.set_reshard_after_backward(reshard)
    stage_module.set_reduce_op_type(reduce_op)
    stage = PipelineStage(stage_module, stage_index, 2, device=device, mesh=mesh["pp"])
    schedule = Schedule1F1B(stage, _NUM_MICROBATCHES)
    optimizer = optim.Adam(stage_module.parameters(), lr=1e-4)
    reference_optimizer = optim.Adam(reference.parameters(), lr=1e-4)
    stage_params = dict(stage_module.named_parameters())
    reference_params = dict(reference[stage_index].named_parameters())

    case_name = f"conditional_1f1b(replica={replica_size}, shard={shard_size}, {reduce_op}, reshard={reshard})"
    for step in range(_STEPS):
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        inputs = _build_global_inputs(device, data_parallel_size, step)
        # Every data rank skips the branch in the final backward but has earlier contributions.
        signs = inputs.new_ones(_NUM_MICROBATCHES)
        signs[_NUM_MICROBATCHES // 2:] = -1
        inputs[:, 0] = signs.repeat(data_parallel_size)
        if stage_index == 0:
            schedule.run(inputs.chunk(data_parallel_size)[data_rank])
        else:
            schedule.run()

        _run_reference_step(reference, inputs, inputs.size(0))
        if reduce_op == "avg":
            for param in reference.parameters():
                param.grad.div_(data_parallel_size)
        _assert_grad_parity(case_name, dist.get_rank(), step, shard_rank, shard_size, stage_params, reference_params)
        with SkipDTensorDispatch():
            optimizer.step()
        reference_optimizer.step()
        context = f"{case_name}: rank={dist.get_rank()}, step={step}"
        _assert_hsdp_weight_parity(stage_params, reference_params, shard_rank, shard_size, context)


def test_pp_hsdp_conditional_gradients() -> None:
    """Check sharded SUM and replica-only AVG with the eight-rank worker."""
    device = initialize_device()
    _assert_conditional_grad_parity(device, 2, 2, reduce_op="sum", reshard=True)
    for reshard in (False, True):
        _assert_conditional_grad_parity(device, 4, 1, reduce_op="avg", reshard=reshard)
