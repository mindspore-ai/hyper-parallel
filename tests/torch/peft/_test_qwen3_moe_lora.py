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
"""Real NPU workers for learned-router Qwen3-MoE LoRA validation."""

import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions
from torch_npu.npu import get_rng_state, set_device, set_rng_state

from hyper_parallel.components.checkpoint import build_checkpointer
from hyper_parallel.components.checkpoint.load_groups import copy_into_target
from hyper_parallel.components.optim.builders import AdamW
from hyper_parallel.components.optim.mixed_precision_optimizer import Float16OptimizerWithFloat16Params
from hyper_parallel.components.peft.injection import get_lora_build_state
from hyper_parallel.components.peft.state_dict import (
    save_lora_config, validate_lora_checkpoint, export_lora_adapter, load_lora_weights,
)
from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.core.fully_shard.api import fully_shard
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.integration.torch import clip_grad_norm_
from hyper_parallel.core.fully_shard.state_dict_utils import get_model_state_dict
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec
from hyper_parallel.models.build_options import FSDP2Config, FSDP2MixedPrecisionConfig
from hyper_parallel.models.qwen3_moe.adapter.distributed.expert_parallel import qwen3moe_ep_compute_fn
from hyper_parallel.trainer.config.parallelism import ActivationCheckpointConfig, FullCheckpointConfig
from tests.common.lora_validation import build_pair, token_batch


def _optimizer(model):
    """Build the production optimizer with FP32 main parameters."""
    raw = AdamW({"adamw_lr": 1e-3, "adamw_betas": (0.9, 0.95),
                 "adamw_weight_decay": 0.01}, model).get_optimizer()
    return Float16OptimizerWithFloat16Params(raw, model)


def _full_adapter(model):
    """Gather canonical adapter weights for the numerical comparison."""
    local = get_model_state_dict(model, options=StateDictOptions(ignore_frozen_params=True))
    result = {}
    for name in sorted(get_lora_build_state(model).adapter_parameter_fqns):
        value = local[name]
        result[name] = (value.full_tensor() if hasattr(value, "full_tensor") else value).detach().cpu().clone()
    return result


def _assert_main_gradients(model):
    """Check the precision route before clipping or updating any parameter."""
    for parameter in model.parameters():
        if parameter.requires_grad:
            main = parameter.main_param
            if main.dtype != torch.float32 or main.grad is None or main.grad.dtype != torch.float32:
                raise AssertionError("Optimizer main parameters and gradients must stay FP32")


def _snapshot_adapter_gradients(model):
    """Gather complete pre-clip adapter gradients for the numerical oracle."""
    result = {}
    for name in get_lora_build_state(model).adapter_parameter_fqns:
        value = model.get_parameter(name).main_param.grad
        result[name] = (value.full_tensor() if hasattr(value, "full_tensor") else value).detach().cpu().clone()
    return result


def _assert_optimizer_moments(optimizer):
    """Verify lazy Adam moments after the update has created them."""
    for leaf in optimizer.chained_optimizers:
        for state in leaf.state.values():
            if any(state[key].dtype != torch.float32 for key in ("exp_avg", "exp_avg_sq")):
                raise AssertionError("AdamW moments must stay FP32")


def _train_step(model, optimizer, tokens, *, reference=False, gradients=None):
    """Run one update while checking loss, gradient and optimizer precision."""
    optimizer.zero_grad()
    loss = model(input_ids=tokens, labels=tokens, use_cache=False).loss
    if loss.dtype != torch.float32:
        raise AssertionError("Causal loss must stay FP32")
    loss.backward()
    optimizer.prepare_grads()
    _assert_main_gradients(model)
    if gradients is not None:
        gradients.update(_snapshot_adapter_gradients(model))
    if reference:
        parameters = [p.main_param for p in model.parameters() if p.requires_grad]
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    else:
        parameters = [p for p in model.parameters() if p.requires_grad]
        norm = clip_grad_norm_(parameters, 1.0)
    optimizer.step_with_ready_grads()
    _assert_optimizer_moments(optimizer)
    norm = norm.full_tensor() if hasattr(norm, "full_tensor") else norm
    return loss.detach().float(), norm.detach().float()


def _automatic_setup(bf16, world, ep_size):
    """Use the production mesh and compute-patch entry without a test-only EP engine."""
    context = MeshContext(dp_size=world, dp_shard_size=world, edp_shard_size=world // ep_size, ep_size=ep_size)
    context.build_meshs("npu", world)
    strategy = FSDP2Config(dp_shard_size=world, edp_shard_size=world // ep_size,
                          mix_precision=FSDP2MixedPrecisionConfig(
                              param_dtype="bfloat16" if bf16 else "float32",
                              reduce_dtype="float32", cast_forward_inputs=False))
    setup = DistributedSetup(mesh_context=context, strategy_config=strategy, fp32_main_params=True)
    if ep_size > 1:
        setup.plan_overrides = {"model.layers.*.mlp": ModuleShardingSpec(
            local_compute_fn=qwen3moe_ep_compute_fn, region_dispatch=False,
        )}
    return setup


def _set_nonzero_adapter_b(candidate, reference, device):
    """Exercise both low-rank factors from the first measured update."""
    state = get_lora_build_state(candidate)
    with torch.no_grad():
        for name in state.adapter_parameter_fqns:
            if ".lora_B." in name:
                shape = state.global_shapes[name]
                value = torch.linspace(-0.02, 0.02, torch.tensor(shape).prod().item()).reshape(shape)
                copy_into_target(name, value, candidate.get_parameter(name))
                reference.get_parameter(name).copy_(value.to(device))


def _initial_model_hash(model):
    """Fingerprint the complete common reference state before any measured update."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _build_training_models(bf16, automatic_build, world, device, ep_size=1, full_recompute=False):
    """Construct matching models, adapter tensors and precision-aware optimizers."""
    setup = _automatic_setup(bf16, world, ep_size) if automatic_build else None
    checkpoint = (ActivationCheckpointConfig(mode="full", full=FullCheckpointConfig(recompute_layer=[0, 1]))
                  if full_recompute else None)
    candidate, reference = build_pair(device, distributed_setup=setup, activation_checkpoint=checkpoint)
    if ep_size > 1:
        _set_nonzero_adapter_b(candidate, reference, device)
    if not automatic_build:
        for parameter in candidate.parameters():
            dist.broadcast(parameter.data, src=0)
        reference.load_state_dict(candidate.state_dict(), strict=True)
    starting = {}
    for name, parameter in candidate.named_parameters():
        if parameter.requires_grad:
            value = parameter.full_tensor() if hasattr(parameter, "full_tensor") else parameter
            starting[name] = value.detach().clone()
    initial_model_hash = _initial_model_hash(reference)
    if bf16:
        reference.to(torch.bfloat16)
    reference_optimizer = _optimizer(reference)
    for name, parameter in reference.named_parameters():
        if parameter.requires_grad:
            parameter.main_param.data.copy_(starting[name])
    if not automatic_build:
        mesh = init_device_mesh("npu", (world,), mesh_dim_names=("dp",))
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16 if bf16 else torch.float32,
                                      reduce_dtype=torch.float32, cast_forward_inputs=False,
                                      apply_grad_on_fp32_main_grad=True)
        for layer in candidate.model.layers:
            fully_shard(layer, mesh=mesh, mp_policy=policy)
        fully_shard(candidate, mesh=mesh, mp_policy=policy)
    optimizer = _optimizer(candidate)
    return candidate, reference, optimizer, reference_optimizer, initial_model_hash


def _assert_checkpoint_continuation(candidate, optimizer, checkpointer, directory, rows, rank, world, device):
    """Restore adapter/optimizer/RNG state and compare ten resumed updates."""
    final_adapter = _full_adapter(candidate)
    validate_lora_checkpoint(candidate, directory)
    state = {"model": get_model_state_dict(candidate, options=StateDictOptions(ignore_frozen_params=True)),
             "optimizer": optimizer.state_dict(), "extra_state": {}}
    checkpointer.load(directory, state, strict_model=False,
                      extra_state_skeleton={"global_step": 0, "data_cursor": 0,
                                            "cpu_rng": torch.get_rng_state(), "npu_rng": get_rng_state()})
    candidate.load_state_dict(state["model"], strict=False)
    optimizer.load_state_dict(state["optimizer"])
    extra = state["extra_state"]
    if extra["global_step"] != 10 or extra["data_cursor"] != 10:
        raise AssertionError("Checkpoint progress did not restore")
    torch.set_rng_state(extra["cpu_rng"])
    set_rng_state(extra["npu_rng"])
    for step in range(10, 20):
        tokens = token_batch(step, batch_size=world * 2)[rank * 2:(rank + 1) * 2].to(device)
        loss, norm = _train_step(candidate, optimizer, tokens)
        dist.all_reduce(loss)
        loss /= world
        torch.testing.assert_close(loss.cpu(), torch.tensor(rows[step]["loss"]), rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(norm.cpu(), torch.tensor(rows[step]["grad_norm"]), rtol=1e-6, atol=1e-7)
    restored = _full_adapter(candidate)
    for name, expected in final_adapter.items():
        torch.testing.assert_close(restored[name], expected, rtol=1e-6, atol=1e-7)
    return restored


def _assert_standard_adapter_roundtrip(candidate, expected, root, rank):
    """Export only standard files and check exact reload into the sharded model."""
    export_lora_adapter(candidate, str(root / "adapter"))
    dist.barrier()
    load_lora_weights(candidate, str(root / "adapter"))
    for name, value in _full_adapter(candidate).items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
    if rank == 0:
        if {path.name for path in (root / "adapter").iterdir()} != {"adapter_config.json", "adapter_model.safetensors"}:
            raise AssertionError("Adapter export must contain only standard configuration and weights")


def _relative_difference(actual, expected):
    """Compare complete adapter gradients without unstable per-element division."""
    left = torch.cat([actual[name].float().flatten() for name in sorted(actual)])
    right = torch.cat([expected[name].float().flatten() for name in sorted(expected)])
    return ((left - right).norm() / right.norm().clamp_min(1e-12)).item()


def _assert_ep_update(candidate, reference, gradients, ref_norm, bf16):
    """Compare pre-clip gradients and the updated complete adapter tensors."""
    reference_gradients = {name: reference.get_parameter(name).main_param.grad.detach().cpu()
                           for name in get_lora_build_state(candidate).adapter_parameter_fqns}
    # The reference clip is in-place; undo only its common clip factor for this diagnostic.
    factor = min(1.0, 1.0 / (ref_norm.item() + 1e-6))
    reference_gradients = {name: value / factor for name, value in reference_gradients.items()}
    relative = _relative_difference(gradients, reference_gradients)
    if relative > (0.05 if bf16 else 5e-4):
        raise AssertionError(f"EP adapter gradient relative L2 mismatch: {relative}")
    actual = _full_adapter(candidate)
    expected = {name: reference.get_parameter(name).detach().cpu() for name in actual}
    parameter_difference = _relative_difference(actual, expected)
    if parameter_difference > (0.03 if bf16 else 5e-4):
        raise AssertionError(f"EP adapter update relative L2 mismatch: {parameter_difference}")
    return {"adapter_gradient_relative_l2": relative, "adapter_parameter_relative_l2": parameter_difference}


def _case_name(bf16, automatic_build, ep_size, world, full_recompute):
    """Keep evidence directories distinct across dtype, topology and recomputation."""
    case = "facade_" if automatic_build else ""
    case += "bf16" if bf16 else "fp32"
    if ep_size > 1:
        case += f"_ep{ep_size}_world{world}"
    return case + ("_recompute" if full_recompute else "")


def _run(bf16, automatic_build=False, ep_size=1, full_recompute=False):
    """Compare distributed updates, checkpoint continuation and adapter export."""
    set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    if world not in (2, 4) or world % ep_size:
        raise AssertionError("LoRA acceptance requires two or four ranks divisible by EP size")
    torch.manual_seed(139)
    device = f"npu:{int(os.environ['LOCAL_RANK'])}"
    candidate, reference, optimizer, reference_optimizer, initial_model_hash = _build_training_models(
        bf16, automatic_build, world, device, ep_size=ep_size, full_recompute=full_recompute)
    observed_compute_dtypes = set()
    handle = candidate.model.layers[0].self_attn.q_proj.register_forward_pre_hook(
        lambda _module, args: observed_compute_dtypes.add(str(args[0].dtype)))
    case = _case_name(bf16, automatic_build, ep_size, world, full_recompute)
    root = Path(os.environ.get("HYPER_LORA_EVIDENCE_DIR", "logs/lora_qwen3_moe")) / case
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    checkpointer = build_checkpointer(extra_state_per_rank=True)
    directory = str(root / "global_step_10")
    rows = []
    loss_rtol, norm_rtol = (3e-3, 3e-2) if bf16 else (1e-5, 2e-4)
    for step in range(20):
        global_tokens = token_batch(step, batch_size=world * 2)
        local_tokens = global_tokens[rank * 2:(rank + 1) * 2].to(device)
        gradients = {} if ep_size > 1 else None
        loss, norm = _train_step(candidate, optimizer, local_tokens, gradients=gradients)
        dist.all_reduce(loss)
        loss /= world
        ref_loss, ref_norm = _train_step(reference, reference_optimizer, global_tokens.to(device), reference=True)
        torch.testing.assert_close(loss, ref_loss, rtol=loss_rtol, atol=1e-6)
        torch.testing.assert_close(norm, ref_norm, rtol=norm_rtol, atol=1e-6)
        row = {"step": step, "loss": loss.item(), "reference_loss": ref_loss.item(),
               "grad_norm": norm.item(), "reference_grad_norm": ref_norm.item(),
               "input_sha256": hashlib.sha256(global_tokens.numpy().tobytes()).hexdigest()}
        if ep_size > 1:
            row.update(_assert_ep_update(candidate, reference, gradients, ref_norm, bf16))
        rows.append(row)
        if rank == 0:
            print("LORA_PRECISION " + json.dumps(row), flush=True)
        if step == 9:
            state = {"model": get_model_state_dict(candidate, options=StateDictOptions(ignore_frozen_params=True)),
                     "optimizer": optimizer.state_dict(),
                     "extra_state": {"global_step": 10, "data_cursor": 10,
                                     "cpu_rng": torch.get_rng_state(), "npu_rng": get_rng_state()}}
            checkpointer.save(directory, state, global_step=10)
            save_lora_config(candidate, directory)
            dist.barrier()
    restored = _assert_checkpoint_continuation(
        candidate, optimizer, checkpointer, directory, rows, rank, world, device)
    handle.remove()
    expected_compute_dtype = "torch.bfloat16" if bf16 else "torch.float32"
    if observed_compute_dtypes != {expected_compute_dtype}:
        raise AssertionError(f"Unexpected projection computation dtypes: {observed_compute_dtypes}")
    _assert_standard_adapter_roundtrip(candidate, restored, root, rank)
    if rank == 0:
        report = {"rows": rows, "world_size": world, "compute_dtype": "bf16" if bf16 else "fp32",
                  "ep_size": ep_size, "expert_fsdp_size": world // ep_size, "full_recompute": full_recompute,
                  "initial_model_sha256": initial_model_hash,
                  "construction": "facade_meta_fsdp" if automatic_build else "facade_then_fully_shard",
                  "resume_compared_steps": 10, "loss_rtol": loss_rtol, "norm_rtol": norm_rtol,
                  "precision_contract": {"projection_inputs": sorted(observed_compute_dtypes),
                                         "main_parameters": "float32", "main_gradients": "float32",
                                         "adam_moments": "float32", "loss": "float32"},
                  "status": "PASS", "scope": "small scratch Qwen3-MoE interface validation"}
        (root / "precision.json").write_text(json.dumps(report, indent=2) + "\n")
    dist.barrier()
    dist.destroy_process_group()


def test_fp32():
    """Check FP32 LoRA, optimizer state and continuation."""
    _run(False)


def test_bf16():
    """Check BF16 compute under the FP32-main-parameter precision route."""
    _run(True)


def test_facade_bf16():
    """Check the complete meta/layout/FSDP/initialization model-build lifecycle."""
    _run(True, automatic_build=True)


def test_ep2_fp32():
    """Check real EP routing, nonzero-B gradients, updates and resumed state."""
    _run(False, automatic_build=True, ep_size=2)


def test_ep2_bf16():
    """Check BF16 EP plus optional expert data sharding under FP32 main parameters."""
    _run(True, automatic_build=True, ep_size=2)


def test_ep4_bf16():
    """Check the largest expert group supported by the small validation model."""
    _run(True, automatic_build=True, ep_size=4)


def test_ep2_bf16_recompute():
    """Check EP collective replay under explicit full-layer activation recomputation."""
    _run(True, automatic_build=True, ep_size=2, full_recompute=True)
