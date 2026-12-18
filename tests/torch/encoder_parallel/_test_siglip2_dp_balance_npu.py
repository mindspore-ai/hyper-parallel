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
"""Ascend NPU distributed system tests for pluggable SigLIP2 + FSDP2 + Encoder-DP rebalance."""
# pylint: disable=C0413,W0611

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
import torch_npu

from hyper_parallel import DTensor, SkipDTensorDispatch, init_device_mesh
from hyper_parallel.components.modules.vision import (
    PerceptionProjectorConfig,
    Siglip2VisionConfig,
    compute_image_token_count,
)
from hyper_parallel.core.activation_memory.api import checkpoint_wrapper
from hyper_parallel.core.fully_shard.api import fully_shard
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.distributed.encoder_parallel import (
    EncoderParallelConfig,
    build_encoder_parallel_runtime,
)
from hyper_parallel.models.freezing import apply_parameter_freezing
from hyper_parallel.models.place_holder import (
    PlaceHolderForConditionalGeneration,
    PlaceHolderVLConfig,
)
from hyper_parallel.models.place_holder.place_holder_spec import (
    MODEL_SPEC,
    configure_activation_checkpointing,
    get_freeze_groups,
    get_fsdp_wrap_modules,
)
from hyper_parallel.tools.checkpoint.merge_siglip2_vlm_ckpt import (
    MergeCheckpointOptions,
    iter_safetensors_dir,
    merge_siglip2_vlm_checkpoint,
    write_safetensors_file,
)
from tests.torch.utils import init_dist


class _CmhcDecoderBlock(nn.Module):
    """Lightweight Transformer + 4-stream cMHC block for NPU FSDP2/recompute verification."""

    def __init__(self, hidden_size: int, num_streams: int = 4) -> None:
        super().__init__()
        self.num_streams = num_streams
        self.norm = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, hidden_size * 2)
        self.fc2 = nn.Linear(hidden_size * 2, hidden_size)
        self.stream_mix = nn.Parameter(torch.full((num_streams,), 1.0 / num_streams))

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.stream_mix.float(), dim=0).to(streams.dtype).view(1, 1, self.num_streams, 1)
        collapsed = (streams * weights).sum(dim=2)
        update = self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(collapsed))))
        return streams + update.unsqueeze(2)


class _CmhcTextBackbone(nn.Module):
    """Reference 4-stream cMHC text decoder satisfying PlaceHolderVLModel's backbone contract."""

    def __init__(self, text_config: Any) -> None:
        super().__init__()
        self.gradient_checkpointing = False
        self.num_streams = int(getattr(text_config, "num_residual_streams", 4))
        hidden = int(text_config.hidden_size)
        self.embed_tokens = nn.Embedding(int(text_config.vocab_size), hidden)
        self.layers = nn.ModuleList([
            _CmhcDecoderBlock(hidden, self.num_streams)
            for _ in range(int(text_config.num_hidden_layers))
        ])
        self.norm = nn.LayerNorm(hidden)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, position_ids=None, **kwargs):
        del input_ids, attention_mask, position_ids, kwargs
        streams = inputs_embeds.unsqueeze(2).expand(-1, -1, self.num_streams, -1).clone()
        for layer in self.layers:
            streams = layer(streams)
        return self.norm(streams.mean(dim=2))


def _make_vlm_config(
    *,
    attention_backend: str = "auto",
    patch_size: int = 8,
    pos_grid: int = 4,
    projector_dim: int = 96,
    vision_hidden: int = 288,
    vision_heads: int = 4,
) -> PlaceHolderVLConfig:
    """Create a real-head_dim=72 (288/4=72) SigLIP2 + 4-stream cMHC VLM config."""
    return PlaceHolderVLConfig(
        text_config={
            "hidden_size": 128,
            "vocab_size": 256,
            "num_hidden_layers": 2,
            "num_residual_streams": 4,
            "cmhc_enable": True,
            "num_nextn_predict_layers": 0,
            "tie_word_embeddings": False,
            "initializer_range": 0.02,
        },
        vision_config=Siglip2VisionConfig(
            hidden_size=vision_hidden,
            intermediate_size=vision_hidden * 2,
            num_hidden_layers=2,
            num_attention_heads=vision_heads,
            patch_size=patch_size,
            position_embedding_size=pos_grid,
            attention_backend=attention_backend,
            sync_empty_vision_rank=True,
            projector=PerceptionProjectorConfig(
                spatial_merge_size=2,
                mlp_hidden_size=projector_dim,
                output_hidden_size=128,
                use_image_newline=True,
            ),
        ),
        image_token_id=255,
    )


def _init_npu_dist() -> tuple[int, int]:
    """Bind each worker to its own NPU before initializing the HCCL process group."""
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    return init_dist()


def _make_ref_model(
    base_model: PlaceHolderForConditionalGeneration,
    device: torch.device,
) -> PlaceHolderForConditionalGeneration:
    """Create a standalone single-card reference copy with cross-rank vision sync disabled."""
    ref = copy.deepcopy(base_model)
    ref.model.visual.config.sync_empty_vision_rank = False
    return ref.to(device)
def _build_base_model(cfg: PlaceHolderVLConfig, *, seed: int = 42) -> PlaceHolderForConditionalGeneration:
    """Build a deterministically initialized VLM on CPU."""
    torch.manual_seed(seed)
    return PlaceHolderForConditionalGeneration(cfg, text_model_factory=_CmhcTextBackbone)


def _wrap_recompute(model: PlaceHolderForConditionalGeneration) -> None:
    """Apply full activation checkpointing to both vision and language layers."""
    vis_layers = model.model.visual.vision_tower.encoder.layers
    for idx, layer in enumerate(vis_layers):
        vis_layers[idx] = checkpoint_wrapper(layer)
    text_layers = model.model.language_model.layers
    for idx, layer in enumerate(text_layers):
        text_layers[idx] = checkpoint_wrapper(layer)
    configure_activation_checkpointing(model)


def _wrap_fsdp2(
    model: PlaceHolderForConditionalGeneration,
    mesh: Any,
    *,
    param_dtype: torch.dtype,
    reduce_dtype: torch.dtype = torch.float32,
) -> PlaceHolderForConditionalGeneration:
    """Apply HyperParallel FSDP2 using adapter-declared disjoint vision + language child units."""
    mp_policy = MixedPrecisionPolicy(
        param_dtype=param_dtype,
        reduce_dtype=reduce_dtype,
        output_dtype=None,
        cast_forward_inputs=False,
    )
    module_by_fqn = dict(model.named_modules())
    for fqn in get_fsdp_wrap_modules(model):
        fully_shard(module_by_fqn[fqn], mesh=mesh, reshard_after_forward=True, mp_policy=mp_policy)
    for layer in model.model.language_model.layers:
        fully_shard(layer, mesh=mesh, reshard_after_forward=True, mp_policy=mp_policy)
    fully_shard(model, mesh=mesh, reshard_after_forward=True, mp_policy=mp_policy)
    return model


def _gather_full_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Convert a DTensor or plain tensor into a detached full CPU float32 tensor."""
    if isinstance(tensor, DTensor):
        return tensor.full_tensor().detach().float().cpu()
    return tensor.detach().float().cpu()


def _gather_named_params(model: nn.Module) -> dict[str, torch.Tensor]:
    """Gather all parameters to full CPU float32 tensors."""
    return {name: _gather_full_tensor(param) for name, param in model.named_parameters()}


def _gather_named_grads(model: nn.Module) -> dict[str, torch.Tensor | None]:
    """Gather all parameter gradients to full CPU float32 tensors."""
    return {
        name: (_gather_full_tensor(param.grad) if param.grad is not None else None)
        for name, param in model.named_parameters()
    }


def _make_rank_samples(
    rank_grids: list[list[tuple[int, int]]],
    *,
    patch_size: int,
    image_token_id: int = 255,
    seed: int = 100,
    pixel_dtype: torch.dtype = torch.float32,
) -> list[dict[str, Any]]:
    """Build deterministic per-rank multimodal samples with identical fixed sequence length."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    token_counts_per_rank = [
        sum(compute_image_token_count(h, w, 2, use_image_newline=True) for h, w in grids)
        for grids in rank_grids
    ]
    seq_len = max(token_counts_per_rank) + 12

    samples: list[dict[str, Any]] = []
    for grids, vis_tokens in zip(rank_grids, token_counts_per_rank):
        input_ids = torch.randint(1, 200, (1, seq_len), generator=gen, dtype=torch.long)
        labels = torch.randint(1, 200, (1, seq_len), generator=gen, dtype=torch.long)
        if vis_tokens > 0:
            input_ids[0, 2:2 + vis_tokens] = image_token_id
            labels[0, 2:2 + vis_tokens] = -100
            total_patches = sum(h * w for h, w in grids)
            pixels = torch.randn((total_patches, 3, patch_size, patch_size), generator=gen, dtype=torch.float32).to(
                dtype=pixel_dtype
            )
            grid_tensor = torch.tensor(grids, dtype=torch.long)
        else:
            pixels = None
            grid_tensor = None
        samples.append({
            "input_ids": input_ids,
            "labels": labels,
            "pixel_values": pixels,
            "image_grid_hw": grid_tensor,
        })
    return samples


def _to_device(sample: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move a sample dictionary to ``device``."""
    return {
        key: (value.to(device) if isinstance(value, torch.Tensor) else value)
        for key, value in sample.items()
    }


def _run_single_card_step(
    ref_model: nn.Module,
    all_samples: list[dict[str, Any]],
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    use_bf16_autocast: bool = False,
) -> tuple[float, dict[str, torch.Tensor | None]]:
    """Accumulate all 4 DP samples on one NPU (averaged by 1/4) as single-card ground truth."""
    if optimizer is not None:
        optimizer.zero_grad()
    else:
        ref_model.zero_grad(set_to_none=True)

    world = len(all_samples)
    total_loss = 0.0
    for sample in all_samples:
        dev_sample = _to_device(sample, device)
        if use_bf16_autocast:
            with torch.amp.autocast(device_type="npu", dtype=torch.bfloat16):
                out = ref_model(**dev_sample)
        else:
            out = ref_model(**dev_sample)
        scaled = out.loss / float(world)
        scaled.backward()
        total_loss += float(out.loss.detach().float().item()) / float(world)

    grads = {
        name: (param.grad.detach().float().cpu().clone() if param.grad is not None else None)
        for name, param in ref_model.named_parameters()
    }
    if optimizer is not None:
        optimizer.step()
    return total_loss, grads


def _make_dp_balance_runtime(
    model: nn.Module,
    mesh: Any,
    *,
    world_size: int,
    rank: int,
    dp_group_size: int | None = None,
    balance_cost: str = "encoder_flops",
) -> Any:
    """Construct :class:`DPEncoderBalanceRuntime` through the public builder."""
    mesh_ctx = SimpleNamespace(
        device_mesh=mesh,
        dp_size=world_size,
        dp_rank=rank,
        tp_size=1,
        cp_size=1,
        ep_size=1,
        pp_size=1,
    )
    ep_cfg = EncoderParallelConfig(
        enabled=True,
        mode="dp_balance",
        dp_group_size=dp_group_size,
        encoder_cp_size=1,
        packed_attention=True,
        projector_mode="leader",
        overlap=False,
        balance_cost=balance_cost,
    )
    return build_encoder_parallel_runtime(
        config=ep_cfg,
        mesh_context=mesh_ctx,
        model=model,
        model_adapter_spec=MODEL_SPEC,
        execution_options={},
    )


def _assert_grad_parity(
    ref_grads: dict[str, torch.Tensor | None],
    dist_grads: dict[str, torch.Tensor | None],
    *,
    atol: float,
    rtol: float,
    label: str,
) -> tuple[float, str]:
    """Compare every parameter gradient between single-card reference and distributed run."""
    worst_diff = 0.0
    worst_name = ""
    for name, ref_g in ref_grads.items():
        dist_g = dist_grads[name]
        if ref_g is None:
            if dist_g is not None:
                raise AssertionError(f"[{label}] expected None grad for {name}, got norm {dist_g.norm().item()}")
            continue
        if dist_g is None:
            raise AssertionError(f"[{label}] missing distributed grad for {name}")
        diff = (ref_g - dist_g).abs().max().item()
        if diff > worst_diff:
            worst_diff = diff
            worst_name = name
        if not torch.allclose(ref_g, dist_g, atol=atol, rtol=rtol):
            raise AssertionError(
                f"[{label}] grad mismatch on {name}: max_abs={diff:.6e}, "
                f"ref_norm={ref_g.norm().item():.6e}, dist_norm={dist_g.norm().item():.6e}"
            )
    return worst_diff, worst_name


def test_single_vs_multicard_dp_balance_fp32_parity() -> None:
    """Verify 3-step exact FP32 parity: Single-Card vs 4-Card FSDP2 + dp_balance (heterogeneous AnyRes)."""
    rank, device_id = _init_npu_dist()
    world_size = dist.get_world_size()
    device = torch.device(f"npu:{device_id}")
    mesh = init_device_mesh(device_type="npu", mesh_shape=(world_size,), mesh_dim_names=("dp",))

    cfg = _make_vlm_config(attention_backend="sdpa", patch_size=8, pos_grid=4, projector_dim=96)
    base_model = _build_base_model(cfg, seed=42)

    ref_model = _make_ref_model(base_model, device)
    dist_model = copy.deepcopy(base_model).to(device)
    _wrap_fsdp2(dist_model, mesh, param_dtype=torch.float32, reduce_dtype=torch.float32)

    runtime = _make_dp_balance_runtime(dist_model, mesh, world_size=world_size, rank=rank)
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=1e-3, weight_decay=0.01)
    dist_opt = torch.optim.AdamW(dist_model.parameters(), lr=1e-3, weight_decay=0.01)

    # Heterogeneous multi-resolution batches across 4 DP ranks (rank 2 is pure text!).
    step_grids = [
        [[(8, 8), (6, 4), (4, 8)], [(6, 6)], [], [(4, 6), (8, 4)]],
        [[(4, 4)], [], [(8, 6), (6, 8)], [(4, 8)]],
        [[], [(8, 8), (4, 4)], [(6, 6)], [(6, 4), (4, 6), (4, 4)]],
    ]

    for step_idx, rank_grids in enumerate(step_grids):
        all_samples = _make_rank_samples(rank_grids, patch_size=8, seed=100 + step_idx, pixel_dtype=torch.float32)
        ref_loss, ref_grads = _run_single_card_step(ref_model, all_samples, device, optimizer=ref_opt)

        dist_opt.zero_grad()
        local_sample = _to_device(all_samples[rank], device)
        plan = runtime.create_deferred_plan()
        out = dist_model(**local_sample, encoder_parallel_plan=plan)
        out.loss.backward()

        loss_t = out.loss.detach().float()
        dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
        dist_loss = float(loss_t.item())
        dist_grads = _gather_named_grads(dist_model)
        with SkipDTensorDispatch():
            dist_opt.step()

        loss_diff = abs(ref_loss - dist_loss)
        if loss_diff > 1e-5:
            raise AssertionError(f"step {step_idx} FP32 loss mismatch: ref={ref_loss:.7f}, dist={dist_loss:.7f}")
        worst_grad_diff, worst_name = _assert_grad_parity(
            ref_grads, dist_grads, atol=2e-4, rtol=2e-4, label=f"fp32_step{step_idx}"
        )
        if rank == 0:
            print(
                f"[FP32 Parity step {step_idx}] ref_loss={ref_loss:.7f} dist_loss={dist_loss:.7f} "
                f"loss_diff={loss_diff:.2e} max_grad_diff={worst_grad_diff:.2e} ({worst_name}) "
                f"identity={plan.last_is_identity_route}",
                flush=True,
            )

    # Verify post-3-step full gathered parameters match single-card reference.
    ref_params = {k: p.detach().float().cpu() for k, p in ref_model.named_parameters()}
    dist_params = _gather_named_params(dist_model)
    max_param_diff = max((ref_params[k] - dist_params[k]).abs().max().item() for k in ref_params)
    if max_param_diff > 5e-4:
        raise AssertionError(f"post-3-step FP32 parameter mismatch: max_param_diff={max_param_diff:.6e}")
    if rank == 0:
        print(f"[FP32 Parity PASS] 3-step max_param_diff={max_param_diff:.2e}", flush=True)
    dist.destroy_process_group()


def test_single_vs_multicard_dp_balance_bf16_npu_flash_parity() -> None:
    """Verify 3-step BF16 + NPU TND (head_dim=72) self-consistency: Single-Card vs Local-FSDP2 vs dp_balance."""
    rank, device_id = _init_npu_dist()
    world_size = dist.get_world_size()
    device = torch.device(f"npu:{device_id}")
    mesh = init_device_mesh(device_type="npu", mesh_shape=(world_size,), mesh_dim_names=("dp",))

    # head_dim = 288 / 4 = 72 (exact SigLIP2-So400m head_dim) with auto -> NPU TND flash attention!
    cfg = _make_vlm_config(attention_backend="auto", patch_size=8, pos_grid=4, projector_dim=96)
    base_model = _build_base_model(cfg, seed=77)

    ref_model = _make_ref_model(base_model, device)
    local_fsdp_model = copy.deepcopy(base_model).to(device)
    dp_bal_model = copy.deepcopy(base_model).to(device)

    _wrap_fsdp2(local_fsdp_model, mesh, param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    _wrap_fsdp2(dp_bal_model, mesh, param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    runtime = _make_dp_balance_runtime(dp_bal_model, mesh, world_size=world_size, rank=rank)
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=5e-4, weight_decay=0.01)
    local_opt = torch.optim.AdamW(local_fsdp_model.parameters(), lr=5e-4, weight_decay=0.01)
    bal_opt = torch.optim.AdamW(dp_bal_model.parameters(), lr=5e-4, weight_decay=0.01)

    step_grids = [
        [[(8, 8), (6, 4)], [(4, 6)], [], [(6, 6), (4, 4)]],
        [[(6, 8)], [(4, 4), (4, 8)], [(6, 4)], []],
        [[], [(8, 4)], [(6, 6), (4, 6)], [(8, 6)]],
    ]

    for step_idx, rank_grids in enumerate(step_grids):
        all_samples = _make_rank_samples(rank_grids, patch_size=8, seed=200 + step_idx, pixel_dtype=torch.bfloat16)
        ref_loss, ref_grads = _run_single_card_step(
            ref_model, all_samples, device, optimizer=ref_opt, use_bf16_autocast=True
        )

        # Arm A: 4-card FSDP2 without dp_balance (local DP + empty-rank dummy sync).
        local_opt.zero_grad()
        local_sample = _to_device(all_samples[rank], device)
        out_local = local_fsdp_model(**local_sample)
        out_local.loss.backward()
        loss_local_t = out_local.loss.detach().float()
        dist.all_reduce(loss_local_t, op=dist.ReduceOp.AVG)
        loss_local = float(loss_local_t.item())
        grads_local = _gather_named_grads(local_fsdp_model)
        with SkipDTensorDispatch():
            local_opt.step()

        # Arm B: 4-card FSDP2 WITH dp_balance.
        bal_opt.zero_grad()
        plan = runtime.create_deferred_plan()
        out_bal = dp_bal_model(**local_sample, encoder_parallel_plan=plan)
        out_bal.loss.backward()
        loss_bal_t = out_bal.loss.detach().float()
        dist.all_reduce(loss_bal_t, op=dist.ReduceOp.AVG)
        loss_bal = float(loss_bal_t.item())
        grads_bal = _gather_named_grads(dp_bal_model)
        with SkipDTensorDispatch():
            bal_opt.step()

        # 4-card local-FSDP2 vs 4-card dp_balance share exact same BF16 parameter rounding and NPU TND kernels.
        diff_local_vs_bal = abs(loss_local - loss_bal)
        diff_ref_vs_bal = abs(ref_loss - loss_bal)
        if diff_local_vs_bal > 1e-4:
            raise AssertionError(
                f"step {step_idx} BF16 local_fsdp vs dp_balance loss mismatch: "
                f"local={loss_local:.6f}, bal={loss_bal:.6f}"
            )
        if diff_ref_vs_bal > 2e-2:
            raise AssertionError(
                f"step {step_idx} BF16 single-card vs dp_balance loss mismatch: "
                f"ref={ref_loss:.6f}, bal={loss_bal:.6f}"
            )
        worst_lb, worst_lb_name = _assert_grad_parity(
            grads_local, grads_bal, atol=5e-3, rtol=5e-2, label=f"bf16_local_vs_bal_step{step_idx}"
        )
        worst_rb, worst_rb_name = _assert_grad_parity(
            ref_grads, grads_bal, atol=5e-2, rtol=1e-1, label=f"bf16_ref_vs_bal_step{step_idx}"
        )
        if rank == 0:
            print(
                f"[BF16 NPU-TND head_dim=72 step {step_idx}] ref={ref_loss:.6f} local_fsdp={loss_local:.6f} "
                f"dp_bal={loss_bal:.6f} | local_vs_bal_grad={worst_lb:.2e} ({worst_lb_name}) "
                f"ref_vs_bal_grad={worst_rb:.2e} ({worst_rb_name})",
                flush=True,
            )
    dist.destroy_process_group()


def test_extreme_skew_subgroup_and_identity_fastpath() -> None:
    """Verify [4,0,0,0], [2,0,0,0], uniform identity fast path, and dp_group_size=2 on 4 NPUs."""
    rank, device_id = _init_npu_dist()
    world_size = dist.get_world_size()
    device = torch.device(f"npu:{device_id}")
    mesh = init_device_mesh(device_type="npu", mesh_shape=(world_size,), mesh_dim_names=("dp",))

    cfg = _make_vlm_config(attention_backend="sdpa", patch_size=8, pos_grid=4, projector_dim=64)
    base_model = _build_base_model(cfg, seed=19)
    ref_model = _make_ref_model(base_model, device)
    dist_model = copy.deepcopy(base_model).to(device)
    _wrap_fsdp2(dist_model, mesh, param_dtype=torch.float32, reduce_dtype=torch.float32)

    full_runtime = _make_dp_balance_runtime(dist_model, mesh, world_size=world_size, rank=rank, dp_group_size=None)
    sub_runtime = _make_dp_balance_runtime(dist_model, mesh, world_size=world_size, rank=rank, dp_group_size=2)

    scenarios = [
        ("extreme_skew_4_0_0_0", full_runtime, [[(8, 6), (6, 6), (4, 8), (4, 4)], [], [], []], False),
        ("undersubscribed_2_0_0_0", full_runtime, [[(6, 6), (4, 4)], [], [], []], False),
        ("uniform_identity_1_1_1_1", full_runtime, [[(4, 4)], [(4, 4)], [(4, 4)], [(4, 4)]], True),
        ("subgroup_dp2_cross_empty", sub_runtime, [[(6, 4), (4, 6)], [], [], []], None),
    ]

    for name, rt, rank_grids, expect_identity in scenarios:
        all_samples = _make_rank_samples(rank_grids, patch_size=8, seed=300, pixel_dtype=torch.float32)
        ref_loss, ref_grads = _run_single_card_step(ref_model, all_samples, device, optimizer=None)

        dist_model.zero_grad(set_to_none=True)
        plan = rt.create_deferred_plan()
        out = dist_model(**_to_device(all_samples[rank], device), encoder_parallel_plan=plan)
        out.loss.backward()

        loss_t = out.loss.detach().float()
        dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
        dist_loss = float(loss_t.item())
        dist_grads = _gather_named_grads(dist_model)

        if abs(ref_loss - dist_loss) > 1e-5:
            raise AssertionError(f"[{name}] loss mismatch: ref={ref_loss:.7f}, dist={dist_loss:.7f}")
        if expect_identity is not None and plan.last_is_identity_route != expect_identity:
            raise AssertionError(f"[{name}] expected identity={expect_identity}, got {plan.last_is_identity_route}")
        worst, worst_key = _assert_grad_parity(ref_grads, dist_grads, atol=2e-4, rtol=2e-4, label=name)
        if rank == 0:
            print(
                f"[{name} PASS] loss_diff={abs(ref_loss - dist_loss):.2e} "
                f"max_grad_diff={worst:.2e} ({worst_key}) identity={plan.last_is_identity_route}",
                flush=True,
            )
    dist.destroy_process_group()


def test_freeze_stages_and_recompute_npu_fsdp2() -> None:
    """Verify 3-way freeze stages + pure-text Stage 1 guard + recompute off/full parity on 4 NPUs."""
    rank, device_id = _init_npu_dist()
    world_size = dist.get_world_size()
    device = torch.device(f"npu:{device_id}")
    mesh = init_device_mesh(device_type="npu", mesh_shape=(world_size,), mesh_dim_names=("dp",))

    cfg = _make_vlm_config(attention_backend="auto", patch_size=8, pos_grid=4, projector_dim=64)
    base_model = _build_base_model(cfg, seed=55)

    # 1. Verify Stage 1 (T/F/T), Stage 2 (F/F/T), and Vision-only ablation (F/T/T) with FSDP2 + recompute.
    freeze_stages = [
        ("stage1_projector_only", {"vision": True, "projector": False, "language": True}, True),
        ("stage2_vision_and_projector", {"vision": False, "projector": False, "language": True}, False),
        ("ablation_vision_only", {"vision": False, "projector": True, "language": True}, False),
    ]
    for stage_name, freeze_map, test_empty_batch in freeze_stages:
        model = copy.deepcopy(base_model).to(device)
        apply_parameter_freezing(model, freeze_map, freeze_groups_override=get_freeze_groups(model))
        _wrap_recompute(model)
        _wrap_fsdp2(model, mesh, param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        runtime = _make_dp_balance_runtime(model, mesh, world_size=world_size, rank=rank)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params, lr=1e-2)

        before = _gather_named_params(model)
        samples = _make_rank_samples([[(6, 4), (4, 4)], [], [(4, 6)], []], patch_size=8, seed=401,
                                     pixel_dtype=torch.bfloat16)
        opt.zero_grad()
        out = model(**_to_device(samples[rank], device), encoder_parallel_plan=runtime.create_deferred_plan())
        out.loss.backward()
        with SkipDTensorDispatch():
            opt.step()
        after = _gather_named_params(model)

        for name, old_w in before.items():
            new_w = after[name]
            is_vision = name.startswith("model.visual.vision_tower.")
            is_proj = name.startswith("model.visual.projector.")
            frozen = (
                (is_vision and freeze_map["vision"])
                or (is_proj and freeze_map["projector"])
                or ((not is_vision and not is_proj) and freeze_map["language"])
            )
            diff = (old_w - new_w).abs().max().item()
            if frozen and diff != 0.0:
                raise AssertionError(f"[{stage_name}] frozen param {name} changed by {diff}")
            if not frozen and diff == 0.0 and not name.endswith(".bias"):
                raise AssertionError(f"[{stage_name}] trainable param {name} did not update")

        if test_empty_batch:
            # Stage 1 with [0, 0, 0, 0] pure-text batch must run backward cleanly with exact 0 grads.
            empty_samples = _make_rank_samples([[], [], [], []], patch_size=8, seed=402, pixel_dtype=torch.bfloat16)
            opt.zero_grad()
            out_empty = model(
                **_to_device(empty_samples[rank], device),
                encoder_parallel_plan=runtime.create_deferred_plan(),
            )
            out_empty.loss.backward()
            empty_grads = _gather_named_grads(model)
            for name, grad in empty_grads.items():
                if name.startswith("model.visual.projector."):
                    if grad is None or grad.abs().max().item() != 0.0:
                        raise AssertionError(f"[{stage_name}] empty batch projector grad must be exact 0 on {name}")

        if rank == 0:
            print(f"[{stage_name} PASS] frozen weights bitwise unchanged; trainable updated", flush=True)

    # 2. Verify Stage 3 (all trainable): recompute OFF vs recompute FULL exact parity under FSDP2 + dp_balance.
    model_no_rc = copy.deepcopy(base_model).to(device)
    model_full_rc = copy.deepcopy(base_model).to(device)
    _wrap_recompute(model_full_rc)
    _wrap_fsdp2(model_no_rc, mesh, param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    _wrap_fsdp2(model_full_rc, mesh, param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

    rt_no_rc = _make_dp_balance_runtime(model_no_rc, mesh, world_size=world_size, rank=rank)
    rt_full_rc = _make_dp_balance_runtime(model_full_rc, mesh, world_size=world_size, rank=rank)

    samples = _make_rank_samples([[(8, 6), (4, 4)], [(6, 4)], [], [(4, 8)]], patch_size=8, seed=403,
                                 pixel_dtype=torch.bfloat16)
    local_s = _to_device(samples[rank], device)

    out_a = model_no_rc(**local_s, encoder_parallel_plan=rt_no_rc.create_deferred_plan())
    out_a.loss.backward()
    grads_a = _gather_named_grads(model_no_rc)

    out_b = model_full_rc(**local_s, encoder_parallel_plan=rt_full_rc.create_deferred_plan())
    out_b.loss.backward()
    grads_b = _gather_named_grads(model_full_rc)

    if abs(out_a.loss.item() - out_b.loss.item()) > 1e-6:
        raise AssertionError(f"recompute off vs full loss mismatch: {out_a.loss.item()} vs {out_b.loss.item()}")
    worst_rc, worst_rc_name = _assert_grad_parity(
        grads_a, grads_b, atol=1e-5, rtol=1e-5, label="recompute_off_vs_full"
    )
    if rank == 0:
        print(f"[Recompute OFF vs FULL PASS] max_grad_diff={worst_rc:.2e} ({worst_rc_name})", flush=True)
    dist.destroy_process_group()


def test_merged_checkpoint_strict_load_npu_fsdp2() -> None:
    """Verify offline single-checkpoint merge loads strictly and matches single-card parity on 4 NPUs."""
    rank, device_id = _init_npu_dist()
    world_size = dist.get_world_size()
    device = torch.device(f"npu:{device_id}")
    mesh = init_device_mesh(device_type="npu", mesh_shape=(world_size,), mesh_dim_names=("dp",))

    cfg = _make_vlm_config(attention_backend="sdpa", patch_size=16, pos_grid=4, projector_dim=80)
    seed_model = _build_base_model(cfg, seed=88)

    shared_dir_list: list[str] = [""]
    tmp_obj = None
    if rank == 0:
        tmp_obj = tempfile.TemporaryDirectory()
        root = Path(tmp_obj.name)
        llm_dir = root / "llm"
        vis_dir = root / "siglip2"
        merged_dir = root / "merged"
        llm_dir.mkdir()
        vis_dir.mkdir()

        # Export synthetic LLM weights (model.* -> remapped to model.language_model.* by merger).
        llm_tensors = {}
        for name, param in seed_model.named_parameters():
            if name.startswith("model.language_model."):
                llm_tensors["model." + name[len("model.language_model."):]] = param.detach().clone()
            elif name.startswith("lm_head."):
                llm_tensors[name] = param.detach().clone()
        write_safetensors_file(llm_tensors, llm_dir / "model.safetensors")
        (llm_dir / "config.json").write_text(json.dumps(cfg.to_dict()["text_config"]), encoding="utf-8")

        # Export synthetic HF SigLIP2 weights (vision_model.* + extra head.* to drop).
        vis_tensors = {
            "vision_model." + name: param.detach().clone()
            for name, param in seed_model.model.visual.vision_tower.named_parameters()
        }
        vis_tensors["vision_model.head.probe"] = torch.randn(1, 1, 288)
        write_safetensors_file(vis_tensors, vis_dir / "model.safetensors")
        (vis_dir / "config.json").write_text(
            json.dumps({
                "model_type": "siglip2",
                "vision_config": {
                    "hidden_size": 288,
                    "intermediate_size": 576,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_channels": 3,
                    "patch_size": 16,
                    "image_size": 64,
                },
            }),
            encoding="utf-8",
        )

        merge_siglip2_vlm_checkpoint(MergeCheckpointOptions(
            target_arch="place_holder",
            llm_ckpt=llm_dir,
            vision_ckpt=vis_dir,
            output_dir=merged_dir,
            patch_size=16,
            position_embedding_size=4,
            spatial_merge_size=2,
            projector_hidden_size=80,
            use_image_newline=True,
            pos_embed_policy="strict",
            patch_embed_policy="strict",
            image_token_id=255,
            dtype="float32",
            seed=99,
        ))
        shared_dir_list[0] = str(merged_dir)

    dist.broadcast_object_list(shared_dir_list, src=0)
    merged_path = Path(shared_dir_list[0])
    merged_cfg = PlaceHolderVLConfig.from_json_file(merged_path / "config.json")
    merged_cfg.vision_config.attention_backend = "sdpa"
    loaded_state = dict(iter_safetensors_dir(merged_path))

    ref_model = PlaceHolderForConditionalGeneration(merged_cfg, text_model_factory=_CmhcTextBackbone)
    ref_model.load_state_dict(loaded_state, strict=True)
    ref_model.model.visual.config.sync_empty_vision_rank = False
    ref_model = ref_model.to(device)

    dist_model = PlaceHolderForConditionalGeneration(merged_cfg, text_model_factory=_CmhcTextBackbone)
    dist_model.load_state_dict(loaded_state, strict=True)
    dist_model = dist_model.to(device)
    _wrap_fsdp2(dist_model, mesh, param_dtype=torch.float32, reduce_dtype=torch.float32)
    runtime = _make_dp_balance_runtime(dist_model, mesh, world_size=world_size, rank=rank)

    all_samples = _make_rank_samples([[(4, 4), (6, 4)], [(4, 4)], [], [(4, 6)]], patch_size=16, seed=505)
    ref_loss, ref_grads = _run_single_card_step(ref_model, all_samples, device, optimizer=None)

    out = dist_model(**_to_device(all_samples[rank], device), encoder_parallel_plan=runtime.create_deferred_plan())
    out.loss.backward()
    loss_t = out.loss.detach().float()
    dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
    dist_grads = _gather_named_grads(dist_model)

    if abs(ref_loss - float(loss_t.item())) > 1e-5:
        raise AssertionError(f"merged ckpt loss mismatch: ref={ref_loss:.7f}, dist={float(loss_t.item()):.7f}")
    worst, worst_key = _assert_grad_parity(ref_grads, dist_grads, atol=2e-4, rtol=2e-4, label="merged_ckpt_parity")
    dist.barrier()
    if rank == 0:
        print(f"[Merged Single-Ckpt Strict Load PASS] max_grad_diff={worst:.2e} ({worst_key})", flush=True)
        if tmp_obj is not None:
            tmp_obj.cleanup()
    dist.destroy_process_group()


if __name__ == "__main__":
    case_name = sys.argv[1]
    globals()[case_name]()
