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
"""Thirty-step full-model precision workers for the GLM-5.3 Encoder-CP PR.

Every role trains the *complete* model - vision tower, text decoder and LM head -
on the same synthetic replay, with the same initial weights and the same
optimizer. The decoder is CP-sharded in every role; only the encoder topology
differs, so any divergence is attributable to the vision path:

=========  ==================  ================================
role       encoder_cp_size     vision execution
=========  ==================  ================================
``E1``     1                   every decoder-CP rank holds
                               the whole image
``E2``     2                   the image is split across the
                               decoder-CP pair
``E2B``    2                   exact rerun of ``E2``
=========  ==================  ================================

This differs from ``_test_glm5_next_precision_500.py``, which scores a
regression head on connector rows and never enters the decoder. Here the loss is
the language-model cross-entropy of the routed image tokens, so the check covers
``Glm5NextModel.forward``: plan creation, patch transport, embedding injection,
the text decoder and the backward pass through the differentiable exchange.

The MTP layer and the grouped-expert MLP are switched off on purpose: neither is
on the vision gradient path, and both add failure modes that this check would be
blaming for the wrong reason. ``rectify``-style objectives are out of scope.

Launcher: ``test_glm5_next_model_precision.py`` (never imports torch).
Comparison: ``_model_precision_compare.py``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from torch import nn
from transformers.models.glm5_next.configuration_glm5_next import (
    Glm5NextConfig,
    Glm5NextTextConfig,
    Glm5NextVisionConfig,
)

from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.distributed.encoder_parallel.config import EncoderParallelConfig
from hyper_parallel.distributed.encoder_parallel.contracts import EncoderLocalInputs
from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelRuntime
from hyper_parallel.models.glm5_next.components.encoder_parallel import (
    get_encoder_parallel_spec,
    replace_vision_attention,
)
from hyper_parallel.models.glm5_next.modeling_glm5_next import (
    Glm5NextForConditionalGeneration,
    Glm5NextModel,
)
from hyper_parallel.models.replacement import (
    ModuleReplacementSpec,
    apply_module_replacements,
    compile_module_replacements,
)
from tests.common.evidence import emit_line

_INIT_SEED = 20261216
_SEQ_LEN = 16
_VOCAB = 256
_IMAGE_TOKEN_ID = 250
_GRID = (1, 4, 4)
_VISION_HEADS = 4
_CLIP = 1.0
# Steps whose index satisfies this predicate carry no image at all, so the
# ``plan.active == False`` fallback runs inside the same trajectory.
_TEXT_ONLY_EVERY = 4


class _Role(NamedTuple):
    """Static build and topology description of one precision role."""

    name: str
    encoder_cp: int
    cards: int


_ROLES = {
    "E1": _Role(name="E1", encoder_cp=1, cards=2),
    "E2": _Role(name="E2", encoder_cp=2, cards=2),
    "E2B": _Role(name="E2b", encoder_cp=2, cards=2),
    "SELF": _Role(name="SELF", encoder_cp=1, cards=1),
}
_WRITERS = frozenset({"E1", "SELF"})


def _tiny_config() -> Glm5NextConfig:
    """Build the smallest config that still exercises every decoder layer type."""
    text = Glm5NextTextConfig(
        vocab_size=_VOCAB,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        kv_lora_rank=32,
        q_lora_rank=64,
        v_head_dim=32,
        qk_nope_head_dim=32,
        qk_rope_head_dim=0,
        linear_head_dim=16,
        linear_num_heads=4,
        hc_mult=2,
        index_kpool=4,
        index_topk=16,
        index_head_dim=16,
        index_n_heads=2,
        max_position_embeddings=4096,
        layer_types=["linear_attention", "indexed_attention"],
        mlp_layer_types=["dense", "sparse"],
        indexer_types=["full", "full"],
        pad_token_id=0,
        use_cache=False,
        attn_implementation="eager",
        use_grouped_experts=False,
        linear_attention_backend="eager",
        mhc_backend="eager",
        kpool_layout="expanded",
        mtp_weight=0.0,
    )
    vision = Glm5NextVisionConfig(
        depth=2,
        hidden_size=32,
        num_heads=_VISION_HEADS,
        intermediate_size=64,
        out_hidden_size=64,
        projection_intermediate_size=64,
        image_size=16,
        patch_size=8,
        temporal_patch_size=2,
        spatial_merge_size=2,
        attn_implementation="eager",
    )
    return Glm5NextConfig(
        vision_config=vision,
        text_config=text,
        image_token_id=_IMAGE_TOKEN_ID,
        attn_implementation="eager",
    )


def _configure_determinism() -> None:
    """Enable every deterministic switch the acceptance rule names."""
    os.environ.setdefault("HCCL_DETERMINISTIC", "true")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _build_model(config: Glm5NextConfig) -> nn.Module:
    """Build the HyperParallel wrapper and swap in its own inner decoder."""
    torch.manual_seed(_INIT_SEED)
    wrapper = Glm5NextForConditionalGeneration.from_config(config)
    # Rebuild the FP32 decoder in the original seed order for replay compatibility.
    wrapper.model = Glm5NextModel(config)
    if getattr(config, "tie_word_embeddings", False):
        # The wrapper tied the head to the discarded embedding; re-tie it to the
        # live decoder, otherwise the LM head trains against an orphan tensor.
        wrapper.lm_head.weight = wrapper.model.language_model.embed_tokens.weight
    return wrapper


def _install_attention(model: nn.Module) -> None:
    """Replace every visual attention with the Encoder-CP implementation."""
    rule = ModuleReplacementSpec(
        match=("model.visual.blocks.*.attn",),
        factory=replace_vision_attention,
        module_type=type(model.model.visual.blocks[0].attn),
    )
    apply_module_replacements(model, compile_module_replacements(model, (rule,)), weights_mapping=[])


def _setup_dist(role: _Role, device_type: str) -> tuple[int, int, Any]:
    """Initialise one process group and the Encoder-CP mesh."""
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != role.cards:
        raise SystemExit(f"role {role.name} needs {role.cards} cards; world_size={world}")
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if device_type == "npu":
        import torch_npu  # noqa: F401  pylint: disable=unused-import,import-outside-toplevel

        torch.npu.set_device(local_rank)
        dist.init_process_group("hccl")
    else:
        dist.init_process_group("gloo")
    # A one-card self-check keeps the same mesh shape so the plan path still runs;
    # every collective inside the runtime then short-circuits on a size-1 group.
    mesh = init_device_mesh(device_type, (1, world, 1), mesh_dim_names=("dp", "cp", "tp"),
                            rank_list=tuple(range(world)), init_backend=True)
    context = SimpleNamespace(device_mesh=mesh, cp_size=world, tp_size=1, cp_rank=rank, tp_rank=0,
                              pp_size=1, sequence_parallel=False, loss_parallel=False)
    return rank, world, context


def _sync_init(model: nn.Module, path: Path, *, write: bool, rank: int) -> None:
    """Materialise or load the bit-identical starting point shared by every role."""
    if write:
        if rank == 0:
            state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            path.parent.mkdir(parents=True, exist_ok=True)
            save_file(state, str(path))
        return
    if not path.exists():
        raise SystemExit(f"initial weights missing; run role E1 first; path={path}")
    model.load_state_dict(load_file(str(path)), strict=True)


def _sample(step: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Build one deterministic synthetic batch, identical on every rank."""
    generator = torch.Generator().manual_seed(_INIT_SEED * 1000 + step)
    ids = torch.randint(3, _VOCAB - 2, (1, _SEQ_LEN), generator=generator)
    if step % _TEXT_ONLY_EVERY == _TEXT_ONLY_EVERY - 1:
        return ids, {}
    temporal, height, width = _GRID
    patch_width = 3 * 2 * 8 * 8
    rows = temporal * height * width
    # One image straddles the CP cut, two images keep each half self-contained;
    # both layouts matter because they produce different segment tables.
    starts = [6] if step % 2 == 0 else [2, 10]
    for start in starts:
        ids[:, start:start + rows // 4] = _IMAGE_TOKEN_ID
    pixels = torch.randn(len(starts) * rows, patch_width, generator=generator)
    grid = torch.tensor([_GRID] * len(starts), dtype=torch.long)
    return ids, {
        "pixel_values": pixels,
        "image_grid_thw": grid,
        "image_token_starts": torch.tensor(starts, dtype=torch.long),
    }


def _update_digest(digest: Any, ids: torch.Tensor, image: dict[str, torch.Tensor]) -> None:
    """Fold one sample's inputs into the step input hash."""
    digest.update(ids.contiguous().numpy().tobytes())
    for name in ("pixel_values", "image_grid_thw", "image_token_starts"):
        value = image.get(name)
        if value is None:
            digest.update(b"none")
            continue
        tensor = value.contiguous()
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())


def _reduce_gradients(params: list[nn.Parameter], world: int) -> None:
    """Sum the partial gradients each rank accumulated for its own token rows."""
    if world == 1:
        return
    for param in params:
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)


def _global_norm(params: list[nn.Parameter]) -> float:
    """Pre-clip L2 norm of the reduced gradients."""
    total = None
    for param in params:
        if param.grad is None:
            continue
        contribution = param.grad.detach().float().pow(2).sum()
        total = contribution if total is None else total + contribution
    return float(total.sqrt()) if total is not None else 0.0


def _step_inputs(runtime: EncoderParallelRuntime | None, ids_local: torch.Tensor,
                 image: dict[str, torch.Tensor], device: torch.device) -> dict[str, Any]:
    """Derive the plan and the local patch payload exactly as the transport does."""
    if runtime is None:
        return {}
    batch = {"input_ids": ids_local, **image}
    items, layout = runtime.preflight_batch(batch)
    plan = runtime.finalize_plan(items, layout)
    inputs: dict[str, Any] = {"encoder_parallel_plan": plan}
    if plan.active:
        inputs["encoder_parallel_inputs"] = EncoderLocalInputs(
            runtime.bridge.pack_payload(batch, plan.local_segments, device=device),
        )
    return inputs


def _run(role: _Role, out_dir: Path, steps: int, lr: float, device_type: str) -> None:
    """Train one role for ``steps`` steps and stream its per-step metrics."""
    rank, world, context = _setup_dist(role, device_type)
    if device_type == "npu":
        device = torch.device(device_type, int(os.environ.get("LOCAL_RANK", rank)))
    else:
        device = torch.device("cpu")
    config = _tiny_config()
    model = _build_model(config).to(device)
    model.train()
    _sync_init(model, out_dir / "weights" / "init.safetensors", write=role.name in _WRITERS, rank=rank)
    runtime = None
    if role.encoder_cp >= 1 and context is not None:
        _install_attention(model)
        runtime = EncoderParallelRuntime(
            config=EncoderParallelConfig(enabled=True, encoder_cp_size=role.encoder_cp),
            mesh_context=context, model=model, spec=get_encoder_parallel_spec(),
            execution_options={"micro_batch_size": 1, "compile_enabled": False, "validate_placement": False},
        )
    params = list(model.parameters())
    # The sparse-attention indexer only produces a gradient through its own loss
    # term, which this check disables, so a plain "every parameter has a gradient"
    # rule would fail for a reason unrelated to the vision path. Track the vision
    # tower separately and keep the rest as a diagnostic.
    vision_params = [param for name, param in model.named_parameters() if name.startswith("model.visual.")]
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.0)

    run_dir = out_dir / "runs" / role.name
    run_dir.mkdir(parents=True, exist_ok=True)
    stream = (run_dir / "metrics.jsonl").open("w", encoding="utf-8") if rank == 0 else None
    local_length = _SEQ_LEN // world
    emit_line(f"[precision] role={role.name} rank={rank} world={world} device={device_type} "
              f"encoder_cp={role.encoder_cp} seq_len={_SEQ_LEN} local_len={local_length} steps={steps} "
              f"params={sum(p.numel() for p in params)}")
    try:
        for step in range(steps):
            ids, image = _sample(step)
            offset = rank * local_length
            ids_local = ids[:, offset:offset + local_length].to(device)
            device_image = {name: value.to(device) for name, value in image.items()}
            inputs = _step_inputs(runtime, ids_local, device_image, device)
            outputs = model(input_ids=ids_local, **inputs)
            logits = outputs.logits.float()
            targets = ids_local[:, 1:]
            token_sum = nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, _VOCAB), targets.reshape(-1), reduction="sum",
            )
            count = torch.tensor(float(local_length - 1), device=device)
            total = count.clone()
            if world > 1:
                dist.all_reduce(total, op=dist.ReduceOp.SUM)
            (token_sum / total).backward()
            _reduce_gradients(params, world)
            pre_clip = float(nn.utils.clip_grad_norm_(params, max_norm=_CLIP, error_if_nonfinite=False))
            reduced_sum = token_sum.detach().clone()
            if world > 1:
                dist.all_reduce(reduced_sum, op=dist.ReduceOp.SUM)
            loss = float(reduced_sum / total)
            digest = hashlib.sha256()
            _update_digest(digest, ids, image)
            zero_params = sum(1 for param in params if param.grad is None or not bool(param.grad.any()))
            vision_zero = sum(1 for param in vision_params if param.grad is None or not bool(param.grad.any()))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            row = {
                "step": step,
                "loss": loss,
                "pre_clip_global_norm": pre_clip,
                "lr": lr,
                "input_hash": digest.hexdigest(),
                "tokens_scored": int(total.item()),
                "images": len(image.get("image_token_starts", ())),
                "plan_active": bool(inputs),
                "finite": bool(math.isfinite(loss) and math.isfinite(pre_clip)),
                "grad_params": len(params),
                "zero_grad_params": zero_params,
                "vision_params": len(vision_params),
                "vision_zero_grad_params": vision_zero,
            }
            if stream is not None:
                stream.write(json.dumps(row) + "\n")
                stream.flush()
            if step % 10 == 0 or step == steps - 1:
                emit_line(f"[precision] role={role.name} step={step} loss={loss:.10f} "
                          f"norm={pre_clip:.10f} images={row['images']} "
                          f"vision_zero_grad={vision_zero}/{len(vision_params)}")

    finally:
        if stream is not None:
            stream.close()

    if rank == 0:
        manifest = {
            "role": role.name,
            "cards": role.cards,
            "encoder_cp_size": role.encoder_cp,
            "steps": steps,
            "seq_len": _SEQ_LEN,
            "local_len": local_length,
            "peak_lr": lr,
            "dtype": "float32",
            "optimizer": "AdamW(betas=(0.9,0.999), weight_decay=0.0)",
            "grad_clip": _CLIP,
            "deterministic": True,
            "init_seed": _INIT_SEED,
            "model_scope": "vision+text decoder+lm head (MTP off, grouped experts off)",
            "device": device_type,
            "commit": os.environ.get("PRECISION_COMMIT"),
            "torch": torch.__version__,
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def test_worker() -> None:
    """Train one precision role selected by the launcher environment."""
    _configure_determinism()
    name = os.environ["PRECISION_ROLE"].strip().upper()
    if name not in _ROLES:
        raise SystemExit(f"unknown precision role; role={name}; known={sorted(_ROLES)}")
    role = _ROLES[name]
    device_type = os.environ.get("PRECISION_DEVICE", "npu").strip().lower()
    if device_type not in ("npu", "cpu"):
        raise SystemExit(f"unsupported device; device={device_type}; known=['npu', 'cpu']")
    if device_type == "cpu" and role.cards != int(os.environ["WORLD_SIZE"]):
        raise SystemExit("CPU self-check only supports the card count declared by the role")
    _run(
        role=role,
        out_dir=Path(os.environ.get("PRECISION_DIR", "/data/runs/model_precision")),
        steps=int(os.environ.get("PRECISION_STEPS", "30")),
        lr=float(os.environ.get("PRECISION_LR", "1e-3")),
        device_type=device_type,
    )
