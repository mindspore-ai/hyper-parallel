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
"""500-step vision-module precision workers for the GLM-5.3 Encoder-CP PR.

Every role trains the same vision tower, on the same replay archive, for the
same number of steps, with the same optimizer and learning-rate curve. Only the
tower build and the execution topology differ:

===========  =====================  ================  ==================
role         tower                  attention          topology
===========  =====================  ================  ==================
``R1``/``R1b``  ``transformers``     native             one card
``R2``         HP wrapper           HF fallback        one card
``C1``/``C1b``  HP wrapper           segmented          Encoder-CP=2
===========  =====================  ================  ==================

The objective is a fixed-target regression on the connector output, so the run
never touches the text decoder, the LM head or the MTP layer. Under Encoder-CP
each rank owns half of an image's merged rows; the reported loss and gradient
norm are reduced across ranks so both roles produce one comparable scalar per
step.

Launcher: ``test_glm5_next_precision_500.py`` (never imports torch).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, NamedTuple

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401  pylint: disable=unused-import
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.utils import clip_grad_norm_
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextVisionAttention,
    Glm5NextVisionModel as HFGlm5NextVisionModel,
)

from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
from hyper_parallel.distributed.encoder_parallel.config import EncoderParallelConfig
from hyper_parallel.distributed.encoder_parallel.runtime import EncoderParallelRuntime
from hyper_parallel.models.glm5_next.components.encoder_parallel import (
    get_encoder_parallel_spec,
    replace_vision_attention,
)
from hyper_parallel.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel
from hyper_parallel.models.replacement import (
    ModuleReplacementSpec,
    apply_module_replacements,
    compile_module_replacements,
)
from tests.common.evidence import emit_line

_FORMAT = "glm5-vision-replay-v1"
_FIELDS = ("pixel_values", "image_grid_thw", "target", "source_index")
_INIT_SEED = 20261214
_CLIP = 1.0
_WARMUP = 1


class _Role(NamedTuple):
    """Static build and topology description of one precision run."""

    name: str
    tower: str
    fused: bool
    parallel: bool
    cards: int


_ROLES = {
    "R1": _Role(name="R1", tower="hf", fused=False, parallel=False, cards=1),
    "R1B": _Role(name="R1b", tower="hf", fused=False, parallel=False, cards=1),
    "R2": _Role(name="R2", tower="hp", fused=True, parallel=False, cards=1),
    "C1": _Role(name="C1", tower="hp", fused=True, parallel=True, cards=2),
    "C1B": _Role(name="C1b", tower="hp", fused=True, parallel=True, cards=2),
}


class _Shell(nn.Module):
    """Expose ``model.visual`` so the runtime binding finds the tower."""

    def __init__(self, visual: nn.Module) -> None:
        """Wrap one vision tower under the ``model.visual`` path."""
        super().__init__()
        self.model = nn.Module()
        self.model.visual = visual


def _configure_determinism() -> None:
    """Enable every deterministic switch the acceptance rule names."""
    os.environ.setdefault("HCCL_DETERMINISTIC", "true")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _vision_config(path: str) -> Glm5NextVisionConfig:
    """Load the vision section of an HF config JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return Glm5NextVisionConfig(**payload.get("vision_config", payload))


def _load_archive(path: str) -> tuple[dict[str, str], list[dict[str, torch.Tensor]]]:
    """Read the replay archive and its metadata."""
    with safe_open(path, framework="pt") as handle:
        metadata = {str(key): str(value) for key, value in (handle.metadata() or {}).items()}
    tensors = load_file(path)
    count = int(metadata.get("records", "0"))
    if count < 1:
        raise SystemExit(f"replay archive declares no records; path={path}; metadata={metadata}")
    records = [{name: tensors[f"{index}/{name}"] for name in _FIELDS if f"{index}/{name}" in tensors}
               for index in range(count)]
    return metadata, records


def _validate_archive(metadata: dict[str, str], records: list[dict[str, torch.Tensor]],
                      config: Glm5NextVisionConfig) -> None:
    """Reject an archive whose geometry does not match the tower under test."""
    if metadata.get("format") != _FORMAT:
        raise SystemExit(f"unexpected archive format; actual={metadata.get('format')}; expected={_FORMAT}")
    if int(metadata.get("merge_size", "-1")) != int(config.spatial_merge_size):
        raise SystemExit(
            f"merge size mismatch; archive={metadata.get('merge_size')}; config={config.spatial_merge_size}"
        )
    if int(metadata.get("out_hidden_size", "-1")) != int(config.out_hidden_size):
        raise SystemExit(
            f"connector width mismatch; archive={metadata.get('out_hidden_size')}; config={config.out_hidden_size}"
        )
    width = int(config.in_channels) * int(config.temporal_patch_size) * int(config.patch_size) ** 2
    expected_grid = tuple(int(value) for value in records[0]["image_grid_thw"].reshape(-1))
    for index, record in enumerate(records):
        if int(record["pixel_values"].shape[1]) != width:
            raise SystemExit(
                f"patch width mismatch; record={index}; actual={record['pixel_values'].shape[1]}; expected={width}"
            )
        grid = tuple(int(value) for value in record["image_grid_thw"].reshape(-1))
        if len(grid) != 3 or grid[0] != 1:
            raise SystemExit(f"archive must hold single images with t=1; record={index}; grid={grid}")
        if grid != expected_grid:
            raise SystemExit(f"archive grid is not uniform; record={index}; grid={grid}; expected={expected_grid}")
    patches = expected_grid[0] * expected_grid[1] * expected_grid[2]
    if patches != int(records[0]["pixel_values"].shape[0]):
        raise SystemExit(
            "record 0 patch rows do not match its grid; "
            f"rows={records[0]['pixel_values'].shape[0]}; grid={expected_grid}; patches={patches}"
        )


def _unique(*groups: Iterable[nn.Parameter]) -> list[nn.Parameter]:
    """Collect parameters once, preserving order."""
    seen: set[int] = set()
    params: list[nn.Parameter] = []
    for group in groups:
        for param in group:
            if id(param) not in seen:
                seen.add(id(param))
                params.append(param)
    return params


def _sync_init(visual: nn.Module, head: nn.Linear, path: Path, *, write: bool) -> None:
    """Materialise or load the bit-identical starting point shared by every run."""
    if write or not path.exists():
        state = {"head.weight": head.weight.detach().cpu(), "head.bias": head.bias.detach().cpu()}
        for name, value in visual.state_dict().items():
            state[f"visual.{name}"] = value.detach().cpu().clone()
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(state, str(path))
        return
    state = load_file(str(path))
    visual.load_state_dict(
        {name[len("visual."):]: value for name, value in state.items() if name.startswith("visual.")},
        strict=True,
    )
    head.load_state_dict({"weight": state["head.weight"], "bias": state["head.bias"]}, strict=True)


def _build(config: Glm5NextVisionConfig, role: _Role, weights: Path) -> tuple[_Shell, nn.Linear]:
    """Build the role's tower, synchronise its weights, then install the fused attention."""
    torch.manual_seed(_INIT_SEED)
    factory = HFGlm5NextVisionModel if role.tower == "hf" else Glm5NextVisionModel
    visual = factory._from_config(config)  # pylint: disable=protected-access
    head = nn.Linear(int(config.out_hidden_size), int(config.out_hidden_size))
    _sync_init(visual, head, weights, write=role.name == "R1")
    shell = _Shell(visual)
    if role.fused:
        rule = ModuleReplacementSpec(
            match=("model.visual.blocks.*.attn",),
            factory=replace_vision_attention,
            module_type=Glm5NextVisionAttention,
        )
        apply_module_replacements(shell, compile_module_replacements(shell, (rule,)), weights_mapping=[])
    return shell, head


def _setup_dist(cards: int) -> tuple[int, int, Any]:
    """Initialise one process group and the Encoder-CP mesh."""
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != cards:
        raise SystemExit(f"role needs {cards} cards; world_size={world}")
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl")
    if cards == 1:
        return rank, world, None
    mesh = init_device_mesh("npu", (1, cards, 1), mesh_dim_names=("dp", "cp", "tp"),
                            rank_list=tuple(range(world)), init_backend=True)
    context = SimpleNamespace(device_mesh=mesh, cp_size=cards, tp_size=1, cp_rank=rank,
                              tp_rank=0, pp_size=1, sequence_parallel=False, loss_parallel=False)
    return rank, world, context


def _file_sha256(path: str) -> str:
    """Hash the replay archive in bounded chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _single_card_loss(shell: _Shell, head: nn.Linear, record: dict[str, torch.Tensor],
                      dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """One image through the native tower forward."""
    pixels = record["pixel_values"].to(device=device, dtype=dtype)
    grid = record["image_grid_thw"].to(device=device)
    target = record["target"].to(device=device, dtype=torch.float32)
    features = shell.model.visual(pixels, grid).pooler_output
    if features.shape != target.shape:
        raise RuntimeError(
            f"connector rows mismatch; actual={tuple(features.shape)}; target={tuple(target.shape)}"
        )
    return ((head(features).float() - target) ** 2).sum()


def _parallel_loss(runtime: EncoderParallelRuntime, head: nn.Linear, record: dict[str, torch.Tensor],
                   dtype: torch.dtype, device: torch.device, local_tokens: int,
                   cp_rank: int) -> torch.Tensor:
    """One image through the Encoder-CP path, scored on this rank's merged rows."""
    batch = {
        "input_ids": torch.zeros(1, local_tokens, dtype=torch.long, device=device),
        "pixel_values": record["pixel_values"].to(device=device, dtype=dtype),
        "image_grid_thw": record["image_grid_thw"].to(device=device),
        "image_token_starts": torch.zeros(1, dtype=torch.long, device=device),
    }
    plan = runtime.finalize_plan(*runtime.preflight_batch(batch))
    records, anchor = plan.encode_and_route(batch)
    if anchor is None:
        raise RuntimeError("encoder plan returned no gradient anchor")
    total = anchor.sum() * 0.0
    target = record["target"].to(device=device, dtype=torch.float32)
    token_start, token_stop = cp_rank * local_tokens, (cp_rank + 1) * local_tokens
    for item, feature in records:
        start, stop = Glm5NextVisionModel.feature_interval(item, token_start, token_stop)
        # Routing hands over the image's complete merged rows; each rank scores
        # only the slice its decoder tokens own, or the image is counted twice.
        if stop > feature.shape[0]:
            raise RuntimeError(
                "routed record is shorter than the planned token interval; "
                f"item_id={item.item_id}; rows={feature.shape[0]}; interval=[{start},{stop})"
            )
        if stop > start:
            total = total + ((head(feature[start:stop]).float() - target[start:stop]) ** 2).sum()
    return total


def _reduce_gradients(params: list[nn.Parameter], world: int) -> None:
    """Sum the partial gradients each rank accumulated for its own image rows."""
    if world == 1:
        return
    for param in params:
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)


def _group_params(shell: _Shell, head: nn.Linear) -> dict[str, list[nn.Parameter]]:
    """Split trainable parameters so a norm divergence can be attributed."""
    tower, connector = [], []
    # ``post_layernorm`` sits on the same gradient path as ``downsample`` and
    # ``merger``: the CP exchange hands its rows back, so it belongs to the
    # connector group, not the tower.
    for name, param in shell.named_parameters():
        if name.startswith(("visual.downsample.", "visual.merger.", "visual.post_layernorm.")):
            connector.append(param)
        else:
            tower.append(param)
    return {"tower": tower, "connector": connector, "head": list(head.parameters())}


def _group_norm(params: Iterable[nn.Parameter]) -> float:
    """Pre-clip L2 norm of one parameter group's reduced gradients."""
    total = None
    for param in params:
        if param.grad is None:
            continue
        contribution = param.grad.detach().float().pow(2).sum()
        total = contribution if total is None else total + contribution
    return float(total.sqrt()) if total is not None else 0.0


def _update_digest(digest: Any, record: dict[str, torch.Tensor]) -> None:
    """Fold one record's inputs into the step input hash."""
    for name in ("pixel_values", "image_grid_thw", "target"):
        tensor = record[name].detach().cpu().contiguous()
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())


def _schedule(step: int, total: int, peak: float) -> float:
    """Warm up for one step, then cosine decay to zero."""
    if step < _WARMUP:
        return peak * (step + 1) / _WARMUP
    progress = (step - _WARMUP) / max(total - _WARMUP, 1)
    return peak * 0.5 * (1.0 + math.cos(math.pi * progress))


def _run(role: _Role, config_path: str, data_path: str, out_dir: Path, steps: int, gbs: int,
         lr: float, dtype: torch.dtype) -> None:
    """Train one role and stream its per-step metrics."""
    rank, world, context = _setup_dist(role.cards)
    role_name = role.name
    config = _vision_config(config_path)
    metadata, records = _load_archive(data_path)
    _validate_archive(metadata, records, config)
    rows_per_image = int(records[0]["target"].shape[0])
    if role.parallel and rows_per_image % role.cards:
        raise SystemExit(
            f"image merged rows {rows_per_image} must divide by encoder_cp_size {role.cards}; "
            "build the archive with a grid that yields a divisible connector width"
        )
    local_tokens = rows_per_image // role.cards
    total_rows = gbs * rows_per_image

    device = torch.device("npu", int(os.environ.get("LOCAL_RANK", rank)))
    torch.npu.manual_seed_all(_INIT_SEED)
    shell, head = _build(config, role, out_dir / "weights" / "init.safetensors")
    shell.to(device).train()
    head.to(device).train()
    groups = _group_params(shell, head)
    params = _unique(shell.parameters(), head.parameters())
    runtime = None
    if role.parallel:
        runtime = EncoderParallelRuntime(
            config=EncoderParallelConfig(enabled=True, encoder_cp_size=role.cards),
            mesh_context=context, model=shell, spec=get_encoder_parallel_spec(),
            execution_options={"micro_batch_size": 1, "compile_enabled": False, "validate_placement": False},
        )
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), weight_decay=0.01)

    run_dir = out_dir / "runs" / role_name
    run_dir.mkdir(parents=True, exist_ok=True)
    stream = (run_dir / "metrics.jsonl").open("w", encoding="utf-8") if rank == 0 else None
    emit_line(f"[precision] role={role_name} rank={rank} world={world} tower={role.tower} "
              f"fused={role.fused} records={len(records)} rows_per_image={rows_per_image} steps={steps}")
    try:
        for step in range(steps):
            # A trial must use the same schedule prefix as the formal run.
            current_lr = _schedule(step, max(steps, 500), lr)
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            step_sum = torch.zeros((), device=device)
            digest = hashlib.sha256()
            for micro in range(gbs):
                record = records[(step * gbs + micro) % len(records)]
                _update_digest(digest, record)
                if runtime is None:
                    local = _single_card_loss(shell, head, record, dtype, device)
                else:
                    local = _parallel_loss(runtime, head, record, dtype, device, local_tokens, rank)
                step_sum = step_sum + local.detach()
                (local / total_rows).backward()
            _reduce_gradients(params, world)
            pre_clip = float(clip_grad_norm_(params, max_norm=_CLIP, error_if_nonfinite=False))
            # Read the group norms while the reduced gradients still exist:
            # ``optimizer.zero_grad`` below clears them, and reading after it
            # silently reported every group as 0.0.
            group_norm = {name: _group_norm(group) for name, group in groups.items()}
            if world > 1:
                dist.all_reduce(step_sum, op=dist.ReduceOp.SUM)
            loss = float(step_sum / total_rows)
            zero_params = sum(1 for param in params if param.grad is None or not bool(param.grad.any()))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            row = {
                "step": step,
                "loss": loss,
                "pre_clip_global_norm": pre_clip,
                "lr": current_lr,
                "input_hash": digest.hexdigest(),
                "finite": bool(math.isfinite(loss) and math.isfinite(pre_clip)),
                "grad_params": len(params),
                "zero_grad_params": zero_params,
                "grad_norm_tower": group_norm["tower"],
                "grad_norm_connector": group_norm["connector"],
                "grad_norm_head": group_norm["head"],
            }
            if stream is not None:
                stream.write(json.dumps(row) + "\n")
                if step % 10 == 0 or step == steps - 1:
                    stream.flush()
            if step % 50 == 0 or step == steps - 1:
                emit_line(f"[precision] role={role_name} step={step} loss={loss:.8f} "
                          f"norm={pre_clip:.8f} zero_grad_params={zero_params}")
    finally:
        if stream is not None:
            stream.close()

    if rank == 0:
        manifest = {
            "role": role_name,
            "tower": role.tower,
            "fused_attention": role.fused,
            "parallel": role.parallel,
            "cards": role.cards,
            "steps": steps,
            "global_batch_size": gbs,
            "peak_lr": lr,
            "dtype": str(dtype).replace("torch.", ""),
            "optimizer": "AdamW(betas=(0.9,0.999), weight_decay=0.01)",
            "grad_clip": _CLIP,
            "deterministic": True,
            "data": data_path,
            "data_sha256": _file_sha256(data_path),
            "data_metadata": metadata,
            "config": config_path,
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
    dtype_name = os.environ.get("PRECISION_DTYPE", "fp32").strip().lower()
    if dtype_name not in ("fp32", "bf16"):
        raise SystemExit(f"unsupported dtype; dtype={dtype_name}; known=['fp32', 'bf16']")
    _run(
        role=role,
        config_path=os.environ["PRECISION_CONFIG"],
        data_path=os.environ["PRECISION_DATA"],
        out_dir=Path(os.environ.get("PRECISION_DIR", "/data/runs/precision_500")),
        steps=int(os.environ.get("PRECISION_STEPS", "40")),
        gbs=int(os.environ.get("PRECISION_GBS", "4")),
        lr=float(os.environ.get("PRECISION_LR", "1e-5")),
        dtype=torch.float32 if dtype_name == "fp32" else torch.bfloat16,
    )
