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
"""Run one independent Qwen4 Exp loss curve under torchrun on Ascend."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist
import transformers
from torch.distributed.checkpoint.state_dict import StateDictOptions
from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

from hyper_parallel.components.optim.mixed_precision_optimizer import (
    Float16OptimizerWithFloat16Params,
)
from hyper_parallel.core.fully_shard.state_dict_utils import (
    get_model_state_dict,
    set_model_state_dict,
)
from hyper_parallel.core.utils import clip_grad_norm_
from hyper_parallel.data.parallel.dataloader_parallel import DataLoaderParallelContext
from hyper_parallel.distributed.encoder_parallel import build_encoder_parallel_runtime
from hyper_parallel.distributed.encoder_parallel.transport import EncoderParallelBatchTransport
from hyper_parallel.distributed.mesh import DistributedSetup
from hyper_parallel.models.qwen4_exp.components.checkpoint import convert_gdn_state
from hyper_parallel.models.qwen4_exp.modeling_qwen4_exp import build_model
from hyper_parallel.models.qwen4_exp.qwen4_exp_spec import MODEL_SPEC
from hyper_parallel.trainer.config.parallelism import (
    normalize_distributed_setup_overrides,
)
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.runtime.distributed import (
    create_distributed_setup_from_config,
    initialize_distributed,
)
from hyper_parallel.trainer.runtime.random import enable_high_precision_for_bf16

MODEL_DIR = Path(__file__).resolve().parents[2]
RECIPE = MODEL_DIR / "recipe" / "qwen4_exp.yaml"
CONFIG = MODEL_DIR / "validation" / "config_precision.json"
TOPOLOGIES = {"hf": (1, 1, 1), "hp": (1, 1, 1), "fsdp": (4, 1, 1), "hybrid": (4, 2, 2),
              "vision_base": (8, 2, 2), "vision_parallel": (8, 2, 2)}


def _config():
    config = hf.Qwen4ExpConfig.from_json_file(str(CONFIG))
    config.text_config.dtype = config.vision_config.dtype = "float32"
    config._attn_implementation = "sdpa"
    config._experts_implementation = "eager"
    return config


def _prepare(path):
    torch.manual_seed(42)
    model = hf.Qwen4ExpForConditionalGeneration(_config()).float()
    for name, param in model.named_parameters():
        if not torch.isfinite(param).all() or (name.endswith("mlp.gate.weight") and not param.any()):
            raise ValueError(f"Invalid initial parameter {name}")
    with path.open("xb") as stream:
        torch.save(model.state_dict(), stream)
    count = sum(p.numel() for p in model.parameters())
    print("HF initialization", count, hashlib.sha256(path.read_bytes()).hexdigest())


def _batch(step):
    generator = torch.Generator().manual_seed(20261214 + step)
    ids = torch.randint(1, 4090, (4, 128), generator=generator)
    ids[:, :7] = torch.tensor([4095, 4092, 4090, 4090, 4090, 4090, 4093])
    labels = ids.clone()
    labels[:, :32] = -100
    return {
        "input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids),
        "mm_token_type_ids": ids.eq(4090).int(), "image_grid_thw": torch.tensor([[1, 4, 4]] * 4),
        "pixel_values": torch.randn(64, 1536, generator=generator),
    }


def _digest(batch):
    digest = hashlib.sha256()
    for key, value in sorted(batch.items()):
        digest.update(key.encode())
        digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def _coco_batch(data, step):
    rows = data["order"][step - 1]
    ids = data["input_ids"][rows]
    images = data["images"][data["indices"][rows]].float() / 127.5 - 1
    # Grid order is merge block, patch within block, then channel, frame, y, x.
    patches = images.reshape(4, 2, 2, 16, 2, 2, 16, 3).permute(0, 1, 4, 2, 5, 7, 3, 6)
    pixels = patches.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, 2, -1, -1).reshape(64, 1536)
    return {
        "input_ids": ids, "labels": data["labels"][rows], "attention_mask": ids.ne(0).long(),
        "mm_token_type_ids": ids.eq(4090).int(), "image_grid_thw": torch.tensor([[1, 4, 4]] * 4),
        "pixel_values": pixels,
    }


def _local_batch(batch, dp_size, dp_rank, get_batch=None):
    local = {key: value.chunk(dp_size)[dp_rank] for key, value in batch.items()}
    if dist.get_world_size() > 1:
        fingerprints = [None] * dist.get_world_size()
        dist.all_gather_object(fingerprints, (dp_rank, _digest(local)))
        expected = [(i, _digest({k: v.chunk(dp_size)[i] for k, v in batch.items()}))
                    for i in range(dp_size) for _ in range(dist.get_world_size() // dp_size)]
        if sorted(fingerprints) != expected:
            raise ValueError("DP coverage or CP replica identity mismatch")
    tokens = batch["labels"][:, 1:].ne(-100).sum().item()
    local_tokens = local["labels"][:, 1:].ne(-100).sum().item()
    if not local_tokens:
        raise ValueError("Empty local supervision")
    # Local CE is a mean. Compensate for averaging across equally replicated DP slices.
    weight = dp_size * local_tokens / tokens
    if get_batch is None:
        inputs = {key: value.to("npu") for key, value in local.items()}
    else:
        inputs, _ = get_batch(iter([local]))
    return inputs, _digest(batch), tokens, weight


def _build(case, state):
    world, cp, ep = TOPOLOGIES[case]
    if world != dist.get_world_size():
        raise ValueError(f"Expected {world} workers")
    recipe_path = RECIPE.with_name("train_encoder_parallel.yaml") if case == "vision_parallel" else RECIPE
    recipe = load_training_config(recipe_path, [
        f"--accelerator.cp_size={cp}", f"--accelerator.ep_size={ep}",
        f"--fsdp_config.dp_shard_size={world}", f"--fsdp_config.edp_shard_size={world // ep}",
        "--model.mtp_loss_weight=0.0",
    ])
    setup = create_distributed_setup_from_config(recipe) if world > 1 else DistributedSetup()
    normalize_distributed_setup_overrides(setup, recipe)
    if case == "hf":
        model = hf.Qwen4ExpForConditionalGeneration(_config()).to("npu")
    else:
        model = build_model(
            str(CONFIG),
            model_init_dtype="float32",
            distributed_setup=setup,
            attn_implementation="sdpa",
        )
        if world == 1:
            model.to("npu")
        config = _config().text_config
        grouped = convert_gdn_state(state, config)
        torch.testing.assert_close(convert_gdn_state(grouped, config, to_hf=True), state, atol=0, rtol=0)
        state = grouped
    options = StateDictOptions(full_state_dict=True, cpu_offload=True, strict=True)
    set_model_state_dict(model, state, options=options, assign=False)
    actual = get_model_state_dict(model, options=options)
    if dist.get_rank() == 0:
        torch.testing.assert_close(actual, state, atol=0, rtol=0)
        print(f"Verified {len(state)} state tensors, {type(model).__name__}, world={world} cp={cp} ep={ep}", flush=True)
    if world == 1:
        model.bfloat16()
    model.train()
    raw = recipe.optimizer.target.build(model=model).get_optimizer()
    optimizer = Float16OptimizerWithFloat16Params(raw, model)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.main_param.dtype != torch.float32:
                raise ValueError(f"Missing FP32 master {name}")
            if world == 1:
                param.main_param.copy_(state[name])
    mesh = setup.mesh_context
    get_batch = None
    if case in ("vision_base", "vision_parallel"):
        # Four replay samples, each replicated over a pair of decoder CP ranks.
        context = DataLoaderParallelContext(cp_rank=mesh.cp_rank, cp_world_size=mesh.cp_size)
        get_batch = recipe.dataloader.get_batch.build(mesh_context=mesh, dataloader_context=context, device="npu")
        runtime = build_encoder_parallel_runtime(
            config=recipe.accelerator.encoder_parallel, mesh_context=mesh, model=model,
            model_adapter_spec=MODEL_SPEC, execution_options={"micro_batch_size": 1},
        )
        if runtime is not None:
            get_batch.batch_transport = EncoderParallelBatchTransport(runtime=runtime)
    return model, optimizer, mesh, get_batch


def _head_shard(model):
    weight = model.lm_head.weight.main_param.detach()
    return weight.to_local() if hasattr(weight, "to_local") else weight


def _train(args, checkpoint):
    initialize_distributed("hccl")
    torch.manual_seed(42)
    enable_high_precision_for_bf16()
    model, optimizer, mesh, get_batch = _build(
        args.case, torch.load(checkpoint, map_location="cpu", weights_only=True),
    )
    weights_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    print("runtime", torch.__version__, transformers.__version__, torch.npu.get_device_name(), mesh.dp_rank, flush=True)
    output = args.output / f"{args.case}.jsonl"
    data = torch.load(args.coco, map_location="cpu", weights_only=True) if args.coco else None
    for step in range(1, args.steps + 1):
        batch = _coco_batch(data, step) if data is not None else _batch(step)
        inputs, identity, tokens, weight = _local_batch(batch, mesh.dp_size, mesh.dp_rank, get_batch)
        if any(group["lr"] != 1e-5 for group in optimizer.param_groups):
            raise ValueError("Expected constant AdamW LR of 1e-5 for every group")
        optimizer.zero_grad()
        if "pixel_values" in inputs:
            inputs["pixel_values"].requires_grad_()
        else:
            inputs["encoder_parallel_inputs"].patches.requires_grad_()
        loss = model(**inputs, use_cache=False).loss
        if loss.dtype != torch.float32:
            raise TypeError(f"Expected scalar FP32 loss, got {loss.dtype}")
        loss = loss * weight
        loss.backward()
        total = loss.detach().clone()
        dist.all_reduce(total)
        total /= dist.get_world_size()
        if dist.get_world_size() == 1:
            # Match the sharded policy: clip gradients in FP32 before AdamW.
            for param in model.parameters():
                if param.grad is not None:
                    param.main_grad = param.grad.float()
                    param.grad = None
        norm = clip_grad_norm_(model, 1.0, error_if_nonfinite=True)
        lr = optimizer.param_groups[0]["lr"]
        before = _head_shard(model).clone()
        optimizer.step()
        delta = (_head_shard(model) - before).square().sum()
        dist.all_reduce(delta)
        record = {"step": step, "loss": total.item(), "norm": float(norm), "lr": lr,
                  "tokens": tokens, "head_update": delta.sqrt().item(),
                  "batch_sha256": identity, "initial_sha256": weights_hash}
        if not all(math.isfinite(record[key]) for key in ("loss", "norm", "lr", "head_update")):
            raise ValueError(record)
        if dist.get_rank() == 0:
            with output.open("x" if step == 1 else "a") as stream:
                stream.write(json.dumps(record) + "\n")
            print("STEP", args.case, step, record["loss"], record["norm"], lr, flush=True)
    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    """Generate one common HF checkpoint or run a curve in a fresh output directory."""
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=["prepare", *TOPOLOGIES])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--coco", type=Path, help="Use the prepared COCO image-caption batches")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.case == "prepare":
        _prepare(args.checkpoint)
    else:
        _train(args, args.checkpoint)


if __name__ == "__main__":
    main()
