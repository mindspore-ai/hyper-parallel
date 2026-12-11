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
"""Diagnostic replay through the original DDP Trainer or HyperParallel DiTTrainer.

This is a model-only common warm start, with fresh optimizer state. It compares
training on cached real-media preprocessing, not tokenizer/data-loader parity.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
import yaml


def cpu_tree(value: Any) -> Any:
    """Keep preprocessed tensors and plain metadata portable across both environments."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return None


def to_device(value: Any, device: torch.device) -> Any:
    """Move a replay record without changing its numerical dtype."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_device(item, device) for item in value)
    return value


def digest(value: Any) -> str:
    """Hash every CPU tensor byte, its shape/dtype, and plain metadata."""
    result = hashlib.sha256()

    def update(item):
        if isinstance(item, torch.Tensor):
            result.update(str((tuple(item.shape), item.dtype)).encode())
            result.update(item.contiguous().view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                result.update(str(key).encode())
                update(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                update(child)
        else:
            result.update(repr(item).encode())
    update(value)
    return result.hexdigest()


def seed_step(seed: int) -> None:
    """Reset all independent RNGs immediately before the native model forward."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)


def strict_determinism() -> None:
    """Fail if a required kernel cannot honor deterministic execution."""
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.npu.matmul.allow_hf32 = False
    if os.environ.get("HCCL_DETERMINISTIC") != "true":
        raise ValueError("HCCL_DETERMINISTIC=true must be set before communicator construction")


@contextmanager
def no_weight_initialization():
    """Skip throwaway random fills; every parameter is subsequently loaded strictly."""
    try:
        from transformers.initialization import no_init_weights
    except ImportError:
        from transformers.modeling_utils import no_init_weights
    with no_init_weights():
        yield


def load_common(model: torch.nn.Module, args: argparse.Namespace, rank: int) -> None:
    """Stream every native FQN from one common checkpoint; no missing key is allowed."""
    state = model.state_dict(keep_vars=True)
    probes = {}
    with safe_open(str(args.assets / "common.safetensors"), framework="pt", device="cpu") as handle:
        if set(state) != set(handle.keys()):
            raise ValueError(f"Checkpoint FQN mismatch: missing={set(state)-set(handle.keys())}, extra={set(handle.keys())-set(state)}")
        with torch.no_grad():
            for name, target in state.items():
                source = handle.get_tensor(name)
                if source.shape != target.shape:
                    raise ValueError(f"Shape mismatch for {name}")
                target.copy_(source)
                if name in (
                    "pipe.dit.blocks.0.self_attn.q.base_layer.weight",
                    "pipe.dit.blocks.0.self_attn.q.lora_A.default.weight",
                    "pipe.dit.blocks.0.self_attn.q.lora_B.default.weight",
                    "pipe.action_transformer.blocks.0.self_attn.q.weight",
                ):
                    probes[name] = digest(target.detach().to(torch.bfloat16).cpu())
    model.pipe.init_action_from_dit = True
    model.pipe.init_cross_attn_q_from_dit = True
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if len(trainable) != 840 or any(parameter.dtype != torch.float32 for _, parameter in trainable):
        raise ValueError("Comparison requires the original 840 FP32 LoRA A/B master tensors")
    record = {"rank": rank, "common_checkpoint": json.loads((args.assets / "common.json").read_text()),
              "loaded_keys": len(state), "trainable_numel": sum(p.numel() for _, p in trainable),
              "trainable_dtype": "float32", "forward_dtype": "bfloat16", "probes": probes,
              "HCCL_DETERMINISTIC": os.environ["HCCL_DETERMINISTIC"],
              "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")}
    (args.output / f"initial-rank{rank}.json").write_text(json.dumps(record, indent=2))


class Replay:
    """Own one rank's real preprocessed batch with separately seeded per-step noise."""

    def __init__(self, args: argparse.Namespace, rank: int):
        self.args, self.rank = args, rank
        self.template = torch.load(args.assets / f"inputs-rank{rank}.pt", map_location="cpu", weights_only=True)
        self.pending = {}

    def inputs(self, step: int, device: torch.device) -> dict:
        batch = dict(self.template)
        batch["noise"] = torch.randn(batch["noise"].shape, dtype=torch.float32,
                                     generator=torch.Generator().manual_seed(800000 + step * 4 + self.rank)).to(batch["noise"].dtype)
        seed = 900000 + step * 4 + self.rank
        self.pending = {"step": step + 1, "rank": self.rank, "input_sha256": digest(batch), "rng_seed": seed}
        result = to_device(batch, device)
        seed_step(seed)
        return result

    def record(self, loss: float, grad_norm: float, lr: float) -> None:
        row = {**self.pending, "loss_local": loss, "grad_norm_pre_clip": grad_norm, "lr": lr,
               "deterministic": torch.are_deterministic_algorithms_enabled(),
               "warn_only": torch.is_deterministic_algorithms_warn_only_enabled()}
        if not np.isfinite([loss, grad_norm, lr]).all():
            raise ValueError(f"Nonfinite comparison metric: {row}")
        with (self.args.output / f"metrics-rank{self.rank}.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")


def reference(args: argparse.Namespace) -> None:
    """Run the original Trainer, retaining its DDP and optimizer implementation."""
    import torch_npu  # noqa: F401 - registers the device runtime
    from torch_npu.contrib import transfer_to_npu  # noqa: F401 - original CUDA-to-NPU compatibility
    from wall_wm.trainer.adapters.vga_model_adapter import VGAAdapter
    from wall_wm.trainer.fsdp_trainer.fsdp_trainer import FSDPTrainer
    from wall_wm.trainer.fsdp_trainer.train_fsdp import main as upstream_main
    rank = int(os.environ["RANK"])
    create_model = VGAAdapter.create_model
    clip = FSDPTrainer.clip_grad_norm
    replay = None

    def create(adapter, processor, tokenizer_mixin, model_config):
        model_config.init_action_from_dit = False
        model_config.init_cross_attn_q_from_dit = False
        with no_weight_initialization():
            model = create_model(adapter, processor, tokenizer_mixin, model_config)
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.float()
        load_common(model, args, rank)
        return model

    def forward(adapter, model, batch, **kwargs):
        nonlocal replay
        strict_determinism()
        if replay is None:
            core = model.module if hasattr(model, "module") else model
            seed_step(700000 + rank)
            with torch.no_grad():
                prepared = cpu_tree(core.forward_preprocess(batch))
            torch.save(prepared, args.assets / f"inputs-rank{rank}.pt")
            replay = Replay(args, rank)
        step = kwargs.get("global_step", 0)
        output = model(inputs=replay.inputs(step, torch.device("npu", rank)), batch_idx=step)
        replay.pending["loss_local"] = float(output["total_loss"].detach().cpu())
        return output

    def clip_and_record(trainer, max_norm):
        value = clip(trainer, max_norm)
        replay.record(replay.pending["loss_local"], float(value), trainer.optimizer.param_groups[0]["lr"])
        return value

    VGAAdapter.create_model = create
    VGAAdapter.forward = forward
    FSDPTrainer.clip_grad_norm = clip_and_record
    # Keep diagnostic I/O limited to structured evidence; production save hooks are unchanged.
    FSDPTrainer.save_checkpoint = lambda *a, **k: None
    sys.argv = [sys.argv[0], "--config", str(args.config)]
    upstream_main()


def hyper(args: argparse.Namespace) -> None:
    """Run the real HyperParallel model builder, FSDP, DiTTrainer and AdamW."""
    from hyper_parallel.models.wall_wm.adapter.provider import WallWMModelProvider
    from hyper_parallel.models.wall_wm.configuration_wall_wm import WallWMConfig
    from hyper_parallel.trainer.config.resolver import resolve_config
    from hyper_parallel.trainer.dit_trainer import DiTTrainer
    rank = int(os.environ["RANK"])
    replay = Replay(args, rank)
    build = WallWMModelProvider.build_from_config
    step_method = DiTTrainer.train_step

    def build_common(config, **kwargs):
        settings = dict(config)
        path = settings.pop("train_config_path")
        cfg = WallWMConfig.from_training_config(path, **settings)
        cfg.model_kwargs.update(init_action_from_dit=False, init_cross_attn_q_from_dit=False)
        with no_weight_initialization():
            model = build(cfg, **kwargs)
        load_common(model, args, rank)
        return model

    def prepare(batch, *, global_step):
        del batch
        strict_determinism()
        return {"inputs": replay.inputs(global_step, torch.device("npu", rank)), "global_step": global_step}

    def measured_step(trainer, data_iterator):
        result = step_method(trainer, data_iterator)
        replay.record(result["loss"], result["grad_norm"], trainer.base.optimizer.param_groups[0]["lr"])
        return result

    WallWMModelProvider.build_from_config = staticmethod(build_common)
    WallWMModelProvider.prepare_training_inputs = staticmethod(prepare)
    DiTTrainer.train_step = measured_step
    settings = yaml.safe_load(args.config.read_text())
    DiTTrainer(resolve_config(settings)).train()


def main() -> None:
    """Select one independently installed framework environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("reference", "hyper"), required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if os.environ.get("HCCL_DETERMINISTIC") != "true":
        parser.error("export HCCL_DETERMINISTIC=true before torchrun")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    reference(args) if args.engine == "reference" else hyper(args)


if __name__ == "__main__":
    main()
