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
"""Run or inspect the A5 PanGu VL BF16 recipes."""

import argparse
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

from hyper_parallel.components.modules.runtime import close_module_runtimes
from hyper_parallel.components.ops import ops
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext, ParallelTopologySpec, resolve_parallel_layout
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.models.pangu_vl.configuration_pangu_vl import PanguVLConfig
from hyper_parallel.models.pangu_vl.modeling_pangu_vl import PanguVLForConditionalGeneration
from hyper_parallel.models.pangu_vl.recipe.parallel import local
from hyper_parallel.models.pangu_vl.recipe.validate import build, sample


@dataclass(frozen=True)
class A5Recipe:
    """Model and parallel degrees for a one-sample-per-CP-group run."""

    world_size: int
    num_hidden_layers: int
    num_experts: int
    top_k: int
    cp_size: int
    ep_size: int
    vp_size: int
    dp_shard_size: int
    edp_shard_size: int
    vdp_shard_size: int
    recompute_blocks: bool
    use_sink_fa: bool
    loss_chunk_size: int
    steps: int
    learning_rate: float
    seed: int

    def __post_init__(self) -> None:
        if self.num_hidden_layers not in (10, 41):
            raise ValueError("Only the 10-layer subset and original 41-layer layout are supported")
        if self.ep_size < 1 or self.num_experts != 8 * self.ep_size:
            raise ValueError("Require eight local experts per MoE layer before FSDP")
        if self.edp_shard_size < 1 or (self.num_experts // self.ep_size) % self.edp_shard_size:
            raise ValueError("Expert FSDP must evenly divide the local experts")
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("Invalid top_k")
        if self.cp_size < 1 or 16384 % self.cp_size or min(self.loss_chunk_size, self.steps, self.learning_rate) <= 0:
            raise ValueError("Invalid CP degree, loss chunk size, steps or learning rate")

    @property
    def stored_experts(self) -> int:
        """Number of expert weight slices resident per rank outside forward/backward."""
        return self.num_experts // (self.ep_size * self.edp_shard_size)

    def model_config(self) -> PanguVLConfig:
        """Retain the layer roles, attention windows and Engram tables of the selected depth."""
        config = PanguVLConfig.ten_layers() if self.num_hidden_layers == 10 else PanguVLConfig()
        config.num_experts = self.num_experts
        config.top_k = self.top_k
        config.recompute_blocks = self.recompute_blocks
        config.use_sink_fa = self.use_sink_fa
        config.query_chunk_size = 128
        return config

    def setup(self) -> DistributedSetup:
        """Use the same layout validation and mesh shapes for preflight and real runs."""
        spec = ParallelTopologySpec(
            tp_size=1, pp_size=1, cp_size=self.cp_size, ep_size=self.ep_size, vp_size=self.vp_size,
            dp_shard_size=self.dp_shard_size, edp_shard_size=self.edp_shard_size,
            vdp_shard_size=self.vdp_shard_size, sequence_parallel=False, loss_parallel=False,
        )
        mesh = MeshContext.from_layout(resolve_parallel_layout(spec, self.world_size))
        if dist.is_initialized():
            mesh.build_meshs("npu", self.world_size)
        strategy = FSDP2Config(
            dp_shard_size=self.dp_shard_size, edp_shard_size=self.edp_shard_size,
            vdp_shard_size=self.vdp_shard_size, forward_prefetch_depth=0, backward_prefetch_depth=0,
            wrapper_class=["DecoderBlock", "Embedding", "VisionBlock"],
        )
        return DistributedSetup(mesh_context=mesh, strategy_config=strategy)


def _preflight(recipe, config):
    mesh = recipe.setup().mesh_context
    with torch.device("meta"):
        model = PanguVLForConditionalGeneration(config)
    experts = sum(p.numel() for b in model.layers if b.routed for p in b.mlp.experts.parameters())
    tables = sum(b.memory.embed.weight.numel() for b in model.layers if b.memory is not None)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Replicated expert groups each store a full set of routed experts.
    per_rank = ((total - experts - tables) / recipe.dp_shard_size
                + experts / (recipe.ep_size * recipe.edp_shard_size)
                + tables / (recipe.vp_size * recipe.vdp_shard_size))
    replicas = recipe.world_size // (mesh.ep_size * recipe.edp_shard_size)
    print(f"layers={len(model.layers)} trainable={total} dp={mesh.dp_size} cp={mesh.cp_size} "
          f"ep={mesh.ep_size} expert_replicas={replicas} vp={mesh.vp_size} "
          f"fsdp={recipe.dp_shard_size} expert_fsdp={recipe.edp_shard_size} table_fsdp={recipe.vdp_shard_size} "
          f"stored_experts={recipe.stored_experts} local_experts={config.num_experts // mesh.ep_size} "
          f"top_k={config.top_k}")
    print(f"BF16 parameters + gradients + two AdamW moments: {per_rank * 8 / 2**30:.2f} GiB/rank "
          "(ideal storage, including vision, excluding activations, padding and communication)")


def _batch(config, sample_id, multimodal, device):
    length = config.max_position_embeddings
    ids = (torch.arange(length, device=device)[None] + sample_id * 7919) % (config.vocab_size - 1) + 1
    if not multimodal:
        return {"input_ids": ids, "labels": ids}
    batch = sample(config, length)
    batch.pop("segment_starts")
    batch["position_ids"][:, length // 2:] += length // 2
    batch = {k: v.to(device) for k, v in batch.items()}
    batch.update(input_ids=ids, labels=ids.masked_fill(batch["visual_mask"], -100))
    return batch


def _train(model, recipe, steps, multimodal):
    for block in model.layers:
        if block.routed and local(block.mlp.experts.down_proj).shape != (recipe.stored_experts, 3584, 1792):
            raise RuntimeError("Unexpected local expert shard")
    # Bound AdamW temporaries even for the full Engram table on eight devices.
    params = [p for name, p in model.named_parameters()
              if p.requires_grad and (multimodal or not name.startswith("visual."))]
    chunk = 2**26
    shards = [part for p in params for part in local(p).detach().view(-1).split(chunk)]
    optimizer = torch.optim.AdamW(shards, lr=recipe.learning_rate, foreach=False)
    rank = dist.get_rank()
    dp = recipe.world_size // recipe.cp_size
    torch.npu.reset_peak_memory_stats()
    for step in range(steps):
        batch = _batch(model.config, step * dp + rank // recipe.cp_size, multimodal, "npu")
        dist.barrier()
        torch.npu.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        result = model(**batch, loss_chunk_size=recipe.loss_chunk_size)
        result.loss.backward()
        grads = (part for p in params for part in local(p.grad).detach().reshape(-1).split(chunk))
        for shard, grad in zip(shards, grads, strict=True):
            shard.grad = grad
        optimizer.step()
        model.update_router_bias()
        torch.npu.synchronize()
        stats = torch.tensor([time.perf_counter() - start, torch.npu.max_memory_allocated() / 2**30], device="npu")
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        loss = (result.loss - result.aux_loss).detach().float()
        dist.all_reduce(loss)
        value = loss.item() / recipe.world_size
        if not math.isfinite(value):
            raise RuntimeError("Non-finite training loss")
        if rank == 0:
            print(f"step={step + 1} ce={value:.7f} seconds={stats[0].item():.4f} peak_GiB={stats[1].item():.2f}")


def main() -> None:
    """Load a YAML recipe and run synthetic training or offline capacity checks."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--multimodal", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    recipe = A5Recipe(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    config = recipe.model_config()
    if args.preflight:
        _preflight(recipe, config)
        return
    if int(os.environ.get("WORLD_SIZE", 1)) != recipe.world_size:
        parser.error(f"Use torchrun with {recipe.world_size} processes")
    if args.steps is not None and args.steps < 1:
        parser.error("Step count must be positive")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        torch.manual_seed(recipe.seed)
        ops.set_backends({"sinkhorn": "native"})
        model = build(config, "bf16", distributed_setup=recipe.setup())
        try:
            _train(model, recipe, args.steps or recipe.steps, args.multimodal)
        finally:
            close_module_runtimes(model)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
