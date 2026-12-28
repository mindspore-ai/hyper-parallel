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
"""Exercise PanGu VL with the HyperParallel distributed model builder on Ascend."""

import argparse
import math
import os
import socket
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist

from hyper_parallel.components.modules.runtime import close_module_runtimes
from hyper_parallel.components.ops import ops
from hyper_parallel.distributed.mesh import DistributedSetup, MeshContext
from hyper_parallel.models.build_options import FSDP2Config
from hyper_parallel.models.pangu_vl.configuration_pangu_vl import PanguVLConfig
from hyper_parallel.models.pangu_vl.recipe.validate import build, sample


def local(tensor):
    """Inspect the physical storage of a sharded parameter."""
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


@torch.no_grad()
def average_gradients(model, mesh) -> None:
    """Reduce replicas once. EP dispatch backward already sums over the expert group."""
    experts = {id(p) for layer in model.layers if layer.routed for p in layer.mlp.experts.parameters()}
    world = dist.get_world_size()
    for p in model.parameters():
        if not p.requires_grad:
            continue
        grad = local(p.grad)
        if id(p) not in experts or mesh.ep_size == 1:
            dist.all_reduce(grad)
        elif mesh.ep_size < world:
            dist.all_reduce(grad, group=mesh.fsdp_moe_mesh["edp_replicate"].get_group())
        grad.div_(world)


def benchmark(model, batch):
    """Warm up once, then measure synchronized forward/backward without an update."""
    for index in range(3):
        model.zero_grad(set_to_none=True)
        dist.barrier()
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start = time.perf_counter()
        output = model(**batch)
        output.loss.backward()
        torch.npu.synchronize()
        elapsed = time.perf_counter() - start
        if index:
            print(f"rank={dist.get_rank()} {type(model.layers[1].mlp.experts).__name__} "
                  f"ms={1000 * elapsed:.2f} peak_MiB={torch.npu.max_memory_allocated() / 2**20:.1f}")
        values = (output.logits, model.layers[1].mlp.experts.down_proj.grad, model.layers[1].mlp.router.weight.grad)
        tensors = [local(value).detach().float().cpu() for value in values]
        del output
    model.zero_grad(set_to_none=True)
    for block in model.layers:
        if block.routed:
            block.mlp.counts.zero_()
    return tensors


def compare_mega(config, setup, batch, recipe):
    """Compare two EP paths with identical local parameters and routes."""
    config.megakernel = False
    baseline = build(config, recipe, distributed_setup=setup)
    state = {key: local(value).detach().cpu() for key, value in baseline.state_dict().items()}
    expected = benchmark(baseline, batch)
    close_module_runtimes(baseline)
    del baseline
    torch.npu.empty_cache()
    config.megakernel = True
    model = build(config, recipe, distributed_setup=setup)
    for key, value in model.state_dict().items():
        local(value).copy_(state[key])
    actual = benchmark(model, batch)
    for name, left, right in zip(("logits", "expert_grad", "router_grad"), actual, expected):
        cosine = torch.nn.functional.cosine_similarity(left.flatten(), right.flatten(), dim=0, eps=1e-20)
        print(f"{name} cosine={cosine.item():.7f} max_delta={(left - right).abs().max().item():.8g}")
        if not cosine > 0.99:
            raise RuntimeError(f"MegaMoE mismatch in {name}")
    return model


def step_profiler(directory):
    """Capture step ten only when a trace directory was requested."""
    if not directory:
        return nullcontext()
    from torch_npu import profiler

    config = profiler._ExperimentalConfig(profiler_level=profiler.ProfilerLevel.Level1, data_simplification=False)
    handler = profiler.tensorboard_trace_handler(directory, worker_name=f"rank{dist.get_rank()}", analyse_flag=False)
    return profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=9, warmup=1, active=1, repeat=1),
        on_trace_ready=handler, record_shapes=True, profile_memory=True, with_stack=False,
        experimental_config=config,
    )


def train_steps(model, batch, args) -> None:
    """Run consecutive FSDP updates with persistent AdamW state."""
    if not args.fsdp:
        raise ValueError("Multi-step training requires FSDP gradient synchronization")
    rank = dist.get_rank()
    routed = [block.mlp for block in model.layers if block.routed]
    if not routed or any(m.router.fix_router != args.fix_router or m.router.router_ep_size != args.ep for m in routed):
        raise RuntimeError("Router policy or expert group mismatch")
    print(f"rank={rank} fix_router={args.fix_router} routers={len(routed)} ep={args.ep} recipe={args.recipe}")
    trainable = [p for p in model.parameters() if p.requires_grad]
    shards = [local(p).detach() for p in trainable]
    cpu = [s for s in shards if s.device.type == "cpu"]
    device = [s for s in shards if s.device.type != "cpu"]
    if args.offload_experts_only and not (cpu and device):
        raise RuntimeError("Expected both CPU expert shards and NPU dense shards")
    groups = [{"params": device}, {"params": cpu, "fused": args.fused_cpu_adamw}]
    optimizer = torch.optim.AdamW([g for g in groups if g["params"]], lr=2e-4, foreach=False)
    schedulers = [m.hsdp_scheduler for m in model.modules() if hasattr(m, "hsdp_scheduler")]
    fwd = sum(bool(s.forward_prefetch_cells) for s in schedulers)
    bwd = sum(bool(s.backward_prefetch_cells) for s in schedulers)
    print(f"rank={rank} affinity={sorted(os.sched_getaffinity(0))} threads={torch.get_num_threads()} "
          f"cpu_shards={len(cpu)} npu_shards={len(device)} fused_cpu={args.fused_cpu_adamw} "
          f"prefetch_units={fwd}/{bwd}")
    with step_profiler(args.profile_dir) as prof:
        # Profiler begins at zero. Reserve that slot for setup, before the first forward.
        if prof is not None:
            prof.step()
        for step in range(1, args.steps + 1):
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            model.zero_grad(set_to_none=True)
            result = model(**batch)
            result.loss.backward()
            for shard, parameter in zip(shards, trainable):
                shard.grad = local(parameter.grad).detach()
            if step == 1 and args.fix_router:
                for layer in routed:
                    counts = layer.counts.sum(0)
                    if counts.min().item() <= 0 or counts.min().item() != counts.max().item():
                        raise RuntimeError("Fixed router did not balance the local expert slots")
                print(f"rank={rank} balanced_slots_per_expert={counts[0].item()}")
            optimizer.step()
            model.update_router_bias()
            torch.npu.synchronize()
            loss = result.loss.item()
            del result
            if prof is not None:
                prof.step()
            print(f"rank={rank} peak_MiB={torch.npu.max_memory_allocated() / 2**20:.1f}")
            print(f"rank={rank} step={step} loss={loss:.7f} elapsed={time.perf_counter() - start:.3f}")
            if not math.isfinite(loss):
                raise RuntimeError("Invalid training loss")


def run(args):
    """Run one synthetic multimodal batch on each data rank."""
    world = dist.get_world_size()
    shard = world if args.fsdp else 1
    edp = world // args.ep if args.fsdp else 1
    vp = args.embedding_tp
    if vp < 1 or world % vp:
        raise ValueError("Embedding TP must divide the device count")
    if args.ten and not (args.fsdp and world == args.cp == args.ep == 8 and vp == 8):
        raise ValueError("Ten-layer validation requires eight devices, FSDP2, CP8, EP8 and embedding TP8")
    if args.eight and not (args.fsdp and world == args.cp == 8 and vp == 2 and args.ep in (2, 4, 8)):
        raise ValueError("Eight-layer validation uses FSDP2, CP8, embedding TP2 and EP2, EP4 or EP8")
    if vp > 1 and not args.fsdp:
        raise ValueError("Embedding TP validation requires FSDP")
    if args.offload_experts_only:
        raise ValueError("The current FSDP2Config does not support expert-only offload")
    mesh = MeshContext(vp_size=vp, vdp_shard_size=shard // vp,
                       dp_size=world // args.cp, dp_replicate_size=world // shard,
                       dp_shard_size=shard, edp_shard_size=edp, cp_size=args.cp, ep_size=args.ep)
    mesh.build_meshs("npu", world)
    strategy = FSDP2Config(dp_shard_size=shard, edp_shard_size=edp,
                           vdp_shard_size=shard // vp, enable_offload=args.offload,
                           backward_prefetch_depth=args.prefetch_depth, forward_prefetch_depth=args.prefetch_depth,
                           wrapper_class=["DecoderBlock", "Embedding", "VisionBlock"]) if args.fsdp else None
    setup = DistributedSetup(mesh_context=mesh, strategy_config=strategy)
    torch.manual_seed(42)
    ops.set_backends({"sinkhorn": "native"})
    if args.ten:
        config = PanguVLConfig.ten_layers(small_table=args.small_table)
    elif args.eight:
        config = PanguVLConfig.eight_layers(narrow=args.eight == "narrow", compact=args.eight == "compact")
    elif args.full_width or args.full_depth:
        if not args.fsdp or args.ep != 8 or args.cp != 8 or world != 8:
            raise ValueError("16K validation uses FSDP2, EP8 and CP8 on eight devices")
        config = PanguVLConfig.reduced_depth() if args.full_width else PanguVLConfig.reduced_width()
    else:
        config = PanguVLConfig.aligned()
        config.num_experts = 8
    config.use_sink_fa = args.sink_fa
    config.megakernel = args.mega
    config.fix_router = args.fix_router
    if args.mega and args.ep < 2:
        raise ValueError("MegaMoE requires EP > 1")
    if args.mega and not args.fsdp and args.cp == 1:
        model = compare_mega(config, setup, {k: v.to("npu") for k, v in sample(config).items()}, args.recipe)
    else:
        model = build(config, args.recipe, distributed_setup=setup)
    expert = next(block.mlp.experts for block in model.layers if block.routed)
    if args.mega and "Mega" not in type(expert).__name__:
        raise RuntimeError("MegaMoE was not selected")
    if args.mega:
        precisions = [b.mlp.experts.execution_precision for b in model.layers if b.routed]
        print(f"rank={dist.get_rank()} MegaMoE precision={precisions}")
        if set(precisions) != {"bf16" if args.recipe == "bf16" else "mxfp8"}:
            raise RuntimeError("Unexpected MegaMoE precision")
    if vp > 1:
        if not config.engram_indices:
            raise ValueError("Embedding TP requires an Engram layer")
        memory = next(block.memory for block in model.layers if block.memory is not None)
        table = local(memory.embed.weight)
        print(f"vp={memory.partition.vp_size} rank={memory.partition.vp_rank} rows={table.shape}")
        if memory.partition.vp_size != vp or table.size(0) * shard != memory.embed.num_embeddings:
            raise RuntimeError("Unexpected vocabulary sharding")
    probe = expert.down_proj
    if args.ep > 1 and local(probe).size(0) != config.num_experts // (args.ep * edp):
        raise RuntimeError("Unexpected expert ownership")
    if local(model.layers[0].self_attn.q_up.weight).size(0) != model.layers[0].self_attn.q_up.out_features // shard:
        raise RuntimeError("Unexpected dense projection sharding")
    print(f"rank={dist.get_rank()} expert={type(expert).__name__} local={local(probe).shape} "
          f"dense={local(model.layers[0].self_attn.q_up.weight).shape}")
    length = config.max_position_embeddings if args.full_width or args.full_depth or args.eight or args.ten else 128
    batch = {k: v.to("npu") for k, v in sample(config, length).items()}
    if length > 128:
        batch["loss_chunk_size"] = 256
    if args.cp > 1:
        # Keep one document across all CP boundaries, including the second image.
        batch.pop("segment_starts")
        batch["position_ids"][:, length // 2:] += length // 2
    if args.profile_dir or args.steps > 1:
        try:
            train_steps(model, batch, args)
        finally:
            close_module_runtimes(model)
        return
    result = model(**batch)
    print(f"forward loss={result.loss.item():.7f}")
    result.loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if any(p.grad is None for p in trainable):
        raise RuntimeError("Missing gradients")
    if not args.fsdp:
        average_gradients(model, mesh)
    if args.cp > 1 and args.ep == 1 and not args.fsdp:
        reference = build(config, args.recipe)
        reference.load_state_dict(model.state_dict(), strict=True)
        expected = reference(**batch)
        expected.loss.backward()
        torch.testing.assert_close(result.logits, expected.logits, atol=0.01, rtol=0.01)
        torch.testing.assert_close(result.mtp_logits, expected.mtp_logits, atol=0.01, rtol=0.01)
        torch.testing.assert_close(result.loss, expected.loss, atol=1e-4, rtol=1e-4)
        ref_grad = reference.layers[1].self_attn.kv_down.weight.grad
        grad = local(model.layers[1].self_attn.kv_down.weight.grad)
        cosine = torch.nn.functional.cosine_similarity(grad.float().flatten(), ref_grad.float().flatten(), dim=0)
        print(f"CP loss_delta={(result.loss - expected.loss).item():.7f} kv_grad_cos={cosine.item():.6f}")
        if not cosine > 0.99:
            raise RuntimeError("CP gradient mismatch")
    norms = torch.stack([local(p.grad).float().norm() for p in trainable])
    before = local(probe).detach()[:, :16, :16].clone()
    shards = [local(p).detach() for p in trainable]
    for shard_param, param in zip(shards, trainable):
        shard_param.grad = local(param.grad).detach()
    torch.optim.AdamW(shards, lr=2e-4, foreach=False).step()
    model.update_router_bias()
    unchanged = torch.equal(before, local(probe)[:, :16, :16])
    if not torch.isfinite(norms).all() or not torch.isfinite(result.loss) or unchanged:
        raise RuntimeError("Invalid gradient, loss or update")
    print(f"PASS rank={dist.get_rank()} loss={result.loss.item():.7f} local_norm={norms.norm().item():.6f}")
    print(f"peak_MiB={torch.npu.max_memory_allocated() / 2**20:.1f}")
    close_module_runtimes(model)


def main():
    """Initialize HCCL and select the parallel degrees."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep", type=int, default=1)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--fsdp", action="store_true")
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--full-width", action="store_true")
    scale.add_argument("--full-depth", action="store_true")
    scale.add_argument("--ten", action="store_true", help="Layers 1–9 and MTP, EP8 with 64 experts and top-2")
    parser.add_argument("--small-table", action="store_true", help="Reduce only Engram rows for --ten")
    scale.add_argument("--eight", choices=("narrow", "wide", "compact"))
    parser.add_argument("--embedding-tp", type=int, default=1)
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--offload-experts-only", action="store_true")
    parser.add_argument("--fused-cpu-adamw", action="store_true")
    parser.add_argument("--prefetch-depth", type=int, default=0)
    parser.add_argument("--sink-fa", action="store_true", help="Use A5 sink FA for single-document batches")
    parser.add_argument("--mega", action="store_true")
    parser.add_argument("--fix-router", action="store_true")
    parser.add_argument("--profile-dir", help="Collect Level1 on the tenth optimizer step")
    parser.add_argument("--recipe", default="bf16")
    parser.add_argument("--steps", type=int, help="FSDP updates (default 1, or 10 with --profile-dir)")
    args = parser.parse_args()
    if args.small_table and not args.ten:
        parser.error("--small-table requires --ten")
    if args.steps is None:
        args.steps = 10 if args.profile_dir else 1
    if args.steps < 1 or (args.profile_dir and args.steps != 10):
        parser.error("Use a positive step count and exactly 10 steps for profiling")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    fraction = 0.17 if args.full_width or args.full_depth or args.eight else 0.10
    if args.eight == "wide" and args.ep == 2:
        fraction = 0.215
    if args.eight == "wide" and args.offload_experts_only:
        fraction = 0.20
    if args.eight == "wide" and args.mega and args.recipe != "bf16" and args.offload:
        fraction = 0.21
    if args.eight == "compact":
        fraction = 0.35
    if args.ten:
        fraction = 0.45 if args.small_table else 0.90
    torch.npu.set_per_process_memory_fraction(fraction)
    dist.init_process_group("hccl")
    if args.mega and "HYPER_MULTICORE_SHMEM_BOOTSTRAP_ENDPOINT" not in os.environ:
        endpoint = [None]
        if dist.get_rank() == 0:
            with socket.socket() as server:
                server.bind(("127.0.0.1", 0))
                endpoint[0] = f"tcp://127.0.0.1:{server.getsockname()[1]}"
        dist.broadcast_object_list(endpoint, src=0)
        os.environ["HYPER_MULTICORE_SHMEM_BOOTSTRAP_ENDPOINT"] = endpoint[0]
    try:
        run(args)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
