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
"""Eight FSDP expert units on EP8, with separate baseline, outer and joint trace windows."""
import argparse
import json
import os
import socket
import time
from pathlib import Path
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch_npu
from torch import nn
from torch.utils.checkpoint import DefaultDeviceType
from hyper_parallel import fully_shard, init_device_mesh
from hyper_parallel.components.modules.runtime import prepare_module_runtimes, close_module_runtimes
from hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts import MoonEPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.distributed.expert_parallel.moonep_context import MoonEPContext
from hyper_multicore.diagnostics import profiler as internal
from benchmark_moonep_hotreplica import H, I, K, T, make_engine

N = 8
mark = torch.profiler.record_function


class Hot(nn.Module):
    def __init__(self, engine):
        super().__init__()
        self.engines = [engine]

    def forward(self, x, ids, probs):
        roots = tuple((p.to_local() if hasattr(p, 'to_local') else p).mT.contiguous()
                      for p in (self.gate_up_proj, self.down_proj))
        with mark("Hot.quantize"):
            for root in roots:
                row, rs, col, cs = torch_npu.npu_dynamic_mx_quant_with_dual_axis(
                    root.detach().bfloat16(), dst_type=torch.float8_e4m3fn, scale_alg=1)[:4]
                root.row_data, root.row_scale = row, rs.view(torch.uint8)
                root.col_data, root.col_scale = col, cs.view(torch.uint8)
        return self.engines[0](x, ids, probs, expert_weights=roots)


class Region(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.expert = layer

    def forward(self, x, ids, scores):
        return self.expert(x, ids, scores)


class Stack(nn.Module):
    def __init__(self, layers, dense):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.dense = nn.ModuleList(dense)

    def forward(self, x, routes):
        for i, (layer, (ids, scores)) in enumerate(zip(self.layers, routes)):
            if self.dense:
                with mark(f"DenseLayer.{i}"):
                    x = x + self.dense[i](x) * 0.125
            with mark(f"ExpertLayer.{i}"):
                x = x + layer(x, ids, scores) * 0.125
        return x


def setup(args, rank):
    mesh = init_device_mesh("npu", (1, 8), mesh_dim_names=("efs", "ep"))
    ep, efs = mesh["ep"], mesh["efs"]
    moon = args.method != 'hot'
    bounded = args.method == "bounded"
    options = dict(precision="mxfp8", device_route_token_bound=T)
    if bounded:
        options.update(placement_policy="bounded", device_route_receive_factor=1.3, cache_backward_weights=True)
    else:
        options.update(early_prepare=True, compact_ids=True)
    engine = None if moon else make_engine(False, (), replica_slots=args.hot_slots)
    layers = []
    torch.npu.manual_seed(1024 + rank)
    for _ in range(N):
        if moon:
            with torch.device("meta"):
                layer = MoonEPGroupedExperts(
                    config=GroupedExpertsConfig(16, H, I, top_k=K, num_layers=N,
                                                routing_weight_mode='output', swiglu_limit=10.),
                    execution_backend="megamoe_managed", moonep_replica_capacity=2,
                    execution_options=options,
                    overlap_shared_expert=False)
            layer.ep_context = MoonEPContext(ep, num_experts=16, overlap_shared_expert=False)
        else:
            layer = Hot(engine)
        for name, shape in [('gate_up_proj', (2, 2*I, H)), ('down_proj', (2, H, I))]:
            w = torch.randn(shape, device="npu", dtype=torch.bfloat16).mul_(.02)
            setattr(layer, name, nn.Parameter(w.float()))
        layers.append(layer)
    wrapped = list(layers)
    if args.recompute:
        from hyper_parallel.distributed.expert_parallel.moonep.checkpoint_replay import wrap_moonep_checkpoint
        from hyper_parallel.core.activation_memory.api import checkpoint_wrapper
        for idx in range(5):
            block = Region(layers[idx])
            wrapped[idx] = (wrap_moonep_checkpoint(block) if moon else
                            checkpoint_wrapper(block, use_reentrant=False, early_stop=False))
    dense = []
    if args.dense:
        torch.npu.manual_seed(914)
        for _ in range(N):
            with torch.device('meta'):
                block = nn.Sequential(nn.Linear(H, 2*H, bias=False), nn.SiLU(), nn.Linear(2*H, H, bias=False))
            for projection in (block[0], block[2]):
                projection.weight = nn.Parameter(torch.randn(projection.weight.shape, device='npu',
                                                             dtype=torch.bfloat16).mul_(.01).float())
            dense.append(block)
        dp = init_device_mesh("npu", (8,), mesh_dim_names=("dp",))
        for block in dense:
            fully_shard(block, mesh=dp, reshard_after_forward=True,
                        mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                                       cast_forward_inputs=False))
    model = Stack(wrapped, dense)
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16 if moon else torch.float32,
                                  reduce_dtype=torch.float32, cast_forward_inputs=False)
    for unit in [*layers, model]:
        fully_shard(unit, mesh=efs, reshard_after_forward=True,
                    shard_placement_fn=lambda _: Shard(1), mp_policy=policy)
    for i, layer in enumerate(layers):
        if i < N-1:
            layer.set_modules_to_forward_prefetch(layers[i+1:i+3])
        if i:
            layer.set_modules_to_backward_prefetch(layers[max(0,i-2):i][::-1])
    for i, block in enumerate(dense):
        if i < N-1:
            block.set_modules_to_forward_prefetch(dense[i+1:i+3])
        if i:
            block.set_modules_to_backward_prefetch(dense[max(0,i-2):i][::-1])
    service = None
    if moon:
        prepare_module_runtimes(model)
        service = layers[0].ep_context.execution_service
        assert len(service.fsdp_layers) == N
        service.fsdp_backward_prefetch_enabled = args.method != "off"
    return model, service, engine


def run(args):
    rank = dist.get_rank()
    assert dist.get_world_size() == 8
    endpoint = [None]
    if not rank:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            endpoint[0] = f"tcp://127.0.0.1:{sock.getsockname()[1]}"
    dist.broadcast_object_list(endpoint, src=0)
    os.environ["HYPER_MULTICORE_SHMEM_BOOTSTRAP_ENDPOINT"] = endpoint[0]
    model, service, engine = setup(args, rank)
    out = args.output / (args.method + ("_ckpt" if args.recompute else "") + ("_dense" if args.dense else ""))
    out.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(42 + rank)
    x = torch.randn(T, H, generator=rng).bfloat16().npu().requires_grad_()
    dy = torch.randn(T, H, generator=rng).mul_(.01).bfloat16().npu()

    def execute(routes):
        with mark("Stack.forward"):
            y = model(x, routes)
        with mark("Stack.backward"):
            y.backward(dy)
        if service:
            service.finish_step()
        return y.detach()

    def reset(routes):
        model.zero_grad(set_to_none=True)
        x.grad = None
        for _, p in routes:
            p.grad = None
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()

    # Instrument only the untimed diagnostic call. Preserve the original callbacks.
    def diagnostic(routes):
        log = []
        originals = []
        def track(obj, name):
            fn = getattr(obj, name)
            originals.append((obj, name, fn))
            def observed(*a, **kw):
                detail = [name]
                if name == "prefetch_mxfp8_axis":
                    detail += [a[0].layer, kw["backward"], sum(a[1].weight_send), sum(a[1].weight_recv)]
                if name == "record_fsdp_prefetch":
                    detail.append(a[0].layer)
                if name == "prefetch_mxfp8_after_return":
                    detail.append([k.layer for k in service.weight_leases])
                log.append(detail)
                return fn(*a, **kw)
            setattr(obj, name, observed)
        track(service, "record_fsdp_prefetch")
        track(service, "prefetch_mxfp8_after_return")
        track(service.resources, "prefetch_mxfp8_axis")
        reset(routes)
        execute(routes)
        torch.npu.synchronize()
        for obj, name, fn in originals:
            setattr(obj, name, fn)
        (out/f'{case}-hooks-{rank}.json').write_text(json.dumps(log))

    def make_routes(case, step=0):
        routes = []
        for _ in range(N):
            logits = torch.randn(T, 16, generator=rng)
            if case == 'skew':
                logits[:, :2] += 1.4
            if case == "rotating":
                start = 2 * (step % 8)
                logits[:, start:start + 2] += 1.4
            scores, ids = logits.topk(K)
            routes.append((ids.int().npu(), scores.softmax(-1).npu().requires_grad_()))
        return routes

    for case in args.cases:
        routes = make_routes(case)
        times = []
        for i in range(5 + args.steps):
            if i and (args.vary_routes or case == "rotating"):
                routes = make_routes(case, i)
            if i == 5:
                torch.npu.reset_peak_memory_stats()
            reset(routes)
            start = time.perf_counter()
            y = execute(routes)
            torch.npu.synchronize()
            times.append((time.perf_counter()-start)*1000)
            if not rank and i == 0:
                print("first step", case, times[-1], flush=True)
        assert all(p.grad is not None for p in model.parameters())
        samples = torch.tensor(times[5:], device="npu")
        dist.all_reduce(samples, op=dist.ReduceOp.MAX)
        peak = torch.tensor(torch.npu.max_memory_allocated(), dtype=torch.long, device="npu")
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        stats = torch.stack([v.float().norm() for v in (y, x.grad, routes[0][1].grad)])
        assert torch.isfinite(stats).all()
        if not rank:
            print(case, samples.cpu().quantile(0.5).item(), stats.tolist(), flush=True)
            (out/f'{case}.json').write_text(json.dumps(dict(ms=samples.tolist(), norms=stats.tolist(),
                                                              peak_bytes=peak.item())))
        if args.check_dir:
            # Sample after timing. Compare identical seeds, cases and step counts.
            args.check_dir.mkdir(parents=True, exist_ok=True)
            def sample(tensor):
                if hasattr(tensor, "to_local"):
                    tensor = tensor.to_local()
                return tensor.detach().reshape(-1)[::257].float().cpu()

            values = dict(output=sample(y), dx=sample(x.grad),
                          dscores=torch.stack([score.grad.cpu() for _, score in routes]),
                          dw=torch.cat([sample(p.grad) for p in model.layers.parameters()]))
            torch.save(values, args.check_dir / f"{args.method}-{case}-{rank}.pt")
        if service:
            diagnostic(routes)
        for window in args.windows:
            reset(routes)
            directory = out/case/window
            directory.mkdir(parents=True, exist_ok=True)
            joint = window == "joint"
            context = internal.profile(detailed_task_names=True, max_pending_calls=32,
                                       capture_mode="task_unfenced") if joint else nullcontext()
            prof = torch_npu.profiler
            with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                              experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1),
                              on_trace_ready=prof.tensorboard_trace_handler(str(directory))) as outer:
                with context as capture:
                    dist.barrier()
                    torch.npu.synchronize()
                    execute(routes)
                    torch.npu.synchronize()
                outer.step()
            if joint and rank in (0, 4):
                trace = capture.export_chrome_trace(directory/f'internal{rank}.json')
                print(rank, "internal", len(trace['traceEvents']), flush=True)
                del trace
            dist.barrier()
    if service:
        close_module_runtimes(model)
    else:
        engine.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["moon", "off", "hot", "bounded"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--cases", nargs="+", choices=["uniform", "skew", "rotating"], default=["uniform", "skew"])
    parser.add_argument("--windows", nargs="*", default=["outer", "joint"])
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--vary-routes", action="store_true")
    parser.add_argument("--check-dir", type=Path)
    parser.add_argument("--hot-slots", type=int, choices=(1, 2), default=2)
    options = parser.parse_args()
    local = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local)
    torch.npu.config.allow_internal_format = False
    DefaultDeviceType.set_device_type("npu")
    dist.init_process_group("hccl", device_id=torch.device("npu", local))
    try:
        run(options)
    finally:
        dist.destroy_process_group()
