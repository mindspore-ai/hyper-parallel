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
"""EP8 synthetic MXFP8 expert forward/backward. Run MoonEP then HotReplica with torchrun."""
import argparse
import json
import os
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu

from hyper_multicore import MegaMoeExperts, MegaMoeNumericsOptions, MegaMoeRecomputeOptions, SwiGLUParameters
from hyper_multicore.experimental import HotReplicaPlanner, MegaMoeTuningOptions
from hyper_parallel.distributed.expert_parallel.moonep.runtime import CollectiveExpertBinding, MoonEPExecutionService

H, I, K, T = 5120, 2304, 6, 4096


def make_engine(moon, weights, *, replica_slots=2):
    if moon:
        owner = torch.nn.Module()
        owner.config = SimpleNamespace(hidden_size=H, intermediate_size=I, swiglu_limit=10.)
        binding = CollectiveExpertBinding(
            owner, lambda: weights, ep_group=dist.group.WORLD, ep_size=8, num_experts=16, top_k=K,
            replica_capacity=2, swiglu_limit=10., precision="mxfp8", device_route_token_bound=T,
            early_prepare=True, compact_ids=True,
        )
        return MoonEPExecutionService([binding], use_megamoe=True)
    return MegaMoeExperts(
        hidden_size=H, intermediate_size=I, num_experts=16, top_k=K, ep_group=dist.group.WORLD,
        precision="mxfp8", activation=SwiGLUParameters(clamp_limit=10.),
        numerics_options=MegaMoeNumericsOptions(partial_weight_grad_dtype="float32", apply_probs_before_fc2=True),
        recompute_options=MegaMoeRecomputeOptions(permute=True),
        tuning_options=MegaMoeTuningOptions(
            dispatch_mode="push", route_mode="bounded_device", device_route_token_bound=T,
            forward_dispatch_dtype="mxfp8", backward_dispatch_dtype="mxfp8",
            expert_placement=HotReplicaPlanner(replica_slots_per_rank=replica_slots),
        ),
    )


def step(engine, moon, x, ids, probs, dy, weights, values):
    for tensor in (x, *weights):
        tensor.grad = None
    if moon:
        output = engine.execute_experts(0, x, ids, probs)
    else:
        for root, value in zip(weights, values):
            row, rs, col, cs = torch_npu.npu_dynamic_mx_quant_with_dual_axis(
                value, dst_type=torch.float8_e4m3fn, scale_alg=1)[:4]
            root.row_data, root.row_scale = row, rs.view(torch.uint8)
            root.col_data, root.col_scale = col, cs.view(torch.uint8)
        output = engine(x, ids, probs, expert_weights=weights)
    output.backward(dy)
    if moon:
        engine.finish_step()
    return output.detach()


def compare(args, case, tensors):
    path = args.output / f"{case}-{dist.get_rank()}.pt"
    signature = (42, H, I, K, T, args.warmup, args.steps, case, dist.get_rank())
    actual = [value.detach().cpu() for value in tensors]
    if not all(torch.isfinite(value).all() for value in actual):
        raise ValueError("Nonfinite output or gradient")
    if args.method == "moon":
        torch.save((signature, actual), path)
        return None
    expected, reference = torch.load(path, map_location="cpu", weights_only=True)
    if signature != expected:
        raise ValueError("Run both methods with identical arguments and the same output directory")
    # HP returns home dW in the BF16 parameter dtype. Also compare after identical rounding.
    actual.extend(a.bfloat16() for a in actual[3:5])
    reference.extend(reference[3:5])
    norms = torch.tensor([[(a.float() - b.float()).square().sum(), b.float().square().sum()]
                          for a, b in zip(actual, reference)], device="npu")
    dist.all_reduce(norms)
    return dict(zip(("y", "dx", "dprob", "dw1", "dw2", "dw1_bf16", "dw2_bf16"),
                    (norms[:, 0] / norms[:, 1]).sqrt().tolist()))


def run(args):
    rank = dist.get_rank()
    assert dist.get_world_size() == 8
    endpoint = [None]
    if rank == 0:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            endpoint[0] = f"tcp://127.0.0.1:{sock.getsockname()[1]}"
    dist.broadcast_object_list(endpoint, src=0)
    os.environ["HYPER_MULTICORE_SHMEM_BOOTSTRAP_ENDPOINT"] = endpoint[0]
    moon = args.method == "moon"
    if moon:
        from hyper_parallel.distributed.expert_parallel.moonep.routing.host_ep8 import supports_traffic_policy
        if not supports_traffic_policy():
            raise RuntimeError("Build the EP8 host compiler before measuring compact_ids")
    rng = torch.Generator().manual_seed(42 + rank)

    def sample(*shape):
        return torch.randn(*shape, generator=rng).bfloat16().npu()

    values = (sample(2, H, 2 * I).mul_(0.02), sample(2, I, H).mul_(0.02))
    weights = tuple(torch.nn.Parameter(v if moon else v.float()) for v in values)
    x, dy = sample(T, H).requires_grad_(), sample(T, H).mul_(0.01)
    engine = make_engine(moon, weights)
    results = {}
    for case, bias in (("uniform", 0.), ("skew", 1.4)):
        times = []
        counts = torch.zeros(8)
        for index in range(args.warmup + args.steps):
            logits = torch.randn(T, 16, generator=rng)
            logits[:, :2] += bias
            scores, ids = logits.topk(K)
            if index >= args.warmup:
                counts += torch.bincount(ids.flatten() // 2, minlength=8)
            ids, probs = ids.int().npu(), scores.softmax(-1).npu().requires_grad_()
            torch.npu.synchronize()
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter()
            y = step(engine, moon, x, ids, probs, dy, weights, values)
            torch.npu.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        elapsed = torch.tensor(times[args.warmup:], device="npu")
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        counts = counts.npu()
        dist.all_reduce(counts)
        errors = compare(args, case, (y, x.grad, probs.grad, *(w.grad for w in weights)))
        elapsed = elapsed.cpu()
        results[case] = dict(warmup=args.warmup, steps=args.steps, ms=elapsed.tolist(), p50=elapsed.quantile(.5).item(), p90=elapsed.quantile(.9).item(),
                             peak_over_mean=(counts.max() / counts.mean()).item(), relative_l2=errors)
        if rank == 0:
            print(case, results[case], flush=True)
            (args.output / f"{args.method}.json").write_text(json.dumps(results, indent=2))
    dist.barrier()
    engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["moon", "hot"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=30)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group("hccl", device_id=torch.device("npu", local_rank))
    try:
        run(options)
    finally:
        dist.destroy_process_group()
