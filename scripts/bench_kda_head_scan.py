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
"""Kimi K3 full-width KDA stack, deterministic CP training benchmark."""
import argparse
import json
import os
from types import SimpleNamespace
import torch
import torch.distributed as dist
import torch_npu
import hyper_parallel as hp
from hyper_parallel.models.kimi_k3.components.latent_moe import KimiLatentMoE
from hyper_parallel.components.modules.attention.kimi_delta_attention.cp_kimi_delta_attention import build_kda_state_cp
from hyper_parallel.components.modules.attention.linear_attention_utils.cp_state_exchange import NativeStateExchange
from hyper_parallel.components.ops import ops
from hyper_parallel.components.modules.attention.kimi_delta_attention import KimiDeltaAttention
from hyper_parallel.distributed.context_parallel.cp_context import CPContext


def instrument_exchange(samples: list) -> None:
    """Capture native exchange and merge only, after producers, before local consumers."""
    original = NativeStateExchange.exchange

    def timed(self, ops, packed, reception, forward, count):
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        result = original(self, ops, packed, reception, forward, count)
        end.record()
        samples.append((forward, start, end))
        return result

    NativeStateExchange.exchange = timed


def main() -> None:
    """Time forward and backward without optimizer or parameter gradient reduction."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--width", type=int, default=7168)
    parser.add_argument("--warm", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--methods", nargs="+", default=["allgather", "head_scan", "recursive_doubling", "p2p"])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--experts", type=int, default=0)
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument("--ffn", type=int, default=2048)
    parser.add_argument("--exchange-events", action="store_true")
    args = parser.parse_args()
    samples = []
    if args.exchange_events:
        instrument_exchange(samples)
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    if not rank:
        print("hyper_parallel", hp.__file__, flush=True)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.config.allow_internal_format = False
    dist.init_process_group("hccl")
    p = dist.get_world_size()
    mesh = hp.init_device_mesh("npu", (p,), mesh_dim_names=("cp",))
    ops.set_backends(
        {
            "kda": "ascendc",
            "causal_conv1d": "ascendc",
            "grouped_matmul": "torch_npu",
            "rms_norm": "torch_npu",
            "situ": "ascendc",
        }
    )
    torch.manual_seed(310)
    layers = torch.nn.ModuleList()
    moes = torch.nn.ModuleList()
    for i in range(args.layers):
        with torch.device("meta"):
            layer = KimiDeltaAttention(
                hidden_size=args.width,
                num_heads=96,
                context={"cp_size": p},
                state_backend="ascendc",
                state_cp_method=args.methods[0].split(":")[0],
            )
        layer = layer.bfloat16().to_empty(device="npu")
        with torch.no_grad():
            for name, w in layer.named_parameters():
                if name == "dt_bias":
                    w.fill_(-10.0)
                elif name == "A_log":
                    w.zero_()
                elif name == "o_norm.weight":
                    w.fill_(1)
                elif w.ndim == 3:
                    w.normal_(0, 0.5)
                else:
                    w.normal_(0, w.shape[-1] ** -0.5)
        layer.bind_parallel(SimpleNamespace(cp_context=CPContext(mesh)))
        layers.append(layer)
        if args.experts:
            config = SimpleNamespace(
                hidden_size=args.width,
                num_experts=args.experts,
                num_experts_per_token=args.topk,
                hidden_act="situ",
                routed_expert_hidden_size=3584,
                latent_moe_use_norm=True,
                moe_intermediate_size=args.ffn,
                activation_situ_beta=4.0,
                activation_situ_linear_beta=25.0,
                moe_router_activation_func="sigmoid",
                num_expert_group=1,
                topk_group=1,
                moe_renormalize=True,
                routed_scaling_factor=1.0,
                num_shared_experts=2,
                rms_norm_eps=1e-6,
                quantile_balance_num_bins=128,
            )
            with torch.device("meta"):
                moe = KimiLatentMoE(config=config)
            moe = moe.bfloat16().to_empty(device="npu")
            with torch.no_grad():
                for name, w in moe.named_parameters():
                    if w.ndim == 1:
                        w.fill_(1 if "norm" in name else 0)
                    else:
                        w.normal_(0, 0.012)
                for buf in moe.buffers():
                    buf.zero_()
            moes.append(moe)
    model = torch.nn.ModuleList([layers, moes])
    torch.manual_seed(154 + rank)
    x = torch.randn((1, args.tokens, args.width), device="npu", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x) * 0.01
    gamma = torch.ones(args.width, device="npu", dtype=x.dtype)
    if not rank:
        print("setup", vars(args), sum(w.numel() for w in model.parameters()), flush=True)
    ref = {}
    reference_io = None
    for label in args.methods:
        method = label.split(":")[0]
        for layer in layers:
            layer.state_cp = build_kda_state_cp(mesh, method, 1)
            if method == "recursive_doubling":
                layer.state_cp.initialize_group()
            if ":" in label:
                if method != "head_scan" or label.split(":")[1] not in ("32", "64"):
                    raise ValueError("Only head_scan:32 and head_scan:64 are supported")
                layer.state_cp.tile = int(label.split(":")[1])
        torch.npu.reset_peak_memory_stats()
        times = []
        communication = []
        for step in range(args.warm + args.steps):
            model.zero_grad(set_to_none=True)
            x.grad = None
            dist.barrier()
            torch.npu.synchronize()
            events = [torch.npu.Event(enable_timing=True) for _ in range(3)]
            samples.clear()
            events[0].record()
            y = x
            for j, layer in enumerate(layers):
                y = y + layer(torch_npu.npu_rms_norm(y, gamma)[0])
                if args.experts:
                    y = y + moes[j](torch_npu.npu_rms_norm(y, gamma)[0])
            events[1].record()
            y.backward(dy)
            events[2].record()
            torch.npu.synchronize()
            if step >= args.warm:
                if args.exchange_events:
                    communication.append(
                        [sum(a.elapsed_time(b) for f, a, b in samples if f == forward) for forward in (True, False)]
                    )
                times.append(
                    [
                        events[0].elapsed_time(events[1]),
                        events[1].elapsed_time(events[2]),
                        events[0].elapsed_time(events[2]),
                    ]
                )
            if step == 0:
                pair = (y.detach(), x.grad.detach())
                if reference_io is None:
                    reference_io = tuple(z.clone() for z in pair)
                metrics = torch.stack(
                    [
                        (a.float() - b.float()).norm() / b.float().norm().clamp_min(1.0e-30)
                        for a, b in zip(pair, reference_io)
                    ]
                )
                dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
                if not torch.isfinite(metrics).all():
                    raise ValueError("nonfinite outputs/gradients")
                if not rank:
                    print("FIRST", label, metrics.tolist(), torch.npu.max_memory_reserved() / 2**30, flush=True)
                del pair
            if args.check and step == 0:
                errors = {}
                for key, value in [("output", y), ("dx", x.grad)] + [
                    (n, w.grad) for n, w in model.named_parameters() if w.requires_grad
                ]:
                    v = value.detach().float().cpu()
                    if not torch.isfinite(v).all():
                        raise ValueError(key)
                    if label == args.methods[0]:
                        ref[key] = v
                    else:
                        errors[key] = ((v - ref[key]).norm() / ref[key].norm().clamp_min(1e-30)).item()
                if errors:
                    metrics = torch.tensor(list(errors.values()), device="npu")
                    dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
                    if not rank:
                        print("CHECK", label, json.dumps(dict(zip(errors, metrics.tolist()))), flush=True)
                    if method == "head_scan" and metrics.max().item() > 0.003:
                        raise AssertionError("head_scan relative error above 0.003")
            del y
            if torch.npu.memory_stats().get("num_alloc_retries", 0):
                raise RuntimeError("allocator retry detected")
        stats = torch.npu.memory_stats()
        data = dict(
            times=times,
            exchange=communication,
            alloc=torch.npu.max_memory_allocated() / 2**30,
            reserved=torch.npu.max_memory_reserved() / 2**30,
            retries=stats.get("num_alloc_retries"),
            oom=stats.get("num_ooms"),
        )
        results = [None] * p
        dist.all_gather_object(results, data)
        if not rank:
            print("RESULT", label, json.dumps(results), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
