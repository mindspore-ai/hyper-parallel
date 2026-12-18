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
"""Compare split/whole two-expert replay with actual EP2 x EFS2 and two updates."""
import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.checkpoint import DefaultDeviceType

from hyper_parallel import fully_shard, init_device_mesh
from hyper_parallel.components.modules.runtime import prepare_module_runtimes, close_module_runtimes
from hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts import MoonEPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.distributed.expert_parallel.moonep.checkpoint_replay import is_replaying, wrap_moonep_checkpoint
from hyper_parallel.distributed.expert_parallel.moonep_context import MoonEPContext


class Branch(torch.nn.Module):
    """Keep each expert as an independently sharded unit inside its replay region."""

    def __init__(self, expert):
        super().__init__()
        self.experts = expert
        self.replayed = False

    def forward(self, x, ids, scores):
        self.replayed |= is_replaying()
        return self.experts(x, ids, scores)


class TwoStreams(torch.nn.Module):
    def __init__(self, branches):
        super().__init__()
        self.branches = torch.nn.ModuleList(branches)

    def forward(self, x, ids, scores):
        return self.branches[0](x.sin(), ids[0], scores[0]) + self.branches[1](x.cos(), ids[1], scores[1])


def local(tensor):
    return tensor.to_local() if hasattr(tensor, 'to_local') else tensor


def run_layout(args, layout, rank, device, ep, efs, reference=None):
    """Train one checkpoint layout and compare each step with the split reference."""
    generator = torch.Generator().manual_seed(1729)
    experts, regions, branches = [], [], []
    step_rows = (64, 95)
    options = {
        'prefetch_depth': args.depth,
    }
    if layout == 'two_stage':
        options.update(direct_gradient_exchange=False, gradient_accumulation_fusion=True)
    for _ in range(2):
        gate = torch.randn(6, 256, 128, generator=generator) * 0.025
        down = torch.randn(6, 128, 128, generator=generator) * 0.025
        expert = MoonEPGroupedExperts(
            config=GroupedExpertsConfig(6, 128, 128, top_k=2, num_layers=2, routing_weight_mode='output'),
            execution_backend=(
                'megamoe_managed' if args.variant == 'megamoe' else 'collective_managed'
            ),
            execution_options=options,
            overlap_shared_expert=False,
        )
        expert.gate_up_proj = torch.nn.Parameter(gate.chunk(2)[ep.get_local_rank()].to(device))
        expert.down_proj = torch.nn.Parameter(down.chunk(2)[ep.get_local_rank()].to(device))
        expert.ep_context = MoonEPContext(ep, num_experts=6, overlap_shared_expert=False)
        experts.append(expert)
        branch = Branch(expert)
        regions.append(branch)
        branches.append(wrap_moonep_checkpoint(branch) if layout != 'whole' else branch)
    model = TwoStreams(branches)
    if layout == 'whole':
        model = wrap_moonep_checkpoint(model)
    fsdp = dict(
        mesh=efs,
        reshard_after_forward=True,
        shard_placement_fn=lambda _: Shard(1),
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
        ),
    )
    for expert in experts:
        fully_shard(expert, **fsdp)
    fully_shard(model, **fsdp)
    if args.depth:
        experts[0].set_modules_to_forward_prefetch([experts[1]])
        experts[1].set_modules_to_backward_prefetch([experts[0]])
    prepare_module_runtimes(model)
    service = experts[0].ep_context.execution_service
    prepare_weights = service.prepare_expert_weights

    def check_weight_leases(key, **kwargs):
        lease = prepare_weights(key, **kwargs)
        assert len(service.weight_leases) <= len(experts)
        return lease

    prepare_next = service.prepare_next_weights_after_backward
    prefetched = []

    def check_successor(key, device):
        successor = service.trace[-1] if service.trace else None
        already_prepared = successor in service.weight_leases
        prepare_next(key, device)
        if not already_prepared and successor in service.weight_leases:
            prefetched.append(successor.layer)

    service.prepare_next_weights_after_backward = check_successor
    service.prepare_expert_weights = check_weight_leases
    used_replicas = False
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    generator.manual_seed(9000 + rank)
    args.output.mkdir(parents=True, exist_ok=True)
    results, comparisons = [], []
    for step, rows in enumerate(step_rows):
        optimizer.zero_grad(set_to_none=True)
        x = torch.randn(rows, 128, generator=generator).bfloat16().to(device).requires_grad_()
        ids = torch.randint(1, 6, (2, rows, 2), generator=generator)
        ids[:, :, 0] = 0
        scores = torch.rand(2, rows, 2, generator=generator).to(device).requires_grad_()
        dy = torch.randn(rows, 128, generator=generator).to(device)
        for region in regions:
            region.replayed = False
        y = model(x, ids.to(device), scores)
        routing = experts[0].expert_gradient_forward_routing
        assert experts[1].expert_gradient_forward_routing is routing
        if layout == 'two_stage':
            assert routing is None
        else:
            assert routing is not None and routing.ranks == ((0, 2), (1, 3))
        used_replicas |= any(plan.any_migration for _, plan in service.executions.values())
        loss = (y.float() * dy).sum()
        prefetched.clear()
        loss.backward()
        if layout == "split":
            assert prefetched == ([0] if args.depth else []), (rank, step, prefetched)
        service.finish_step()
        assert not service.replay_released and not service.weight_leases
        assert all(region.replayed for region in regions)
        result = {'output': y.detach().cpu(), 'dx': x.grad.cpu(), 'dscores': scores.grad.cpu()}
        for index, expert in enumerate(experts):
            for name in ('gate_up_proj', 'down_proj'):
                result[f'{index}.{name}.grad'] = local(getattr(expert, name).grad).cpu()
        optimizer.step()
        for index, expert in enumerate(experts):
            for name in ('gate_up_proj', 'down_proj'):
                result[f'{index}.{name}.updated'] = local(getattr(expert, name)).detach().cpu()
        if reference is None:
            results.append(result)
        else:
            expected = reference[step]
            differences = {}
            for name, tensor in result.items():
                assert tensor.isfinite().all() and tensor.count_nonzero(), (rank, step, name)
                torch.testing.assert_close(
                    tensor, expected[name], atol=0, rtol=0, msg=lambda msg: f'rank{rank} step{step} {name}: {msg}'
                )
                differences[name] = float((tensor.float() - expected[name].float()).abs().max())
            comparisons.append(differences)
    replica_exercised = torch.tensor(int(used_replicas), device=device)
    dist.all_reduce(replica_exercised, op=dist.ReduceOp.MAX)
    assert replica_exercised.item() == 1
    close_module_runtimes(model)
    dist.barrier()
    (args.output / f'{layout}_rank{rank}.json').write_text(
        json.dumps(
            {
                'variant': args.variant,
                'depth': args.depth,
                'layout': layout,
                'steps': 2,
                'comparisons': comparisons,
            }
        )
        + '\n'
    )
    if rank == 0:
        print(f'PASS {args.variant} {layout} depth{args.depth}: two actual updates', flush=True)
    return results


def run(args):
    """Share the process group between layouts while preparing a fresh model for each."""
    rank = int(os.environ["RANK"])
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    torch.npu.config.allow_internal_format = False
    DefaultDeviceType.set_device_type("npu")
    device = torch.device("npu", torch.npu.current_device())
    dist.init_process_group("hccl")
    try:
        mesh = init_device_mesh("npu", (2, 2), mesh_dim_names=("efs", "ep"))
        ep, efs = mesh["ep"], mesh["efs"]
        reference = run_layout(args, "split", rank, device, ep, efs)
        run_layout(args, "whole", rank, device, ep, efs, reference)
        run_layout(args, "two_stage", rank, device, ep, efs, reference)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=('nf', 'megamoe'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--depth', type=int, choices=(0, 1), default=1)
    run(parser.parse_args())
