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
from hyper_parallel.components.modules.megakernel_utils import prepare_module_runtimes, close_module_runtimes
from hyper_parallel.components.modules.moe.grouped_experts.ep.moonep_grouped_experts import MoonEPGroupedExperts
from hyper_parallel.components.modules.moe.grouped_experts.grouped_experts import GroupedExpertsConfig
from hyper_parallel.core.dtensor.placement_types import Shard
from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from hyper_parallel.distributed.expert_parallel.moonep.checkpoint_replay import wrap_moonep_checkpoint
from hyper_parallel.distributed.expert_parallel.moonep_context import MoonEPContext


class Branch(torch.nn.Module):
    """Keep each expert as an independently sharded unit inside its replay region."""

    def __init__(self, expert):
        super().__init__()
        self.experts = expert

    def forward(self, x, ids, scores):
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
    experts, branches = [], []
    native = args.variant == 'megakernel'
    step_rows = (64, 95)
    options = {'gradient_accumulation_fusion': False, 'token_dedup': args.variant == 'dedup'}
    if options['token_dedup']:
        options['max_route_tokens_per_rank'] = max(step_rows)
    if not native:
        options['prefetch_depth'] = args.depth
    if args.variant == 'chunk':
        options['chunk_rows'] = 32
    for _ in range(2):
        gate = torch.randn(6, 256, 128, generator=generator) * 0.025
        down = torch.randn(6, 128, 128, generator=generator) * 0.025
        expert = MoonEPGroupedExperts(
            config=GroupedExpertsConfig(6, 128, 128, top_k=2, num_layers=2, routing_weight_mode='output'),
            execution_backend=(
                'hyper_multicore.routed_experts:create_expert_backend' if native else 'collective_managed'
            ),
            execution_options=options,
            overlap_shared_expert=False,
        )
        expert.gate_up_proj = torch.nn.Parameter(gate.chunk(2)[ep.get_local_rank()].to(device))
        expert.down_proj = torch.nn.Parameter(down.chunk(2)[ep.get_local_rank()].to(device))
        expert.ep_context = MoonEPContext(ep, num_experts=6, overlap_shared_expert=False)
        experts.append(expert)
        branch = Branch(expert)
        branches.append(wrap_moonep_checkpoint(branch) if layout == 'split' else branch)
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
        y = model(x, ids.to(device), scores)
        loss = (y.float() * dy).sum()
        loss.backward()
        service.finish_step()
        assert not service.replay_released and not service.weight_leases
        assert service.statistics['recomputations'] == 2 * (step + 1)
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
    stats = torch.tensor(
        [service.statistics['max_live_weight_leases'], service.statistics['remote_experts_max']], device=device
    )
    dist.all_reduce(stats, op=dist.ReduceOp.MAX)
    max_leases, remote_experts = stats.tolist()
    assert max_leases <= 2 and remote_experts > 0, (max_leases, remote_experts)
    close_module_runtimes(model)
    dist.barrier()
    (args.output / f'{layout}_rank{rank}.json').write_text(
        json.dumps(
            {
                'variant': args.variant,
                'depth': args.depth,
                'layout': layout,
                'steps': 2,
                'max_live_leases': max_leases,
                'max_remote_experts': remote_experts,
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
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=('nf', 'dedup', 'chunk', 'megakernel'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--depth', type=int, choices=(0, 1), default=1)
    run(parser.parse_args())
