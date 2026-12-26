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
"""Check the unfused DeepSeek FSDP schedule against actual FX execution."""

from collections import Counter
from typing import Any, Optional

import torch
import torch.distributed as dist
from torch.distributed.distributed_c10d import _resolve_process_group
from torch.utils._python_dispatch import TorchDispatchMode

from hyper_parallel.compile.graph_shard_init import GraphInitShard
from hyper_parallel.compile.passes.parallel.fsdp_pass import FSDPPass


_KINDS = {
    "fsdp_all_gather": "AG",
    "fsdp_all_gather_backward": "AG",
    "fsdp_reduce_scatter": "RS",
    "fsdp_all_reduce": "AR",
    "source_all_reduce": "AR",
}
_OPS = {
    torch.ops._c10d_functional.all_gather_into_tensor.default: "AG",
    torch.ops._c10d_functional.reduce_scatter_tensor.default: "RS",
    torch.ops._c10d_functional.all_reduce.default: "AR",
}


def _gather_users(root):
    """Follow storage edges across both phases, separating reads from releases."""
    aliases = {root}
    pending = [root]
    readers = set()
    frees = []
    while pending:
        source = pending.pop()
        for user in source.users:
            if user.meta.get("comm_type", "").startswith("fsdp_reshard_free"):
                frees.append(user)
            elif FSDPPass._propagates_alias(user, source):
                if user not in aliases:
                    aliases.add(user)
                    pending.append(user)
            else:
                readers.add(user)
    return aliases, readers, frees


def check_gather_order(module: torch.fx.GraphModule, *, reshard: bool, reuse: bool) -> str:
    """Check real gather lifetimes and report a multi-consumer backward path."""
    module.graph.lint()
    order = {node: index for index, node in enumerate(module.graph.nodes)}
    samples = []
    late_inputs = 0
    releases = 0
    for node in order:
        kind = node.meta.get("comm_type")
        if kind in ("fsdp_all_gather", "fsdp_all_gather_backward"):
            assert not reuse
            root, = node.users
            assert root.target == torch.ops._c10d_functional.wait_tensor and root.args == (node,)
            name = node.meta["param_name"]
        elif node.target == "load_gather":
            assert reuse
            root, name = node, node.args[1]
        else:
            continue

        aliases, readers, frees = _gather_users(root)
        if frees:
            free, = frees
            assert reshard and free.args[0] is root
            last = max(aliases | readers, key=order.get)
            assert order[last] < order[free], f"{name}: {last} reads {root} after {free}"
            releases += 1
        if reshard and kind != "fsdp_all_gather_backward":
            continue
        if reshard:
            assert frees, f"Missing backward release for {name} at {root}"
        backward = sorted((r for r in readers if r.meta.get("autograd_backward")), key=order.get)
        if len(backward) > 1:
            views = [(v.name, order[v], [order[arg] for arg in v.all_input_nodes])
                     for v in sorted(aliases - {root}, key=order.get) if v.meta.get("autograd_backward")]
            late = sum(arg not in aliases and order[arg] > order[backward[0]]
                       for view in aliases - {root} for arg in view.all_input_nodes)
            late_inputs += late
            samples.append((late, name, order[root], views, [(r.name, order[r]) for r in backward],
                            order[frees[0]] if frees else None))
    assert samples, f"Expected multiple backward readers of a DeepSeek parameter, reshard={reshard}, reuse={reuse}"
    assert bool(releases) == reshard, f"reshard={reshard}, releases={releases}"
    sample = max(samples, key=lambda item: (item[0], len(item[3])))
    return (f"multi_reader_params={len(samples)} releases={releases} late_input_edges={late_inputs} "
            f"(late,param,root,views/inputs,reads,free)={sample}")


def _signature(op, group, shape, dtype):
    ranks = tuple(dist.get_process_group_ranks(_resolve_process_group(group)))
    return op, group, ranks, tuple(shape), str(dtype)


def expected_events(compiler: Any, gather: bool, sync: bool) -> list:
    """Filter the full graph by policy independently of the executed variant."""
    joint = compiler.joint_graph
    module = joint.graph_module
    params = dict(compiler.model.named_parameters())
    sharded = module.fsdp_sharded_param_names
    coverage = {kind: set() for kind in _KINDS}
    waits = {}
    events = []
    for node in module.graph.nodes:
        if node in waits:
            events.append(("wait", waits[node]))
            continue
        kind = node.meta.get("comm_type")
        if kind not in _KINDS:
            continue
        op = _KINDS[kind]
        group = node.args[-1]
        name = node.meta["param_name"]
        assert name not in coverage[kind], f"Repeated {kind} for {name} in {group}"
        coverage[kind].add(name)
        if op in ("AG", "RS") and name in compiler._parameter_groups:
            assert (group, node.args[-2]) == compiler._parameter_groups[name], f"Wrong group for {name}: {group}"
        enabled = gather if op == "AG" else sync
        if not enabled:
            continue
        wait, = node.users
        assert wait.meta.get("wait_for") == node.name and wait.args == (node,), f"Invalid wait for {node.name}"
        waits[wait] = len(events)
        parameter = params[name]
        shape = tuple(parameter.shape)
        if op == "RS":
            shape = (shape[0] * node.args[-2], *shape[1:])
        dtype = node.meta.get("fsdp_compute_dtype", parameter.dtype) if op == "AG" else torch.float32
        events.append(_signature(op, group, shape, dtype))
    required = sharded.intersection(joint.param_names).difference(joint.unused_params)
    assert required, f"Expected trainable FSDP shards, got {sharded}"
    for kind in ("fsdp_all_gather", "fsdp_reduce_scatter"):
        assert required <= coverage[kind], f"{kind} missing={required - coverage[kind]}"
    return events


class ReplayCommunication(TorchDispatchMode):
    """Match waits by tensor identity and retain no communication buffers."""

    def __init__(self) -> None:
        super().__init__()
        self.events = []
        self.pending = {}

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple = (), kwargs: Optional[dict] = None) -> Any:
        result = func(*args, **(kwargs or {}))
        if func == torch.ops._c10d_functional.wait_tensor.default and id(args[0]) in self.pending:
            self.events.append(("wait", self.pending.pop(id(args[0]))))
        elif func in _OPS and args[-1].startswith("fsdp"):
            self.pending[id(result)] = len(self.events)
            self.events.append(_signature(_OPS[func], args[-1], args[0].shape, args[0].dtype))
        return result

    def verify(self, expected: list) -> Counter:
        """Require exact launch and completion order, including the first execution."""
        assert not self.pending, f"Missing waits for launch indices {self.pending}"
        assert self.events == expected, f"Observed {self.events}, expected {expected}"
        return Counter(event for event in self.events if event[0] != "wait")


def compare_windows(default: list, retained: list, count: int) -> None:
    """Require one reduction per window and fewer gathers on every active group."""
    assert len(default) == len(retained) > 0
    for baseline, actual in zip(default, retained):
        assert baseline.keys() == actual.keys(), f"Default {baseline}, retained {actual}"
        for key, total in baseline.items():
            if key[0] == "AG":
                # Forward resharding can add a second gather during backward.
                assert 0 < actual[key] * count <= total, f"{key}: default={total}, retained={actual[key]}"
            else:
                assert actual[key] * count == total, f"{key}: default={total}, retained={actual[key]}"
        for op in ("AG", "RS"):
            before = sum(n for key, n in baseline.items() if key[0] == op)
            after = sum(n for key, n in actual.items() if key[0] == op)
            assert after > 0 and (count == 1 or after < before), f"{op}: default={before}, retained={after}"
            print(f"{op} default={before} retained={after} microbatches={count}")


def logical_shard(local: torch.Tensor, shard: Optional[GraphInitShard]) -> torch.Tensor:
    """Validate graph padding and return the same logical rows exposed by eager DTensor."""
    if shard is None:
        return local
    rows = shard.rows_per_rank
    expected = (rows, *shard.shape[1:])
    assert local.shape == expected, f"Expected physical shard {expected}, got {local.shape}"
    valid = min(rows, max(0, shard.shape[0] - shard.rank * rows))
    if valid < rows:
        assert not torch.count_nonzero(local[valid:]), f"Nonzero padding on shard {shard.rank}, expected zeros"
    return local[:valid]


def shard_abs_max(
    values: dict[str, torch.Tensor], previous: Optional[dict[str, torch.Tensor]] = None,
) -> Optional[float]:
    """Report the largest absolute gradient or update, or None without local elements."""
    maxima = []
    for name, value in values.items():
        if value.numel():
            data = value.float()
            if previous is not None:
                data = data - previous[name].float()
            maxima.append(data.abs().max().item())
    return max(maxima, default=None)
