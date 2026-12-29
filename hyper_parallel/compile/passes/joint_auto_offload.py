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
"""Select and lower cross-phase storage lifetimes on the native joint graph."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import torch
import torch.distributed as dist
from torch import fx
from torch.utils._pytree import tree_leaves
from torch.utils._sympy.value_ranges import ValueRanges, bound_sympy

from hyper_parallel.auto_parallel.auto_offload.compilation.joint import JointPlan, check_transfers
from hyper_parallel.auto_parallel.auto_offload.compilation.transfers import (
    GRAPH_OFFLOAD, GRAPH_PREFETCH, GRAPH_RELEASE_HOST, GRAPH_RETIRE, GRAPH_WAIT,
)
from hyper_parallel.auto_parallel.auto_offload.ir.schedule import ResidencyActionType
from hyper_parallel.auto_parallel.auto_offload.ir.trace import AccessKind, ActivationTrace, StorageAccess, TraceOp
from hyper_parallel.auto_parallel.auto_offload.planning.peak import PeakResidencyPlanner

from ..pass_config import PassConfig
from ..tracer.dynamic_shapes import marked_input_context
from .base import GraphPass
from .cpu_offload import (
    _collect_offload_info, _copy_meta, _group_is_safe, _is_backward, _is_collective_or_wait,
    _is_dtensor, _redirect_backward, _storage_key, _write_unsafe_keys,
)
from .overlap.utils import is_collective, is_view

_LOG = logging.getLogger(__name__)


def _ranges(guards):
    """Only producer bounds enforced on every replay can constrain input symbols."""
    ranges = {}
    if guards is not None:
        tensors = iter(guards.fake_tensors)
        leaves = [next(tensors) if issubclass(leaf[0], torch.Tensor) else None for leaf in guards.leaves]
        for index, dim, _, maximum in guards.dynamic_ranges:
            size = leaves[index].shape[dim]
            if isinstance(size, torch.SymInt) and maximum is not None and size.node.expr.is_Symbol:
                ranges[size.node.expr] = ValueRanges(0, maximum)
    return ranges


def _expr(value):
    return value.node.expr if isinstance(value, torch.SymInt) else value


def _bound(value, ranges):
    """Prove a dense zero-offset owner without guarding on a symbolic hint."""
    if (value.layout != torch.strided or _is_dtensor(value) or _expr(value.storage_offset()) != 0
            or value.is_conj() or value.is_neg() or value.is_quantized):
        return None
    elements = 1
    for size, stride in reversed(list(zip(value.shape, value.stride()))):
        if _expr(size) != 1 and _expr(stride) != elements:
            return None
        elements *= _expr(size)
    size = elements * value.element_size()
    if size != _expr(value.untyped_storage().nbytes()):
        return None
    if isinstance(size, int):
        return size
    if not size.free_symbols <= ranges.keys():
        return None
    try:
        upper = bound_sympy(size, ranges).upper
    except (NotImplementedError, ValueError, TypeError, KeyError, ArithmeticError, AssertionError):
        # Unsupported symbolic expressions cannot justify a host reservation.
        return None
    return int(upper) if upper.is_Integer and upper.is_finite else None


def _groups(graph, skipped):
    """Separate fresh recompute results from their metadata twins, including descendant views."""
    unsafe = _write_unsafe_keys(graph)
    groups = {}
    fresh = set()
    external = set()
    for node in graph.nodes:
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor):
            # Tuple projections may have siblings or retain a base invisibly.
            unsafe.update(_storage_key(v) for v in tree_leaves(value) if isinstance(v, torch.Tensor))
            continue
        key = _storage_key(value)
        if key is None:
            continue
        # FSDP can fold a compute cast into its gather after this pass.
        # Copies of model state must therefore retain the external ownership.
        if node.op in ("placeholder", "get_attr") or (
                node.target in (torch.ops.aten._to_copy.default, torch.ops.aten.clone.default)
                and any(_storage_key(arg.meta.get("val")) in external for arg in node.all_input_nodes)):
            external.add(key)
            unsafe.add(key)
        parents = [arg for arg in node.all_input_nodes if isinstance(arg.meta.get("val"), torch.Tensor)
                   and _storage_key(arg.meta["val"]) == key]
        if (node.meta.get("ac_recomputed") and not parents and not is_view(node)) or (
                parents and all(arg in fresh for arg in parents)):
            fresh.add(node)
            continue
        groups.setdefault(key, []).append(node)
    for key, group in groups.items():
        if key in unsafe or not _group_is_safe(group):
            skipped["external_output_write_or_opaque"] += 1
        else:
            yield group


def _candidate(group, order):
    owner = group[0]
    if (_is_backward(owner) or is_view(owner) or _is_collective_or_wait(owner)
            or owner.target in (torch.ops.aten._unsafe_view.default, torch.ops.aten.lift.default)
            or getattr(owner.target, "namespace", None) != "aten"):
        return None
    info = _collect_offload_info(owner, order)
    if info is None or order[info.last_forward_use] + 1 >= order[info.first_bwd_consumer]:
        return None
    # Only replay single-base views. Replaying a shape-dependent tensor input
    # could extend another activation or parameter past its retirement.
    chain = {owner, *info.lifetime_views}
    if chain != {node for node in group if not _is_backward(node)}:
        return None
    for view in info.lifetime_views:
        if getattr(view.target, "namespace", None) != "aten":
            return None
        if not is_view(view) and view.target != torch.ops.aten._unsafe_view.default:
            return None
        if any(arg not in chain and isinstance(arg.meta.get("val"), torch.Tensor) for arg in view.all_input_nodes):
            return None
    return info


def _trace(graph, order, ranges, limit, skipped, device):
    trace = ActivationTrace(ops=[TraceOp(node.name) for node in order], memory_limit_bytes=limit)
    candidates = {}
    for group in _groups(graph, skipped):
        info = _candidate(group, order)
        if info is None:
            skipped["protected_or_no_gap"] += 1
            continue
        value = info.node.meta["val"]
        if device is not None and (value.device.type != device.type or
                                   (device.type != "cpu" and device.index is not None and value.device != device)):
            skipped["other_device"] += 1
            continue
        size = _bound(value, ranges)
        if not size:
            skipped["layout_or_unbounded"] += 1
            continue
        sid = order[info.node]
        candidates[sid] = info
        trace.storage_sizes[sid] = size
        start, end = order[info.last_forward_use], order[info.first_bwd_consumer]
        trace.ops[start].accesses.append(StorageAccess(start, sid, AccessKind.WRITE))
        trace.ops[end].accesses.append(StorageAccess(end, sid, AccessKind.READ))
    return trace, candidates


def _lower(graph, info, slot, order):
    value = info.node.meta["val"]
    first = info.first_bwd_consumer
    with graph.inserting_after(info.last_forward_use):
        host = graph.call_function(GRAPH_OFFLOAD, (info.node, slot))
    # Metadata construction must preserve the trace's singleton replay policy.
    with marked_input_context():
        host_value = value.to(device="cpu", copy=True)
    host.meta.update(_copy_meta(info.node), val=host_value, autograd_backward=False)
    with graph.inserting_after(host):
        retire = graph.call_function(GRAPH_RETIRE, (host, True))
    retire.meta["autograd_backward"] = False
    with graph.inserting_before(first):
        restored = graph.call_function(GRAPH_PREFETCH, (host, value.device))
        release = graph.call_function(GRAPH_RELEASE_HOST, (host, restored))
        wait = graph.call_function(GRAPH_WAIT, (restored,))
    restored.meta.update(_copy_meta(info.node), val=value, autograd_backward=True)
    release.meta["autograd_backward"] = wait.meta["autograd_backward"] = True
    _redirect_backward(graph, info, restored, first, order)


def guard_collectives(module: fx.GraphModule, plan: JointPlan) -> None:
    """Fence rank-local errors after FSDP has inserted the final launches."""
    launches = []
    boundaries = []
    # Input validation also runs independently on each rank.
    pending = True
    for node in module.graph.nodes:
        if is_collective(node):
            if pending:
                boundaries.append(len(launches))
                pending = False
            launches.append(node)
        elif node.target in (GRAPH_OFFLOAD, GRAPH_PREFETCH, GRAPH_WAIT, GRAPH_RELEASE_HOST, GRAPH_RETIRE):
            pending = True
    indices = plan.boundaries(len(launches), boundaries)
    for index in indices:
        launch = launches[index]
        with module.graph.inserting_before(launch):
            guard = module.graph.call_function(check_transfers)
        guard.meta["autograd_backward"] = _is_backward(launch)
    if indices:
        module.graph.lint()
        module.recompile()


class JointGraphAutoOffloadPass(GraphPass):
    """Plan after recomputation and before parameter sharding."""

    name = "joint_auto_offload"

    def run(self, graph_module: fx.GraphModule, pass_config: PassConfig, **kwargs: Any) -> fx.GraphModule:
        """Reserve complete planner-selected pairs before mutating the graph."""
        config = pass_config.auto_offload
        graph = graph_module.graph
        order = {node: index for index, node in enumerate(graph.nodes)}
        skipped = Counter()
        trace, candidates = _trace(graph, order, _ranges(kwargs.get("input_guards")),
                                   config.max_resident_activation_mb << 20, skipped, kwargs.get("offload_device"))
        schedule = PeakResidencyPlanner(enable_communication_masking=False).build(trace)
        device = kwargs.get("offload_device")
        if device is not None and device.index is None:
            device = next((x.device for x in kwargs.get("example_inputs", ())
                           if isinstance(x, torch.Tensor) and x.device.type == device.type), device)
        plan = JointPlan(config.max_offload_activation_mb << 20, device)
        # The schedule is in execution order. Under host pressure favor
        # larger payloads, breaking ties by time outside device memory.
        planned = [action.storage_id for actions in schedule.post.values() for action in actions
                   if action.kind == ResidencyActionType.COPY_D2H]

        def priority(sid):
            info = candidates[sid]
            return trace.storage_sizes[sid], order[info.first_bwd_consumer] - order[info.last_forward_use]

        selected = []
        for sid in sorted(planned, key=priority, reverse=True):
            if plan.reserve(candidates[sid].node.meta["val"], trace.storage_sizes[sid]):
                selected.append(sid)
            else:
                skipped["host_capacity"] += 1
        skipped["within_target"] = len(candidates) - len(selected) - skipped["host_capacity"]
        if skipped["host_capacity"]:
            _LOG.warning("Joint auto_offload kept %d planned intervals resident due to host capacity",
                         skipped["host_capacity"])
        for slot, sid in enumerate(selected):
            _lower(graph, candidates[sid], slot, order)
        if selected:
            graph.lint()
            graph_module.recompile()
        graph_module.meta["joint_auto_offload"] = plan
        _LOG.info("Joint auto_offload rank=%d candidates=%d selected=%d upper_bytes=%d excluded_by_reason=%s",
                  dist.get_rank() if dist.is_initialized() else 0, len(candidates), len(selected),
                  sum(trace.storage_sizes[sid] for sid in selected), dict(skipped))
        return graph_module
