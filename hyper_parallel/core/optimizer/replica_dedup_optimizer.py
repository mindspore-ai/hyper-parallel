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
"""One optimizer chain over HSDP replica-owned parameter intervals."""

import logging
from collections import defaultdict
from contextlib import nullcontext
from functools import partial
from typing import Any, Optional, Sequence, Union

import torch
import torch.distributed as dist
from torch import nn
from torch.optim import optimizer as torch_optimizer

from hyper_parallel.core.distributed_checkpoint.metadata import CHUNK_INFO, ChunkStorageMetadata, FlatChunkInfo
from hyper_parallel.core.distributed_checkpoint.ragged import _decompose_flat_interval
from hyper_parallel.core.distributed_checkpoint.utils import create_chunk_list_for_tensor
from hyper_parallel.core.dtensor.dtensor import DTensor
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.dtensor_compat import is_dtensor, to_local_if_dtensor
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.optimizer import (
    FP32_MAIN_PARAM_STATE_KEY, MIXED_PRECISION_OPTIMIZER_STATE_KEY, BaseDistributedOptimizer, ChainedOptimizer,
    MixedPrecisionOptimizer, defer_replica_planning,
)
from hyper_parallel.core.optimizer.optimizer_pipeline import OptimizerPipeline, has_step_hooks
from hyper_parallel.core.optimizer.parameter_views import OptimizerParameterViews, gradient_for_param
from hyper_parallel.core.optimizer.replica_dedup_planner import (
    OptimizerLeaf, ReplicaDedupConfig, ReplicaPlanner, Segment, Shard, ShardingPolicy, StateSpec,
    Window, check_agreement,
)
from hyper_parallel.high_availability.group_registry import is_recovery_enabled

logger = logging.getLogger(__name__)

_BatchKey = Union[str, tuple[str, int]]


def _adamw_states(group: dict, *, torch_step: bool = False) -> dict[str, StateSpec]:
    """Describe AdamW moments and any per-parameter step counter."""
    moment = StateSpec.like_parameter()
    states = {"exp_avg": moment, "exp_avg_sq": moment}
    if group.get("amsgrad"):
        states["max_exp_avg_sq"] = moment
    if torch_step:
        device = "parameter" if group.get("fused") or group.get("capturable") else "cpu"
        states["step"] = StateSpec.scalar_per_parameter(torch.float32, device)
    return states


def _sgd_states(group: dict) -> dict[str, StateSpec]:
    """Include momentum storage only for groups that use it."""
    return {"momentum_buffer": StateSpec.like_parameter()} if group.get("momentum") else {}


def _bind_muon_stage(leaf: Muon, worker: Muon) -> None:
    """Reuse shard shapes for the worker's subset of the logical Muon parameters."""
    worker.reset_optimizer_parameters(shard_metadata=leaf.shard_metadata)


def _prepare_muon(leaf: Muon, worker: Muon) -> None:
    """Refresh callbacks and communication options before each stage."""
    worker.statistics_callback = leaf.statistics_callback
    worker.overlap_shard_comm = leaf.overlap_shard_comm
    worker.reshape_fn = leaf.reshape_fn
    worker.ns_transform_fn = leaf.ns_transform_fn
    worker.zeropower_fn = leaf.zeropower_fn


# Exact types only. Subclasses can change the state schema or step semantics.
_BUILTIN_POLICIES = {
    Muon: ShardingPolicy(
        "whole", {"momentum_buffer": StateSpec.like_parameter()},
        supports_staged_step=True, group_step=True, bind_stage=_bind_muon_stage, prepare_stage=_prepare_muon,
    ),
    AdamW: ShardingPolicy("flat", _adamw_states, supports_staged_step=True, group_step=True),
    torch.optim.AdamW: ShardingPolicy(
        "flat", partial(_adamw_states, torch_step=True), supports_staged_step=True,
    ),
    torch.optim.SGD: ShardingPolicy("flat", _sgd_states, supports_staged_step=True),
}


class ReplicaSync:
    """Use one transfer plan for synchronous writeback, staged updates and DCP restore."""

    def __init__(self, batches: dict[_BatchKey, list[Window]], device: Optional[torch.device] = None) -> None:
        """Create an optional communication stream after fixing the collective order."""
        self.batches = batches
        self.device = device
        self.stream = None
        self.scratch = None
        if device is not None:
            self._verify_order()
            self.backend = torch.get_device_module(device)
            self.stream = self.backend.Stream(device=device)

    @property
    def overlap(self) -> bool:
        """Whether independent updates can submit work on a dedicated stream."""
        return self.stream is not None

    @staticmethod
    def _copy_segments(segments: list[Segment], buffer: torch.Tensor, pack: bool) -> None:
        """Pack model intervals into a flat buffer or unpack them into the model."""
        for part in segments:
            model = part.model_view()
            data = buffer.narrow(0, part.offset, part.length)
            if pack:
                data.copy_(model)
            else:
                model.copy_(data)

    def _verify_order(self) -> None:
        """Check that peers will submit the same sequence of replica transfers."""
        signatures = defaultdict(list)
        for name, transfers in self.batches.items():
            for op in transfers:
                if op.domain.group is None:
                    continue
                layout = [(owner, s.shard.name, s.start, s.length, s.offset)
                          for owner, parts in op.segments.items() for s in parts]
                signatures[op.domain.group].append((name, op.source, op.width, layout))
        for group, signature in signatures.items():
            check_agreement(group, signature, "replica transfer")

    @staticmethod
    def _write_back(parts: Sequence[Segment], target: Optional[torch.Tensor] = None) -> None:
        """Copy owned updates to model storage or the gather input buffer."""
        for part in parts:
            shard = part.shard
            if target is None and shard.param.dtype == shard.model.dtype:
                continue
            data = to_local_if_dtensor(shard.param).view(-1)
            source = data.narrow(0, part.start - shard.start, part.length)
            if target is None:
                part.model_view().copy_(source)
            else:
                # Convert owned masters directly into the send buffer. Unpack restores all model intervals.
                target.narrow(0, part.offset, part.length).copy_(source)

    def _buffer(self, op: Window, count: int, async_op: bool) -> torch.Tensor:
        """Reuse scratch storage on the communication stream and isolate synchronous transfers."""
        sample = next(op.parts()).shard.local
        if not async_op:
            # A restore may run on a different stream from the training scratch buffer.
            return sample.new_empty(count)
        size = count * sample.element_size()
        if self.scratch is None or self.scratch.numel() < size:
            self.scratch = sample.new_empty(size, dtype=torch.uint8)
        return self.scratch[:size].view(sample.dtype)

    def _broadcast(self, op: Window, async_op: bool) -> None:
        """Broadcast one owner's updates, packing only when multiple segments share a transfer."""
        domain = op.domain
        parts = op.segments[op.source]
        if len(parts) == 1:
            data = parts[0].model_view()
        else:
            data = self._buffer(op, op.width, async_op)
            if domain.rank == op.source:
                self._copy_segments(parts, data, True)
        work = dist.broadcast(data, src=domain.ranks[op.source], group=domain.group, async_op=async_op)
        if async_op:
            work.wait()
        if len(parts) > 1 and domain.rank != op.source:
            self._copy_segments(parts, data, False)

    def _all_gather(self, op: Window, async_op: bool) -> None:
        """Gather padded intervals and unpack the valid segments in logical replica order."""
        domain = op.domain
        buffer = self._buffer(op, op.width * (len(domain.ranks) + 1), async_op)
        source = buffer[:op.width].zero_()
        self._write_back(op.local_parts, source)
        output = buffer[op.width:]
        work = dist.all_gather_into_tensor(output, source, group=domain.group, async_op=async_op)
        if async_op:
            work.wait()
        for owner, parts in op.segments.items():
            actual = domain.gather_order[owner]
            self._copy_segments(parts, output.narrow(0, actual * op.width, op.width), False)

    def _communicate(self, op: Window, async_op: bool) -> None:
        """Apply local updates and submit the required replica transfer on the current stream."""
        if op.source is not None or op.domain.group is None:
            self._write_back(op.local_parts)
        if op.domain.group is None:
            return
        transfer = self._broadcast if op.source is not None else self._all_gather
        if async_op:
            transfer(op, True)
        else:
            label = "broadcast" if op.source is not None else "all_gather"
            with torch.profiler.record_function(f"optimizer.replica.{label}"):
                transfer(op, False)

    def submit(self, name: _BatchKey, *, synchronous: bool = False) -> None:
        """Submit one batch, forcing caller-stream execution for checkpoint restore."""
        async_op = self.overlap and not synchronous
        if async_op:
            self.stream.wait_stream(self.backend.current_stream(self.device))
        with self.backend.stream(self.stream) if async_op else nullcontext():
            for op in self.batches[name]:
                self._communicate(op, async_op)

    def finish(self) -> None:
        """Make staged writes visible to the caller before step returns."""
        if self.stream is not None:
            self.backend.current_stream(self.device).wait_stream(self.stream)


class ShardedOptimizer(MixedPrecisionOptimizer):
    """Retain model gradient semantics and synchronize only updated model-precision weights."""

    def __init__(self, chain: ChainedOptimizer, config: ReplicaDedupConfig,
                 fp32: bool, replica_groups: Optional[dict] = None, factories: Optional[dict] = None) -> None:
        """Bind the optimizer chain to final eager or deferred graph layouts."""
        if is_recovery_enabled():
            raise ValueError("Replica sharding requires DCP restart instead of live worker recovery")
        super().__init__(chain, chain.model)
        factories = factories or {}
        self.policies = {}
        for name, leaf in self.optimizers_dict.items():
            spec = factories.get(name)
            policy = spec.policy if spec is not None else _BUILTIN_POLICIES.get(type(leaf))
            if policy is None:
                raise ValueError(f"{name}: provide an explicit ShardingPolicy for {type(leaf).__name__}")
            self.policies[name] = policy
        self.config = config
        self.fp32 = fp32
        self._pending_binding = (replica_groups or {}, factories)
        self.shards = {}
        self.groups = {}
        self.replica_sync = None
        self._pipelines = {}
        self.layouts = None
        if chain.parameter_views is None:
            self.bind_parameter_layouts(None)

    @property
    def bound(self) -> bool:
        """Whether the final parameter layouts and replica transfers are ready."""
        return self.replica_sync is not None

    def _replica_limit(self) -> Optional[int]:
        """Read the compatibility hint once for the entire optimizer chain."""
        limit = None
        for leaf in self.chained_optimizers:
            if not isinstance(leaf, Muon) or leaf.hsdp_replica_count is None:
                continue
            count = leaf.hsdp_replica_count
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise ValueError("hsdp_replica_count must be a positive integer for replica sharding")
            if limit is not None and limit != count:
                raise ValueError("Muon leaves must agree on hsdp_replica_count")
            limit = count
        return limit

    def _shard(self, model: nn.Parameter, names: dict, keep_layout: bool) -> Shard:
        """Register one model parameter and resolve its optional graph view."""
        if model not in names:
            raise ValueError("Optimizer parameter is not registered on the model")
        if model in self.shards:
            raise ValueError(f"Duplicate optimizer parameter {names[model]}")
        binding = None
        if self.layouts is not None:
            binding = OptimizerParameterViews.make_binding(model, names[model], self.layouts, True, False)
        model.main_grad = getattr(model, "main_grad", None)
        shard = Shard(names[model], model, binding, keep_layout=keep_layout)
        self.shards[model] = shard
        return shard

    def _collect_shards(self, factories: dict[str, OptimizerLeaf]) -> None:
        """Collect logical groups for all leaves before validating the shared replica plan."""
        names = {p: n for n, p in self.model.named_parameters()}
        for name, leaf in self.optimizers_dict.items():
            if leaf.state:
                raise ValueError(f"{name}: bind a fresh optimizer before loading checkpoint state")
            if isinstance(leaf, torch.optim.AdamW) and any(g.get("differentiable") for g in leaf.param_groups):
                raise ValueError("Differentiable AdamW cannot use replica sharding")
            # A native Torch factory needs physical tensors even when an adapter owns whole parameters.
            spec = factories.get(name)
            keep_layout = isinstance(leaf, BaseDistributedOptimizer) or (
                spec is not None and spec.factory not in (torch.optim.AdamW, torch.optim.SGD)
            )
            self.groups[name] = [
                [self._shard(p, names, keep_layout) for p in group["params"]] for group in leaf.param_groups
            ]

    def _bind_leaf(self, name: str, planner: ReplicaPlanner, spec: Optional[OptimizerLeaf]) -> list[Window]:
        """Bind a leaf to its owned parameters and return its weight synchronization windows."""
        leaf = self.optimizers_dict[name]
        policy = self.policies[name]
        windows = []
        for group, entries in zip(leaf.param_groups, self.groups[name]):
            windows.extend(planner.plan(entries, policy.mode))
            group["params"] = [s.param for s in entries if s.param is not None]
        if spec is not None:
            expected = [[id(p) for p in group["params"]] for group in leaf.param_groups]
            leaf = spec.factory(leaf.param_groups)
            if not isinstance(leaf, torch.optim.Optimizer) or isinstance(leaf, Muon):
                raise TypeError("The policy factory must return an independent torch optimizer")
            actual = [[id(p) for p in group["params"]] for group in leaf.param_groups]
            if actual != expected:
                raise ValueError(f"{name}: factory changed the planned parameter groups")
            self.optimizers_dict[name] = leaf
        if policy.group_step:
            for group in leaf.param_groups:
                group.setdefault("step", 0)
        if isinstance(leaf, BaseDistributedOptimizer):
            leaf.reset_optimizer_parameters()
        return windows

    def bind_parameter_layouts(self, layouts: Optional[dict]) -> None:
        """Bind final graph shards once, keeping scheduler group objects stable."""
        if self.bound:
            if layouts is not self.layouts:
                raise RuntimeError("Optimizer layouts changed after binding")
            return
        self.layouts = layouts
        replica_groups, factories = self._pending_binding
        planner = ReplicaPlanner(self.config, self.fp32, replica_groups)
        self._collect_shards(factories)
        device = self._overlap_device() if self.config.overlap_dedup_gather else None
        planner.prepare(self.groups, self.policies, overlap=device is not None, replica_limit=self._replica_limit())
        windows_by_leaf = {
            name: self._bind_leaf(name, planner, factories.get(name)) for name in self.optimizers_dict
        }
        self.chained_optimizers[:] = self.optimizers_dict.values()
        self.param_groups = self.optimizer.param_groups
        batches = self._build_batches(windows_by_leaf, overlap=device is not None)
        self.replica_sync = ReplicaSync(batches, device)
        self._pending_binding = None
        if self.optimizer.parameter_views is not None:
            self.optimizer.parameter_views.bindings = [s.binding for s in self.shards.values() if s.binding is not None]
            self.optimizer.parameter_views.bound = True

    def _overlap_device(self) -> Optional[torch.device]:
        """Select the shared accelerator when staged writes cannot alias other parameters."""
        devices = {s.local.device for s in self.shards.values()}
        if (self.optimizer.parameter_views is not None or len(devices) != 1
                or next(iter(devices)).type not in ("cuda", "npu")
                or any(not policy.supports_staged_step for policy in self.policies.values())):
            logger.info("Replica overlap requires stage-safe optimizers on one eager accelerator. Using sync.")
            return None
        intervals = sorted((s.local.data_ptr(), s.local.nbytes) for s in self.shards.values() if s.local.numel())
        if any(ptr + size > start for (ptr, size), (start, _) in zip(intervals, intervals[1:])):
            logger.warning("Overlapping model storage requires synchronous replica updates.")
            return None
        return next(iter(devices))

    def _has_update_hooks(self) -> bool:
        """Detect callbacks that must see exactly one step per logical optimizer."""
        if (getattr(torch_optimizer, "_global_optimizer_pre_hooks", None)
                or getattr(torch_optimizer, "_global_optimizer_post_hooks", None)):
            return True
        return any(
            getattr(leaf, "post_update_fn", None) or getattr(leaf, "momentum_update_fn", None)
            or has_step_hooks(leaf)
            for leaf in self.chained_optimizers
        )

    def _build_batches(self, windows_by_leaf: dict, *, overlap: bool) -> dict[_BatchKey, list[Window]]:
        """Bind workers and finalize each stage's communication plan once."""
        batches = {}
        allow_stages = overlap and not self._has_update_hooks()
        for name, windows in windows_by_leaf.items():
            policy = self.policies[name]
            factory = self.optimizer.stage_factories.get(name)
            stages = [windows]
            if overlap:
                stages = ReplicaPlanner.plan_stages(
                    windows, self.groups[name], policy.mode, allow_stages and factory is not None
                )
            if len(stages) > 1:
                leaf = self.optimizers_dict[name]
                with defer_replica_planning():
                    pipeline = OptimizerPipeline(
                        leaf, factory, ReplicaPlanner.stage_parameters(stages), policy.prepare_stage
                    )
                for worker in pipeline.workers:
                    if policy.bind_stage is not None:
                        policy.bind_stage(leaf, worker)
                    elif isinstance(worker, BaseDistributedOptimizer):
                        worker.reset_optimizer_parameters()
                self._pipelines[name] = pipeline
                logger.info("Optimizer %s pipelines %d stages over %d windows", name, len(stages), len(windows))
            for index, stage in enumerate(stages):
                key = name if len(stages) == 1 else (name, index)
                batches[key] = ReplicaPlanner.broadcasts(stage) if policy.mode == "whole" else stage
        return batches

    def _require_bound(self) -> None:
        """Reject optimizer operations before the final layouts are available."""
        if not self.bound:
            raise RuntimeError("Sharded optimizer requires final parameter layouts")

    @torch.no_grad()
    def prepare_grads(self) -> None:
        """Slice already reduced and clipped gradients before promoting precision."""
        self._require_bound()
        views = self.optimizer.parameter_views
        if views is not None:
            for binding in views.bindings:
                if binding.model.data_ptr() != binding.storage_ptr:
                    raise RuntimeError(f"Graph parameter storage changed for {self.shards[binding.model].name}")
        for model, shard in self.shards.items():
            if shard.param is not None:
                grad = getattr(model, "main_grad", None)
                if grad is None:
                    grad = model.grad
                shard.param.grad = self._gradient(shard, grad) if grad is not None else None
            model.grad = None
            model.main_grad = None

    @staticmethod
    def _gradient(shard: Shard, grad: torch.Tensor) -> torch.Tensor:
        """Select the owned gradient interval or preserve the whole parameter layout."""
        local = to_local_if_dtensor(grad)
        if local.is_sparse:
            raise ValueError(f"{shard.name}: sparse gradients are unsupported")
        binding = shard.binding
        if binding is not None:
            local = binding.local_view(local)
        if local.shape != shard.local.shape or local.device != shard.local.device:
            raise ValueError(f"{shard.name}: gradient differs from local model layout")
        if shard.flat:
            return local.detach().reshape(-1).narrow(0, shard.start, shard.param.numel()).to(shard.param.dtype)
        if not is_dtensor(shard.param):
            return gradient_for_param(shard.param, local)
        if binding is not None and binding.layout is not None:
            grad = DTensor.from_local_with_layout(local, binding.layout, shape=binding.layout.tensor_shape)
        return gradient_for_param(shard.param, grad)

    def _sync_model_params(self, *, synchronous: bool = False) -> None:
        """Submit the complete plan in the same order as staged updates."""
        for key in self.replica_sync.batches:
            self.replica_sync.submit(key, synchronous=synchronous)
        if self.optimizer.parameter_views is not None:
            self.optimizer.parameter_views.clear_padding()

    @torch.no_grad()
    def step_with_ready_grads(self, closure: Any = None) -> None:
        """Advance each logical optimizer once and overlap completed stages with later updates."""
        self._require_bound()
        if closure is not None:
            raise ValueError("Sharded optimizers do not support closures")
        sync = self.replica_sync
        # Recheck hooks at each step. They can be registered after binding.
        try:
            if not sync.overlap or self._has_update_hooks():
                for leaf in self.chained_optimizers:
                    leaf.step()
                self._sync_model_params()
                return
            for name, leaf in self.optimizers_dict.items():
                pipeline = self._pipelines.get(name)
                if pipeline is not None:
                    pipeline.step(lambda index, key=name: sync.submit((key, index)))
                else:
                    leaf.step()
                    sync.submit(name)
        finally:
            # An exception in a later stage must also join earlier submissions.
            sync.finish()

    def step(self, closure: Any = None) -> None:
        """Update parameters and join replica writes on the calling stream."""
        if closure is not None:
            raise ValueError("Sharded optimizers do not support closures")
        self.prepare_grads()
        self.step_with_ready_grads()

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear both optimizer intersections and all original model gradients."""
        for leaf in self.chained_optimizers:
            leaf.zero_grad(set_to_none=set_to_none)
        for model in self.shards:
            for key in ("grad", "main_grad"):
                grad = getattr(model, key, None)
                if grad is not None and not set_to_none:
                    to_local_if_dtensor(grad).zero_()
                else:
                    setattr(model, key, None)
            if hasattr(model, "grad_added_to_main_grad"):
                model.grad_added_to_main_grad = False

    @torch.no_grad()
    def reload_model_params(self) -> None:
        """Refresh local masters after a weights-only restore."""
        if not self.bound:
            return
        for shard in self.shards.values():
            param = shard.param
            if param is None or param.dtype == shard.model.dtype:
                continue
            data = to_local_if_dtensor(param)
            data.view(-1).copy_(shard.local.view(-1).narrow(0, shard.start, data.numel()))

    @staticmethod
    def _allocate_state(shard: Shard, spec: StateSpec) -> torch.Tensor:
        """Allocate checkpoint storage for a lazily initialized state slot."""
        if spec.allocate is not None:
            return spec.allocate(shard)
        param = shard.param
        if spec.scalar:
            device = param.device if spec.device == "parameter" else spec.device
            return torch.zeros((), device=device, dtype=spec.dtype)
        return torch.zeros_like(param, dtype=spec.dtype or param.dtype)

    @staticmethod
    def _project_state(shard: Shard, value: torch.Tensor) -> torch.Tensor:
        """Describe local optimizer storage as chunks in the global model tensor."""
        data = to_local_if_dtensor(value).detach()
        chunks = create_chunk_list_for_tensor(shard.view)
        shape = tuple(shard.local.shape)
        if len(chunks) != 1 or tuple(chunks[0].sizes) != shape:
            raise ValueError(f"{shard.name}: expected one rectangular model shard, got {chunks}")
        if data.shape != to_local_if_dtensor(shard.param).shape:
            raise ValueError(f"{shard.name}: state shape differs from local optimizer parameter")
        origin = chunks[0].offsets
        if data.numel() == shard.local.numel():
            boxes = (chunks[0],)
        else:
            bounds = _decompose_flat_interval(shape, shard.start, shard.start + data.numel())
            boxes = tuple(ChunkStorageMetadata(tuple(a + b for a, b in zip(origin, offset)), size)
                          for offset, size in bounds)
        info = getattr(shard.view, CHUNK_INFO, None)
        global_shape = info.global_shape if info else tuple(shard.view.shape)
        setattr(data, CHUNK_INFO, FlatChunkInfo(boxes, global_shape, shard.replica_axis_size, shard.dedup_size))
        return data

    def _state_slots(self, shard: Shard, state: dict, schema: dict[str, StateSpec]) -> dict:
        """Validate and project one parameter's state, allocating temporary slots for lazy state."""
        if state and state.keys() != schema.keys():
            raise ValueError(f"{shard.name}: state fields {list(state)} differ from {list(schema)}")
        slots = {}
        for key, spec in schema.items():
            value = state[key] if state else self._allocate_state(shard, spec)
            if value.dtype != (spec.dtype or shard.param.dtype) or (spec.scalar and value.ndim != 0):
                raise ValueError(f"{shard.name}.{key}: state differs from declared schema")
            if spec.project is not None:
                tensor = spec.project(shard, value.detach())
                if tensor.shape != value.shape or not hasattr(tensor, CHUNK_INFO):
                    raise ValueError(f"{shard.name}.{key}: expected same-shape view with DCP chunk metadata")
                slots[key] = tensor
            else:
                slots[key] = value.detach() if spec.scalar else self._project_state(shard, value)
        return slots

    def state_dict(self) -> dict:
        """Create a local DCP view without populating lazy optimizer state or running a step."""
        self._require_bound()
        flat = self.optimizer.flatten
        result = {} if flat else {"state": {}, "param_groups": []}
        initialized, masters = {}, {}
        result["_hp_replica_state"] = {"version": 1, "initialized": initialized}
        for name, leaf in self.optimizers_dict.items():
            for group, entries in zip(leaf.param_groups, self.groups[name]):
                options = {k: v for k, v in group.items() if k != "params"}
                if not flat:
                    result["param_groups"].append(dict(options, params=[s.name for s in entries]))
                schema = self.policies[name].state_schema(group)
                for shard in entries:
                    if flat:
                        result.update({f"param_groups.{shard.name}.{k}": v for k, v in options.items()})
                    param = shard.param
                    if param is None:
                        continue
                    if param.dtype != shard.model.dtype:
                        masters[shard.name] = self._project_state(shard, param)
                    state = leaf.state.get(param, {})
                    initialized[shard.name] = bool(state)
                    slots = self._state_slots(shard, state, schema)
                    if flat:
                        result.update({f"state.{shard.name}.{k}": v for k, v in slots.items()})
                    elif slots:
                        result["state"][shard.name] = slots
        if masters:
            result[MIXED_PRECISION_OPTIMIZER_STATE_KEY] = {FP32_MAIN_PARAM_STATE_KEY: masters}
        return result

    @staticmethod
    def _restore_tensor(target: torch.Tensor, source: torch.Tensor, key: str) -> None:
        """Check dtype and local shape before restoring a checkpoint tensor."""
        local = to_local_if_dtensor(target)
        if source.dtype != local.dtype or source.shape != local.shape:
            raise ValueError(f"{key}: checkpoint shape or dtype does not match local storage")
        local.copy_(source)

    def load_template(self) -> dict:
        """Allocate a local DCP target without performing an optimizer step."""
        return self.state_dict()

    def _restore_group_options(
        self, state_dict: dict, name: str, index: int, group: dict, entries: list[Shard],
    ) -> None:
        """Restore group options before resolving the checkpoint's optimizer slot schema."""
        if self.optimizer.flatten:
            options = {k: state_dict[f"param_groups.{entries[0].name}.{k}"] for k in group if k != "params"}
        else:
            options = dict(state_dict["param_groups"][index])
            if options.pop("params") != [s.name for s in entries]:
                raise ValueError(f"{name}: checkpoint optimizer group {index} membership changed")
        group.update(options)

    def _restore_state_slots(
        self, state_dict: dict, shard: Shard, schema: dict[str, StateSpec], state: dict,
    ) -> None:
        """Restore a parameter's initialized state from a flat or nested checkpoint."""
        for key, spec in schema.items():
            fqn = f"state.{shard.name}.{key}"
            source = state_dict[fqn] if self.optimizer.flatten else state_dict["state"][shard.name][key]
            if key not in state:
                state[key] = self._allocate_state(shard, spec)
            self._restore_tensor(state[key], source, fqn)

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict) -> None:
        """Restore local optimizer slots and synchronize the model on the calling stream."""
        self._require_bound()
        manifest = state_dict.get("_hp_replica_state", {})
        if manifest.get("version", 1) != 1:
            raise ValueError("Unsupported replica optimizer checkpoint version")
        masters = state_dict.get(MIXED_PRECISION_OPTIMIZER_STATE_KEY, {}).get(FP32_MAIN_PARAM_STATE_KEY, {})
        for name, leaf in self.optimizers_dict.items():
            for index, (group, entries) in enumerate(zip(leaf.param_groups, self.groups[name])):
                if self.optimizer.flatten and not entries:
                    continue
                self._restore_group_options(state_dict, name, index, group, entries)
                schema = self.policies[name].state_schema(group)
                for shard in entries:
                    param = shard.param
                    if param is None:
                        continue
                    if param.dtype != shard.model.dtype:
                        if shard.name not in masters:
                            raise ValueError(f"{shard.name}: missing FP32 main parameter")
                        self._restore_tensor(param, masters[shard.name], shard.name)
                    if manifest and shard.name not in manifest.get("initialized", {}):
                        raise ValueError(f"{shard.name}: optimizer initialization flag is missing")
                    if not manifest.get("initialized", {}).get(shard.name, True) or not schema:
                        leaf.state.pop(param, None)
                        continue
                    self._restore_state_slots(state_dict, shard, schema, leaf.state[param])
        self._sync_model_params(synchronous=True)


def build_sharded_optimizer(
        model: nn.Module, leaves: dict[str, OptimizerLeaf], *, fp32_main_params: bool = False,
        replica_dedup: Optional[Union[ReplicaDedupConfig, dict]] = None, replica_groups: Optional[dict] = None,
) -> ShardedOptimizer:
    """Build a replica-sharded optimizer for an independent training loop.

    Pass named factories and logical parameter groups. Custom factories must
    declare their state schema and accept local groups with empty parameter
    lists. Supply replica_groups keyed by parameter or FQN for ambiguous meshes
    or local tensors. Gradients must already be synchronized before step().
    replica_dedup accepts a ReplicaDedupConfig or the matching Trainer mapping.
    Omit it for full replica groups and overlapped parameter synchronization.
    dedup_size selects the dense, expert and vocabulary group sizes independently.
    overlap_dedup_gather controls both Whole broadcasts and Flat all-gathers.
    bucket_size_mib limits the Flat output on each rank, including padding.
    """
    config = ReplicaDedupConfig() if replica_dedup is None else ReplicaDedupConfig.from_value(replica_dedup)
    if not config.enabled:
        raise ValueError("build_sharded_optimizer requires replica_dedup.enabled=True")
    if not leaves:
        raise ValueError("At least one optimizer leaf is required")
    factories = {key: leaf for key, leaf in leaves.items() if leaf.policy is not None}
    built = {}
    with defer_replica_planning():
        for key, leaf in leaves.items():
            if leaf.factory is Muon and leaf.policy is not None:
                raise ValueError("Muon requires its built-in whole-parameter adapter")
            groups = [dict(group, params=list(group["params"])) for group in leaf.groups]
            built[key] = torch.optim.Optimizer(groups, {}) if key in factories else leaf.factory(groups)
    chain = ChainedOptimizer(model, built, flatten=len(built) > 1,
                             stage_factories={key: leaf.factory for key, leaf in leaves.items()})
    return ShardedOptimizer(chain, config, fp32_main_params, replica_groups, factories)
