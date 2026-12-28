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

"""Muon optimizer with HSDP shard-group-aware communication."""

import math
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import partial
from itertools import chain, groupby
import logging
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist

from hyper_parallel.high_availability.group_registry import is_recovery_bootstrapping
from hyper_parallel.trainer.runtime.monitor.interface import report_statistics
from hyper_parallel.core.optimizer.optimizer import AsyncReplicateBroadcaster, BaseDistributedOptimizer
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.core.optimizer.sharding_category import (
    HSDPGroupAssignment,
    ParamShardMeta,
    build_owner_by_size,
)
from hyper_parallel.core.optimizer.muon_shard import (
    _comm_device_for_group,
    _debug_param_shard_metadata,
    build_pad_ns_inputs,
    build_param_shard_metadata_for_group,
    chunk_update_by_layout,
    fused_allgather_dtensor_params,
    get_or_alloc_buffer,
)

logger = logging.getLogger(__name__)


# Legacy: single-coefficient quintic NS (Keller Jordan / Moonlight).
# Same (a, b, c) applied every step; typically 5 steps.
_NS_LEGACY_COEFFS: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315)

# Asym5: 5-step asymmetric NS (dion). Each step uses different coefficients.
_NS_ASYM5_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


@dataclass
class NSInputTransform:
    """Prepared NS tensors and the callback that restores their updates."""

    tensors: List[torch.Tensor]
    restore: Callable[[List[torch.Tensor], torch.Tensor], None]


@dataclass(frozen=True)
class MuonPostUpdateContext:
    """Context supplied to an optional parameter post-update callback."""

    param_fqn: Optional[str]
    logical_shape: Tuple[int, ...]
    lr: float
    weight_decay: float
    step: int


@dataclass(frozen=True)
class _ShardBatch:
    """One batch and its original assignment boundary."""

    group_idx: int
    assignment: HSDPGroupAssignment
    params: List[torch.nn.Parameter]
    last_in_assignment: bool


_PackedShardUpdates = Dict[
    Tuple[int, ...], Tuple[torch.Tensor, List[Tuple[torch.nn.Parameter, int, int]]]
]
_AssignmentEntry = Tuple[int, HSDPGroupAssignment]
_ShardPipelineKey = Tuple[torch.device, Tuple[dist.ProcessGroup, ...], Tuple[dist.ProcessGroup, ...]]
_LocalQueueKey = Tuple[int, torch.device]
_LocalBatches = Deque[List[torch.nn.Parameter]]
_LocalWindowQuotas = Dict[_LocalQueueKey, Deque[int]]


@dataclass
class _ShardPipelineBuffers:
    """Reusable scratch allocated and consumed on the caller's compute stream."""

    gather: Dict = field(default_factory=dict)
    owner: Dict = field(default_factory=dict)
    broadcast: Dict = field(default_factory=dict)


@dataclass
class _BroadcastShardBatch:
    """Packed updates kept alive until the compute stream joins the broadcasts."""

    batch: _ShardBatch
    packed: _PackedShardUpdates
    works: List[dist.Work]


_MUON_ADVANCED_DEFAULTS: Dict[str, Any] = {
    "ns_coefficients": None,
    "ns_epsilon": 1e-10,
    "zeropower_fn": None,
    "momentum_update_fn": None,
    "reshape_fn": None,
    "ns_transform_fn": None,
    "post_update_fn": None,
    "zero_rms_scale_mode": "zero",
    "apply_lr_in_update": False,
    "overlap_shard_comm": False,
    "use_mega_muon": False,
}


@dataclass(frozen=True)
class _MuonAdvancedOptions:
    """Validated low-frequency Muon options."""

    ns_coefficients: Optional[Sequence[Tuple[float, float, float]]]
    ns_epsilon: float
    zeropower_fn: Optional[Callable[..., torch.Tensor]]
    momentum_update_fn: Optional[Callable[..., torch.Tensor]]
    reshape_fn: Optional[Callable[..., Any]]
    ns_transform_fn: Optional[Callable[..., Optional[NSInputTransform]]]
    post_update_fn: Optional[Callable[..., None]]
    zero_rms_scale_mode: str
    apply_lr_in_update: bool
    overlap_shard_comm: bool
    use_mega_muon: bool


def _resolve_muon_advanced_options(options: Dict[str, Any]) -> _MuonAdvancedOptions:
    """Validate and fill low-frequency Muon keyword options."""
    unknown = options.keys() - _MUON_ADVANCED_DEFAULTS.keys()
    if unknown:
        raise TypeError(f"Muon got unexpected keyword arguments: {', '.join(sorted(unknown))}")
    resolved = dict(_MUON_ADVANCED_DEFAULTS)
    resolved.update(options)
    return _MuonAdvancedOptions(**resolved)


_TransformNSState = Dict[str, Any]


def _resolve_ns_coefficients(
        steps: int,
        ns_variant: str = "asym5",
        ns_coefficients: Optional[Sequence[Tuple[float, float, float]]] = None,
) -> Tuple[Tuple[float, float, float], ...]:
    """Resolve the coefficient prefix shared by native NS and backend construction."""
    if ns_variant == "legacy":
        return (_NS_LEGACY_COEFFS,) * steps
    if ns_variant == "asym5":
        return _NS_ASYM5_COEFFS[:steps]
    if ns_variant == "custom":
        if ns_coefficients is None:
            raise ValueError("ns_coefficients must be provided when ns_variant='custom'")
        if steps > len(ns_coefficients):
            raise ValueError(
                f"ns_steps={steps} exceeds the {len(ns_coefficients)} provided coefficient groups"
            )
        return tuple(tuple(row) for row in ns_coefficients[:steps])
    raise ValueError(f"ns_variant must be 'legacy', 'asym5', or 'custom', got {ns_variant!r}")


def zeropower_via_newtonschulz5(
        ns_inputs: torch.Tensor,
        steps: int,
        ns_variant: str = "asym5",
        epsilon: float = 1e-10,
        ns_coefficients: Optional[Sequence[Tuple[float, float, float]]] = None,
) -> torch.Tensor:
    """Newton-Schulz orthogonalization with preallocated matmul buffers.

    Args:
        ns_inputs: Matrix or matrix batch to orthogonalize.
        steps: Requested iteration count; asym5 uses at most five iterations.
        ns_variant: Built-in legacy/asym5 schedule or an explicit custom schedule.
        epsilon: Normalization epsilon added to the input norm.
        ns_coefficients: Coefficient triples required by the custom variant.

    Returns:
        Orthogonalized updates with the input shape, dtype and device.
    """
    mat_x = ns_inputs
    transposed = ns_inputs.size(-2) > ns_inputs.size(-1)
    if transposed:
        mat_x = mat_x.mT

    # Normalize input before Newton-Schulz iteration.
    mat_x = mat_x / (mat_x.norm(dim=(-2, -1), keepdim=True) + epsilon)

    n_size = mat_x.size(-2)
    buf_a = torch.empty(mat_x.shape[:-2] + (n_size, n_size), dtype=mat_x.dtype, device=mat_x.device)
    buf_b = torch.empty_like(buf_a)
    buf_c = torch.empty(mat_x.shape, dtype=mat_x.dtype, device=mat_x.device)

    step_coeffs = _resolve_ns_coefficients(steps, ns_variant, ns_coefficients)

    for coeff_a, coeff_b, coeff_c in step_coeffs:
        torch.matmul(mat_x, mat_x.mT, out=buf_a)
        torch.matmul(buf_a, buf_a, out=buf_b)
        buf_a.mul_(coeff_b)
        buf_b.mul_(coeff_c)
        buf_a.add_(buf_b)
        torch.matmul(buf_a, mat_x, out=buf_c)
        mat_x.mul_(coeff_a).add_(buf_c)

    del buf_a, buf_b, buf_c

    if transposed:
        mat_x = mat_x.mT

    return mat_x


def compute_muon_slice_scale(
        slice_tensor: torch.Tensor,
        matched_adamw_rms: float,
        zero_rms_scale_mode: str = "zero",
) -> float:
    """Compute Muon scale from the logical matrix dims of a reshaped slice."""
    if not matched_adamw_rms:
        return 1.0 if zero_rms_scale_mode == "use_lr" else 0.0
    shape = tuple(slice_tensor.shape)
    if len(shape) == 3 and shape[1] == 1:
        logical_dims = (shape[0], shape[2])
    else:
        logical_dims = shape[-2:]
    return math.sqrt(max(logical_dims)) * matched_adamw_rms


class Muon(BaseDistributedOptimizer):
    """Muon optimizer with HSDP shard-group-aware Newton-Schulz orthogonalization.

    Implements the Muon optimizer which uses Newton-Schulz iteration for matrix
    orthogonalization of gradient updates, with HSDP-aware communication for
    sharded parameters.
    """

    ADDITIONAL_CONFIG_KEYS = set(_MUON_ADVANCED_DEFAULTS)

    def __init__(
            self,
            params: Any,
            lr: float = 2e-2,
            weight_decay: float = 0.1,
            matched_adamw_rms: float = 0.2,
            momentum: Union[float, List[float], Tuple[float, ...]] = 0.95,
            nesterov: bool = True,
            ns_steps: int = 5,
            ns_variant: str = "asym5",
            hsdp_replica_count: Optional[Union[int, Tuple[int, ...]]] = None,
            momentum_mode: str = "legacy",
            hsdp_batch_max_numel: Optional[int] = None,
            balance_shard_compute: bool = False,
            hsdp_batch_by_shape: bool = False,
            **advanced_options: Any,
    ) -> None:
        """Initialize Muon and build parameter-identity runtime caches.

        Args:
            params: Parameters or parameter groups optimized by Muon.
            lr: Learning rate.
            weight_decay: Decoupled weight-decay coefficient.
            matched_adamw_rms: RMS scale matched to an AdamW update.
            momentum: Momentum coefficient or coefficient pair.
            nesterov: Whether to use Nesterov momentum.
            ns_steps: Newton-Schulz iteration count.
            ns_variant: Newton-Schulz coefficient variant.
            ns_coefficients: Optional custom Newton-Schulz coefficients.
            ns_epsilon: Numerical stability term used during normalization.
            zeropower_fn: Optional ``fn(local_tensor, steps=ns_steps)`` override.
                Return a writable tensor with the same shape, dtype and device.
                The callback owns its coefficient schedule and epsilon; these
                group options are not forwarded. Recreate matching callback
                configuration when restoring an optimizer checkpoint.
            momentum_update_fn: Optional momentum update implementation override.
            reshape_fn: Optional logical-matrix reshape function.
            ns_transform_fn: Optional Newton-Schulz input transformation.
            post_update_fn: Optional callback applied after a parameter update.
            overlap_shard_comm: Overlap Muon computation with shard all-gather
                and update broadcast on a single CUDA or NPU shard axis.
                Distribute independent local batches evenly across communication
                windows for their group and device. Set consistently on all ranks.
                Reshape and NS transform callbacks may run in a different order
                across parameters. Custom momentum and post-update callbacks
                use the serial schedule.
            zero_rms_scale_mode: Scaling behavior when matched AdamW RMS is zero.
            apply_lr_in_update: Whether the update callback applies the learning rate.
            hsdp_replica_count: Optional optimizer-state replica group size.
            hsdp_batch_max_numel: Logical element limit per HSDP batch.
                Zero assigns owners over each entire communication group.
                None preserves the automatic limit.
            balance_shard_compute: Rotate Newton-Schulz work across homogeneous
                single-axis batches without changing optimizer state ownership.
                Set consistently on all ranks.
            hsdp_batch_by_shape: For single-axis NS groups without replicas,
                bucket equal shapes and dtypes together with at most one record
                per shard rank. Requires a positive logical element limit.
            momentum_mode: Momentum formula, either "legacy" or "vanilla".
                Both modes support distinct update and buffer coefficients.
        """
        if hsdp_batch_max_numel is not None and (
                isinstance(hsdp_batch_max_numel, bool)
                or not isinstance(hsdp_batch_max_numel, int)
                or hsdp_batch_max_numel < 0
        ):
            raise ValueError("hsdp_batch_max_numel must be a non-negative integer or None")
        self.hsdp_batch_max_numel = hsdp_batch_max_numel
        if not isinstance(balance_shard_compute, bool):
            raise TypeError("balance_shard_compute must be a bool")
        self.balance_shard_compute = balance_shard_compute
        if not isinstance(hsdp_batch_by_shape, bool):
            raise TypeError("hsdp_batch_by_shape must be a bool")
        if hsdp_batch_by_shape and not hsdp_batch_max_numel:
            raise ValueError("hsdp_batch_by_shape requires a positive hsdp_batch_max_numel")
        self.hsdp_batch_by_shape = hsdp_batch_by_shape
        self.statistics_callback = None
        advanced = _resolve_muon_advanced_options(advanced_options)
        if not isinstance(advanced.overlap_shard_comm, bool):
            raise TypeError("overlap_shard_comm must be a bool")
        if momentum_mode not in ("legacy", "vanilla"):
            raise ValueError(
                f"momentum_mode must be 'legacy' or 'vanilla', got {momentum_mode!r}"
            )
        if ns_variant not in ("legacy", "asym5", "custom"):
            raise ValueError(
                f"ns_variant must be 'legacy', 'asym5', or 'custom', got {ns_variant!r}"
            )
        if advanced.ns_epsilon < 0.0 or not math.isfinite(advanced.ns_epsilon):
            raise ValueError(f"ns_epsilon must be a finite non-negative value, got {advanced.ns_epsilon}")
        if advanced.zero_rms_scale_mode not in ("zero", "use_lr"):
            raise ValueError(
                "zero_rms_scale_mode must be 'zero' or 'use_lr', "
                f"got {advanced.zero_rms_scale_mode!r}"
            )
        normalized_coefficients = self._validate_ns_coefficients(
            ns_variant, ns_steps, advanced.ns_coefficients
        )
        if not isinstance(momentum, (list, tuple)):
            momentum = [momentum]
        if len(momentum) == 1:
            momentum = (momentum[0], momentum[0])
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "matched_adamw_rms": matched_adamw_rms,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "ns_variant": ns_variant,
            "ns_coefficients": normalized_coefficients,
            "ns_epsilon": advanced.ns_epsilon,
            "zero_rms_scale_mode": advanced.zero_rms_scale_mode,
            "apply_lr_in_update": advanced.apply_lr_in_update,
        }
        super().__init__(params, defaults, is_muon=True, hsdp_replica_count=hsdp_replica_count)
        self.reshape_fn = advanced.reshape_fn
        self.zeropower_fn = advanced.zeropower_fn
        self.momentum_update_fn = advanced.momentum_update_fn
        self._update_muon_momentum_mode = momentum_mode
        self.ns_transform_fn = advanced.ns_transform_fn
        self.post_update_fn = advanced.post_update_fn
        self.overlap_shard_comm = advanced.overlap_shard_comm
        self.use_mega_muon = advanced.use_mega_muon
        if not isinstance(self.use_mega_muon, bool):
            raise TypeError("use_mega_muon must be a bool")
        if self.use_mega_muon and not self.overlap_shard_comm:
            raise ValueError("MegaMuon transport requires overlap_shard_comm")
        self.reset_optimizer_parameters()

    def reset_optimizer_parameters(self) -> None:
        """Rebuild all parameter-identity caches from current param groups."""
        self._group_dtensor_by_mesh()
        if is_recovery_bootstrapping():
            # Peers are parked until communication rebuild. Shape collectives
            # must run on all workers from rebuild_recovery_state instead.
            self._param_shard_metadata = {}
        else:
            self._build_param_shard_metadata()
        if self.hsdp_replica_count is None:
            self.hsdp_replica_count = self._auto_deduce_replica_count()
        # Retain the original cache if graph binding has to roll back.
        self._split_sub_pg_cache = self._split_sub_pg_cache.copy()
        self._split_replicate_groups()
        self._build_hsdp_batch(max_batch_numel=self.hsdp_batch_max_numel)
        self._build_param_broadcast_info()
        self._classify_parameters_for_step()

    def rebuild_recovery_state(self) -> None:
        """Refresh shard shapes on every rank after existing groups are reinitialized."""
        self._build_param_shard_metadata()

    @staticmethod
    def _validate_ns_coefficients(
            ns_variant: str,
            ns_steps: int,
            ns_coefficients: Optional[Sequence[Tuple[float, float, float]]],
    ) -> Optional[Tuple[Tuple[float, float, float], ...]]:
        """Validate and normalize externally supplied Newton-Schulz coefficients."""
        if ns_variant != "custom":
            if ns_coefficients is not None:
                raise ValueError("ns_coefficients can only be provided when ns_variant='custom'")
            return None
        if not ns_coefficients:
            raise ValueError("ns_coefficients must be provided when ns_variant='custom'")
        if ns_steps > len(ns_coefficients):
            raise ValueError(
                f"ns_steps={ns_steps} exceeds the {len(ns_coefficients)} provided coefficient groups"
            )

        normalized = []
        for index, coefficients in enumerate(ns_coefficients):
            if len(coefficients) != 3:
                raise ValueError(
                    f"ns_coefficients[{index}] must contain exactly three values, got {coefficients!r}"
                )
            normalized_coefficients = tuple(float(value) for value in coefficients)
            if not all(math.isfinite(value) for value in normalized_coefficients):
                raise ValueError(f"ns_coefficients[{index}] must contain only finite values")
            normalized.append(normalized_coefficients)
        return tuple(normalized)

    def __str__(self) -> str:
        """Return the optimizer representation."""
        return super().__repr__()

    __repr__ = __str__

    @torch.no_grad()
    def step(
            self,
            closure: Optional[Callable[[], Any]] = None,
    ) -> Optional[float]:
        """Perform a single optimization step.

        De-duplication is controlled by the caller: ``param_to_ns_input`` should already contain only the owned
        params (via ``hsdp_assign.owned_params``). The caller is responsible for broadcasting the updated params to
        replica peers via ``AsyncReplicateBroadcaster.flush_group``.

        Args:
            closure: Optional callable that reevaluates the model and returns loss.

        Returns:
            The closure loss when provided, otherwise ``None``.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        broadcaster = AsyncReplicateBroadcaster(self)

        for group in self.param_groups:
            group['step'] = (group.get('step') or 0) + 1

        self._run_step_assignments(broadcaster)
        broadcaster.wait_all()
        return loss

    def _run_step_assignments(self, broadcaster: AsyncReplicateBroadcaster) -> None:
        """Submit shard and independent local batches in one schedule."""
        assignments: Iterable[_AssignmentEntry] = self._step_assignments()
        local_batches: Dict[_LocalQueueKey, _LocalBatches] = {}
        if self.overlap_shard_comm and self.momentum_update_fn is None and self.post_update_fn is None:
            assignments, local_batches = self._plan_overlap_batches(assignments)
        self._process_no_comm_params(local_batches)

        runs = groupby(assignments, self._shard_pipeline_key)
        shard_runs = {}
        quotas: _LocalWindowQuotas = {}
        if any(local_batches.values()):
            runs = [(key, list(run)) for key, run in runs]
            shard_runs, quotas = self._plan_local_overlap_windows(runs, local_batches)

        for run_idx, (key, run) in enumerate(runs):
            if key is None:
                for group_idx, assignment in run:
                    self._process_serial_assignment(group_idx, assignment, broadcaster)
            else:
                device, _, _ = key
                batches = iter(shard_runs[run_idx]) if run_idx in shard_runs else self._iter_shard_batches(run)
                self._process_shard_pipeline(batches, device, broadcaster, local_batches, quotas)
        for (group_idx, _), queue in local_batches.items():
            while queue:
                self._run_local_batch(group_idx, queue)

    def _plan_overlap_batches(
            self, assignments: Iterable[_AssignmentEntry],
    ) -> Tuple[List[_AssignmentEntry], Dict[_LocalQueueKey, _LocalBatches]]:
        """Extract updates that need neither shard collectives nor replica synchronization."""
        entries = list(assignments)
        queues: Dict[_LocalQueueKey, _LocalBatches] = {}
        for entry in entries:
            pipeline_key = self._shard_pipeline_key(entry)
            if pipeline_key is not None:
                queues.setdefault((entry[0], pipeline_key[0]), deque())

        remaining = []
        for group_idx, assignment in entries:
            if not assignment.is_shard and not assignment.is_replicated and assignment.owned_records:
                params = assignment.owned_params
                device = to_local_if_dtensor(params[0]).device
                queue = queues.get((group_idx, device))
                if queue is not None:
                    self._queue_local_batches(params, queue)
                    continue
            remaining.append((group_idx, assignment))
        return remaining, queues

    def _queue_local_batches(self, params: List[torch.nn.Parameter], queue: _LocalBatches) -> None:
        """Plan local work while keeping pending entries free of temporary tensors."""
        for shape_group in self._group_by_shape([param for param in params if param.grad is not None]).values():
            queue.extend(self._split_into_memory_safe_batches(shape_group, shard_size=1))

    def _plan_local_overlap_windows(
            self,
            runs: List[Tuple[Optional[_ShardPipelineKey], List[_AssignmentEntry]]],
            local_batches: Dict[_LocalQueueKey, _LocalBatches],
    ) -> Tuple[Dict[int, List[_ShardBatch]], _LocalWindowQuotas]:
        """Count each run's initial gather and each shard batch's broadcast."""
        shard_runs = {}
        counts = defaultdict(int)
        for run_idx, (key, run) in enumerate(runs):
            if key is None:
                continue
            device = key[0]
            batches = list(self._iter_shard_batches(run))
            shard_runs[run_idx] = batches
            if batches:
                counts[batches[0].group_idx, device] += 1
            for batch in batches:
                counts[batch.group_idx, device] += 1

        quotas = {}
        for key, windows in counts.items():
            num_local = len(local_batches.get(key, ()))
            if num_local:
                quotas[key] = deque(
                    (index + 1) * num_local // windows - index * num_local // windows
                    for index in range(windows)
                )
        return shard_runs, quotas

    def _process_no_comm_params(self, local_batches: Dict[_LocalQueueKey, _LocalBatches]) -> None:
        """Use the same local queue for parameters outside HSDP assignments."""
        no_comm_inputs = []
        for group_idx, group in enumerate(self.param_groups):
            info = self._hsdp_assignment_batches.get(group_idx)
            params = info.get("no_comm", []) if info else self.unshard_params_by_group.get(group_idx, [])
            if local_batches and params:
                eligible = defaultdict(list)
                eager = []
                for param in params:
                    device = to_local_if_dtensor(param).device
                    if (group_idx, device) in local_batches:
                        eligible[device].append(param)
                    else:
                        eager.append(param)
                for device, device_params in eligible.items():
                    self._queue_local_batches(device_params, local_batches[(group_idx, device)])
                params = eager
            no_comm_inputs.append(self._update_muon_momentum(group, params) if params else {})

        for group, ns_inputs in zip(self.param_groups, no_comm_inputs):
            if ns_inputs:
                self._process_unshard_params(group, ns_inputs)
                if self.post_update_fn is not None:
                    self._run_post_update_fn(group, ns_inputs.keys())

    def _run_local_batch(self, group_idx: int, queue: Optional[_LocalBatches]) -> None:
        """Submit one local batch on the caller's compute stream."""
        if queue:
            with torch.profiler.record_function("muon.pipeline.local_ns"):
                group = self.param_groups[group_idx]
                self._process_unshard_params(group, self._update_muon_momentum(group, queue.popleft()))

    def _run_local_window(
            self, group_idx: int, queue: Optional[_LocalBatches], quotas: Optional[Deque[int]],
    ) -> None:
        """Submit the local work allotted to this independent communication window."""
        if quotas:
            for _ in range(quotas.popleft()):
                self._run_local_batch(group_idx, queue)

    def _step_assignments(self) -> Iterator[_AssignmentEntry]:
        """Yield assignments in the original round-robin optimizer group order."""
        by_group = []
        for group_idx in range(len(self.param_groups)):
            batch_groups = self._hsdp_assignment_batches.get(group_idx, {}).get("batch_groups", [])
            by_group.append(list(chain.from_iterable(batch_group["sub_batches"] for batch_group in batch_groups)))
        for batch_idx in range(max(map(len, by_group), default=0)):
            for group_idx, assignments in enumerate(by_group):
                if batch_idx < len(assignments):
                    yield group_idx, assignments[batch_idx]

    def _process_serial_assignment(
            self, group_idx: int, assignment: HSDPGroupAssignment, broadcaster: AsyncReplicateBroadcaster,
            overlap_work: Optional[Callable[[], None]] = None,
    ) -> None:
        """Keep whole-assignment callback inputs and the serial shard path."""
        group = self.param_groups[group_idx]
        ns_inputs = self._update_muon_momentum(group, assignment.owned_params)
        if assignment.is_shard:
            self._process_shard_params(
                group, ns_inputs, [assignment], group_idx, buffer_cache={}, overlap_work=overlap_work,
            )
        elif ns_inputs:
            self._process_unshard_params(group, ns_inputs)
        if self.post_update_fn is not None:
            self._run_post_update_fn(group, ns_inputs.keys())
        broadcaster.flush_group(assignment)

    def _shard_pipeline_key(
            self, entry: Tuple[int, HSDPGroupAssignment],
    ) -> Optional[_ShardPipelineKey]:
        """Only look ahead across consecutive assignments with the same communication groups."""
        _, assignment = entry
        if not self.overlap_shard_comm or self.momentum_update_fn is not None or self.post_update_fn is not None:
            return None
        if not assignment.is_shard or len(assignment.shard_pgs) != 1 or not assignment.owned_records:
            return None
        pg = assignment.shard_pgs[0]
        if pg is None or dist.get_world_size(pg) <= 1:
            return None
        device = to_local_if_dtensor(assignment.owned_records[0].param).device
        if device.type not in ("cuda", "npu"):
            return None
        return device, assignment.shard_pgs, assignment.replicate_pgs

    def _iter_shard_batches(self, assignments: Iterable[Tuple[int, HSDPGroupAssignment]]) -> Iterator[_ShardBatch]:
        """Keep the serial shard batch membership and replica flush boundaries."""
        for group_idx, assignment in assignments:
            shard_size = dist.get_world_size(assignment.shard_pgs[0])
            batches = self._split_into_memory_safe_batches(assignment.owned_params, shard_size, shard_size)
            for batch_idx, params in enumerate(batches):
                yield _ShardBatch(group_idx, assignment, params, batch_idx == len(batches) - 1)

    def _prepare_shard_batch(
            self, batch: _ShardBatch, buffers: _ShardPipelineBuffers, while_gathering: Callable[[], None],
    ) -> Tuple[Dict[torch.nn.Parameter, torch.Tensor], Dict[torch.nn.Parameter, Tuple[int, ...]]]:
        """Pack on the caller stream and submit independent work before waiting for gather."""
        with torch.profiler.record_function("muon.pipeline.gather"):
            ns_inputs = self._update_muon_momentum(self.param_groups[batch.group_idx], batch.params)
            return self._gather_shard_inputs(
                batch.params, ns_inputs, batch.assignment, self._shard_compute_coord[batch.group_idx],
                buffer_cache=buffers.gather, fallback_dtype=torch.bfloat16,
                owner_buffer_cache=buffers.owner, overlap_work=while_gathering,
            )

    def _make_mega_muon_plan(self, batch: _ShardBatch):
        """Create a group-consistent owner plan for one equal-shard batch."""
        group, = batch.assignment.shard_pgs
        if not batch.params:
            return None
        shapes, axes = [], []
        for param in batch.params:
            meta = self._param_shard_metadata[param]
            if len(meta.stage_metas) != 1:
                return None
            stage, = meta.stage_metas
            if (len(set(stage.rank_shapes)) != 1 or any(size <= 0 for size in meta.local_shape)
                    or len(meta.global_shape) < 2
                    or meta.global_shape != tuple(
                        size * stage.shard_size if axis == stage.tensor_dim else size
                        for axis, size in enumerate(meta.local_shape)
                    )):
                return None
            shapes.append(meta.global_shape)
            axes.append(stage.tensor_dim)
        coordinates = self._shard_compute_coord[batch.group_idx]
        owner_by_param = {record.param: coordinates[record.index][0] for record in batch.assignment.owned_records}
        from hyper_multicore.experimental import MuonShardPlan  # pylint: disable=import-outside-toplevel
        return MuonShardPlan(group, shapes, [owner_by_param[p] for p in batch.params], axes,
                             contiguous_shards=all(axis == 0 for axis in axes))

    def _submit_mega_muon(self, pipeline, plan, batch: _ShardBatch, broadcaster, during_first_gather=None):
        """Use the existing Muon math and optimizer state with PR82's owner transport."""
        group = self.param_groups[batch.group_idx]
        inputs = self._update_muon_momentum(group, batch.params)
        device = to_local_if_dtensor(batch.params[0]).device
        shards = [
            inputs[p] if p in inputs else torch.zeros(shape, device=device, dtype=torch.bfloat16)
            for p, shape in zip(batch.params, plan.local_shapes)
        ]
        owner_params = [batch.params[index] for index in plan.owned]

        def compute(matrices):
            updates = self._compute_shard_updates(dict(zip(owner_params, matrices)), group, plan.size)
            return [updates[p] for p in owner_params]

        def apply(updates):
            self._apply_local_shard_updates(
                [to_local_if_dtensor(p.data) for p in batch.params], list(updates), group
            )
            if batch.last_in_assignment and batch.assignment.is_replicated:
                broadcaster.flush_group(batch.assignment)

        with torch.profiler.record_function("B77::megamuon_submit"):
            pipeline.submit(plan, shards, compute=compute, apply=apply,
                            during_first_gather=during_first_gather)

    def _process_shard_pipeline(
            self, batches: Iterator[_ShardBatch], device: torch.device, broadcaster: AsyncReplicateBroadcaster,
            local_batches: Dict[_LocalQueueKey, _LocalBatches],
            quotas: _LocalWindowQuotas,
    ) -> None:
        """Overlap each batch's NS with its neighbors' collectives using two in-flight batches."""
        if self.use_mega_muon:
            prepared = [(batch, self._make_mega_muon_plan(batch)) for batch in batches]
            if prepared and all(plan is not None for _, plan in prepared):
                from hyper_multicore.experimental import DistributedMegaMuon  # pylint: disable=import-outside-toplevel
                pipeline = DistributedMegaMuon(prepared[0][1].group, paired_exchange=True)
                try:
                    for batch, plan in prepared:
                        key = batch.group_idx, device
                        callback = partial(self._run_local_window, batch.group_idx,
                                           local_batches.get(key), quotas.get(key))
                        self._submit_mega_muon(pipeline, plan, batch, broadcaster, callback)
                    pipeline.finish()
                except Exception:
                    pipeline.abort()
                    raise
                return
            batches = iter(batch for batch, _ in prepared)
        first = next(batches)
        second = next(batches, None)
        if second is None:
            key = first.group_idx, device
            queue = local_batches.get(key)
            windows = quotas.get(key)
            overlap_work = partial(self._run_local_window, first.group_idx, queue, windows) if windows else None
            self._process_serial_assignment(first.group_idx, first.assignment, broadcaster, overlap_work)
            return

        buffers = _ShardPipelineBuffers()
        try:
            self._run_shard_pipeline(
                first, chain((second,), batches), broadcaster, local_batches, device, buffers, quotas,
            )
        except Exception:
            # Drain any partially submitted collective before releasing its scratch.
            getattr(torch, device.type).synchronize(device)
            raise

    def _run_shard_pipeline(
            self, batch: _ShardBatch, following_batches: Iterator[_ShardBatch], broadcaster: AsyncReplicateBroadcaster,
            local_batches: Dict[_LocalQueueKey, _LocalBatches], device: torch.device,
            buffers: _ShardPipelineBuffers, quotas: _LocalWindowQuotas,
    ) -> None:
        """Overlap process-group collectives with work on the caller's compute stream."""
        def run_local(group_idx: int) -> None:
            key = group_idx, device
            self._run_local_window(group_idx, local_batches.get(key), quotas.get(key))

        inputs, coords = self._prepare_shard_batch(batch, buffers, partial(run_local, batch.group_idx))
        pending = None

        def compute_and_broadcast() -> None:
            nonlocal pending
            pg = batch.assignment.shard_pgs[0]
            with torch.profiler.record_function("muon.pipeline.ns"):
                updates = self._compute_shard_updates(
                    inputs, self.param_groups[batch.group_idx], dist.get_world_size(pg),
                )

            if pending is not None:
                run_local(pending.batch.group_idx)
                self._apply_pipeline_batch(pending, broadcaster)

            # Apply has consumed the previous broadcast slot. Pack before the
            # next gather unpacks into the owner slot, which updates may alias.
            with torch.profiler.record_function("muon.pipeline.broadcast"):
                packed = self._pack_shard_updates(
                    batch.params, updates, coords, (dist.get_rank(pg),), device, buffers.broadcast,
                )
                works = self._launch_shard_axis_broadcasts(packed, pg, 0, ())
            pending = _BroadcastShardBatch(batch, packed, works)

        for following in following_batches:
            # Queue gather(i+1) before broadcast(i) on the same process group.
            # The callback consumes owner(i) while gather(i+1) is in flight.
            inputs, coords = self._prepare_shard_batch(following, buffers, compute_and_broadcast)
            batch = following
        compute_and_broadcast()
        run_local(batch.group_idx)
        self._apply_pipeline_batch(pending, broadcaster)

    def _apply_pipeline_batch(
            self, pending: _BroadcastShardBatch, broadcaster: AsyncReplicateBroadcaster,
    ) -> None:
        """Join the shard broadcasts on the caller stream before applying or reusing the slot."""
        batch = pending.batch
        with torch.profiler.record_function("muon.pipeline.apply"):
            for work in pending.works:
                work.wait()
            self._apply_shard_updates(pending.packed, self.param_groups[batch.group_idx], batch.assignment)
        if batch.last_in_assignment and batch.assignment.is_replicated:
            broadcaster.flush_group(batch.assignment)

    def _run_post_update_fn(
            self,
            group: Dict[str, Any],
            params: Iterable[torch.nn.Parameter],
    ) -> None:
        """Run the optional model callback on updated owner parameters before broadcast."""
        if self.post_update_fn is None:
            return
        context_values = {
            "lr": group["lr"],
            "weight_decay": group["weight_decay"],
            "step": group["step"],
        }
        for param in params:
            local_tensor = to_local_if_dtensor(param.data)
            context = MuonPostUpdateContext(
                param_fqn=getattr(param, "model_name", None),
                logical_shape=tuple(param.shape),
                **context_values,
            )
            self.post_update_fn(param, local_tensor, context)

    def _split_hsdp_records(self, hsdp_group: Any, max_batch_numel: int) -> List[List[Dict]]:
        """Avoid mixing projection shapes or assigning multiple matrices to one NS rank."""
        if (not self.hsdp_batch_by_shape or hsdp_group.replicate_pgs or len(hsdp_group.shard_pgs) != 1
                or hsdp_group.shard_pgs[0] is None or not hsdp_group.layout_spec.is_last2d_sharded):
            return super()._split_hsdp_records(hsdp_group, max_batch_numel)
        shard_size = dist.get_world_size(hsdp_group.shard_pgs[0])
        if shard_size <= 1:
            return super()._split_hsdp_records(hsdp_group, max_batch_numel)

        lanes = defaultdict(list)
        for record in hsdp_group.records:
            lanes[(tuple(record.param.shape), record.param.dtype)].append(record)
        batches = []
        for records in sorted(lanes.values(), key=lambda lane: -lane[0].param.numel()):
            # A record is indivisible even when it alone exceeds the requested bound.
            numel = max(1, records[0].param.numel())
            width = min(shard_size, max(1, max_batch_numel // numel))
            for start in range(0, len(records), width):
                batches.append([{"record": record, "hsdp_group": hsdp_group}
                                for record in records[start:start + width]])
        return batches

    def _assign_shard_compute(
            self, assignments: List[HSDPGroupAssignment],
    ) -> Dict[int, Tuple[int, ...]]:
        """Assign NS work separately from the replica owners of optimizer state."""
        owners = {}
        counts = defaultdict(int)
        lanes = defaultdict(list)
        for assignment in assignments:
            sizes, _, groups, _ = self._get_shard_info(assignment)
            records = assignment.owned_records
            mapping = build_owner_by_size(records=records, replicate_sizes=sizes)
            owners.update(mapping)
            if (not self.balance_shard_compute or len(sizes) != 1 or sizes[0] <= 1
                    or assignment.is_replicated or not mapping):
                continue
            shapes = {(tuple(r.param.shape), r.param.dtype) for r in records if r.index in mapping}
            if len(shapes) == 1:
                # Keep separate lanes even if a tail bucket was sorted after another shape.
                key = (groups[0], shapes.pop())
                lanes[key].append((sizes[0], mapping))

        # Start each shape at the previous shape's end to spread partial batches.
        # Rotating all coordinates together preserves per-batch owner uniqueness.
        for (group, _), batches in lanes.items():
            for width, mapping in batches:
                offset = counts[group]
                for index, (rank,) in mapping.items():
                    owners[index] = ((rank + offset) % width,)
                counts[group] += len(mapping)
        return owners

    def _classify_parameters_for_step(self) -> None:
        """Classify params by whether the last two dims are sharded.

        unshard: run Newton-Schulz locally.
        shard: all-gather before Newton-Schulz.

        Reads from self._hsdp_assignment_batches which is organized by batch.
        """
        self.unshard_params_by_group: Dict[int, List] = {}
        self.shard_params_by_group: Dict[int, List] = {}
        self.shard_assignments_by_group: Dict[int, List[HSDPGroupAssignment]] = {}
        # Per group: record.index -> shard coord that computes NS.
        self._shard_compute_coord: Dict[int, Dict[int, Tuple[int, ...]]] = {}

        for group_idx, group in enumerate(self.param_groups):
            assignment_info = self._hsdp_assignment_batches.get(group_idx)

            unshard_params = []
            shard_hsdp_assignments: List[HSDPGroupAssignment] = []

            if assignment_info:
                unshard_params.extend(assignment_info["no_comm"])
                for bg in assignment_info["batch_groups"]:
                    for hsdp_assign in bg["sub_batches"]:
                        if hsdp_assign.is_shard:
                            shard_hsdp_assignments.append(hsdp_assign)
                        else:
                            unshard_params.extend(hsdp_assign.owned_params)
            else:
                unshard_params.extend(group["params"])

            # Shard params only include locally owned params; replica ownership is enforced at apply time.
            shard_params = [p for a in shard_hsdp_assignments for p in a.owned_params]

            self._shard_compute_coord[group_idx] = self._assign_shard_compute(shard_hsdp_assignments)

            self.unshard_params_by_group[group_idx] = unshard_params
            self.shard_assignments_by_group[group_idx] = shard_hsdp_assignments
            self.shard_params_by_group[group_idx] = shard_params

    @staticmethod
    def _update_muon_momentum_foreach(
            grads: List[torch.Tensor],
            bufs: List[torch.Tensor],
            momentum1: float,
            momentum2: float,
            nesterov: bool,
            mode: str,
    ) -> List[torch.Tensor]:
        """Apply the built-in momentum formula in homogeneous foreach regions."""
        if mode not in ("vanilla", "legacy"):
            raise ValueError(
                "Muon._update_muon_momentum_mode must be 'vanilla' or 'legacy', "
                f"got {mode!r}"
            )

        # NPU mixed-dtype foreach may round BF16 differently from homogeneous
        # calls. Swap and HSDP can change list boundaries, so keep each foreach
        # region homogeneous while preserving the original parameter order.
        foreach_groups = defaultdict(list)
        for index, (grad, buffer) in enumerate(zip(grads, bufs)):
            key = (grad.device, grad.dtype, buffer.device, buffer.dtype)
            foreach_groups[key].append(index)

        local_us = list(grads)
        # PyTorch exposes foreach operators only through underscore-prefixed APIs.
        # pylint: disable=protected-access
        for indices in foreach_groups.values():
            grouped_grads = [grads[index] for index in indices]
            grouped_bufs = [bufs[index] for index in indices]
            if mode == "vanilla":
                # Match vanilla Muon while folding Nesterov into one lerp.
                update_momentum = momentum1 ** 2 if nesterov else momentum1
                grouped_us = torch._foreach_lerp(grouped_grads, grouped_bufs, weight=update_momentum)
                torch._foreach_lerp_(grouped_bufs, grouped_grads, weight=1 - momentum2)
            else:
                grouped_us = torch._foreach_add(grouped_grads, grouped_bufs, alpha=momentum1)
                torch._foreach_mul_(grouped_bufs, momentum2)
                torch._foreach_add_(grouped_bufs, grouped_grads)
                if nesterov:
                    torch._foreach_mul_(grouped_us, momentum1)
                    torch._foreach_add_(grouped_us, grouped_grads)
            for index, update in zip(indices, grouped_us):
                local_us[index] = update
        # pylint: enable=protected-access
        return local_us

    def _update_muon_momentum(
            self,
            group: Dict[str, Any],
            params: List[torch.Tensor],
    ) -> Dict[torch.nn.Parameter, torch.Tensor]:
        """Compute first-order momentum and return bfloat16 NS inputs."""
        momentum = group["momentum"]
        if not isinstance(momentum, (list, tuple)):
            momentum = [momentum]
        if len(momentum) == 1:
            momentum = (momentum[0], momentum[0])
        momentum1, momentum2 = momentum
        # Pre-filter params with valid grads and ensure momentum buffers exist
        valid_params = []
        grads = []
        bufs = []
        for p in params:
            g = p.grad
            if g is None:
                continue
            if "momentum_buffer" not in self.state[p]:
                self.state[p]["momentum_buffer"] = torch.zeros_like(g)
            valid_params.append(p)
            grads.append(g)
            bufs.append(self.state[p]["momentum_buffer"])

        if not valid_params:
            return {}

        grads = [to_local_if_dtensor(grad) for grad in grads]
        bufs = [to_local_if_dtensor(buffer) for buffer in bufs]
        if self.momentum_update_fn is not None:
            custom_updates = list(self.momentum_update_fn(grads, bufs, momentum1, momentum2, group["nesterov"]))
            if len(custom_updates) != len(valid_params):
                raise ValueError(
                    "momentum_update_fn must return one update tensor per input gradient, "
                    f"got {len(custom_updates)} updates for {len(valid_params)} gradients"
                )
            custom_updates = [update.to(torch.bfloat16) for update in custom_updates]
            param_updates = dict(zip(valid_params, custom_updates))
            return param_updates

        local_us = self._update_muon_momentum_foreach(
            grads,
            bufs,
            momentum1,
            momentum2,
            group["nesterov"],
            self._update_muon_momentum_mode,
        )

        local_us = [
            update if update.dtype == torch.bfloat16 else update.to(torch.bfloat16)
            for update in local_us
        ]

        param_updates = dict(zip(valid_params, local_us))
        return param_updates

    def _process_unshard_params(
            self,
            group: Dict[str, Any],
            param_to_ns_input: Dict[torch.nn.Parameter, torch.Tensor],
    ) -> None:
        """Process un-sharded params: shape-group -> memory-batch -> NS -> local update."""
        lr = group["lr"]
        weight_decay = group["weight_decay"]

        # empty params are not processed in muon, for uneven shard
        param_to_ns_input = {
            p: ns_input for p, ns_input in param_to_ns_input.items() if ns_input.numel() > 0
        }
        if not param_to_ns_input:
            return

        shape_groups = self._group_by_shape(list(param_to_ns_input.keys()))
        for _, p_list in shape_groups.items():
            safe_batches = self._split_into_memory_safe_batches(p_list, shard_size=1)

            for sub_batch in safe_batches:
                updates_dict = self._compute_batched_ns_updates(
                    sub_batch, param_to_ns_input, group, no_shard=True
                )

                local_params = [to_local_if_dtensor(p.data) for p in sub_batch]
                local_updates = [updates_dict[p].view(lp.shape) for p, lp in zip(sub_batch, local_params)]

                if weight_decay != 0.0:
                    # pylint: disable=protected-access
                    torch._foreach_mul_(local_params, 1 - lr * weight_decay)
                # pylint: disable=protected-access
                apply_alpha = 1.0 if group["apply_lr_in_update"] else -lr
                torch._foreach_add_(local_params, local_updates, alpha=apply_alpha)

    def _gather_and_compute_shard_updates(
            self,
            valid_params: List[torch.nn.Parameter],
            param_to_ns_input: Dict[torch.nn.Parameter, torch.Tensor],
            hsdp_assign: HSDPGroupAssignment,
            shard_compute_coord: Dict[int, Tuple[int, ...]],
            group: Dict[str, Any],
            buffer_cache: Optional[Dict],
            overlap_work: Optional[Callable[[], None]] = None,
    ) -> Tuple[
        Dict[torch.nn.Parameter, torch.Tensor],
        Dict[torch.nn.Parameter, Tuple[int, ...]],
    ]:
        """Gather NS inputs and compute updates for locally-assigned shard params.

        Returns:
            (my_updates, param_compute_coord) for this HSDP assignment.
        """
        # Gradient-free ranks must match their peers' BF16 NS payload and padding,
        # including when a single pipeline batch falls back to this serial path.
        gathered_inputs, compute_coords = self._gather_shard_inputs(
            valid_params, param_to_ns_input, hsdp_assign, shard_compute_coord, buffer_cache,
            fallback_dtype=torch.bfloat16, overlap_work=overlap_work,
        )
        shard_size = self._get_shard_info(hsdp_assign)[-1]
        return self._compute_shard_updates(gathered_inputs, group, shard_size), compute_coords

    def _gather_shard_inputs(
            self,
            params: List[torch.nn.Parameter],
            param_to_ns_input: Dict[torch.nn.Parameter, torch.Tensor],
            hsdp_assign: HSDPGroupAssignment,
            shard_compute_coord: Dict[int, Tuple[int, ...]],
            buffer_cache: Optional[Dict],
            fallback_dtype: Optional[torch.dtype] = None,
            overlap_work: Optional[Callable[[], None]] = None,
            owner_buffer_cache: Optional[Dict] = None,
    ) -> Tuple[Dict[torch.nn.Parameter, torch.Tensor], Dict[torch.nn.Parameter, Tuple[int, ...]]]:
        """Gather a fused buffer and retain only locally assigned NS inputs."""
        shard_sizes, local_coords, shard_pgs, _ = self._get_shard_info(hsdp_assign)
        param_to_index = {record.param: record.index for record in hsdp_assign.owned_records}
        param_compute_coord: Dict[torch.nn.Parameter, Tuple[int, ...]] = {}
        my_indices: set = set()

        for idx, p in enumerate(params):
            p_index = param_to_index[p]
            compute_coord = shard_compute_coord.get(p_index, (0,) * len(shard_sizes))
            param_compute_coord[p] = compute_coord
            if compute_coord == local_coords:
                my_indices.add(idx)

        local_inputs = build_pad_ns_inputs(
            params,
            param_to_ns_input,
            self._param_shard_metadata,
            fallback_dtype=fallback_dtype,
        )
        param_shard_metadata = [self._param_shard_metadata.get(p) for p in params]
        gathered_list = fused_allgather_dtensor_params(
            local_inputs, shard_pgs, hsdp_assign.layout_spec,
            param_shard_metadata=param_shard_metadata,
            buffer_cache=buffer_cache,
            keep_indices=my_indices,
            while_gathering=overlap_work,
            owner_buffer_cache=owner_buffer_cache,
        )
        return {p: full_input for p, full_input in zip(params, gathered_list)
                if full_input is not None}, param_compute_coord

    def _compute_shard_updates(
            self,
            gathered_inputs: Dict[torch.nn.Parameter, torch.Tensor],
            group: Dict[str, Any],
            shard_size: int,
    ) -> Dict[torch.nn.Parameter, torch.Tensor]:
        """Use the same NS shape groups for serial and overlapping shard batches."""
        my_updates: Dict[torch.nn.Parameter, torch.Tensor] = {}
        for params in self._group_by_shape(list(gathered_inputs)).values():
            for batch in self._split_into_memory_safe_batches(params, shard_size=shard_size):
                updates = self._compute_batched_ns_updates(batch, gathered_inputs, group)
                my_updates.update(updates)
        return my_updates

    def _process_shard_params(
            self,
            group: Dict[str, Any],
            param_to_ns_input: Dict[torch.nn.Parameter, torch.Tensor],
            hsdp_assignments: List[HSDPGroupAssignment],
            group_idx: int,
            buffer_cache: Optional[Dict] = None,
            overlap_work: Optional[Callable[[], None]] = None,
    ) -> None:
        """Process sharded params with greedy shard-group compute assignment."""
        shard_compute_coord = self._shard_compute_coord.get(group_idx, {})

        for hsdp_assign in hsdp_assignments:
            owned_params = hsdp_assign.owned_params
            # Communication membership is static per assignment. Ranks with empty
            # local shards still participate via build_pad_ns_inputs().
            valid_params = owned_params

            shard_sizes, _, shard_pgs, total_shard_size = self._get_shard_info(hsdp_assign)

            # uneven shard check
            shard_pgs_rank = []
            for pg in shard_pgs:
                pg_rank = torch.distributed.get_process_group_ranks(pg)
                shard_pgs_rank.append(pg_rank)

            for p in valid_params:
                if tuple(p.shape)[0] % shard_sizes[0] != 0:
                    logger.debug_rank0(
                        "[hyper-optimizer uneven-shard] p %s placement %s device_mesh %s "
                        "local_shape %s global_shape %s pg_rank %s shard_sizes %s",
                        getattr(p, "model_name", None),
                        p.placements,
                        p.device_mesh,
                        p.to_local().shape,
                        p.shape,
                        shard_pgs_rank,
                        shard_sizes,
                    )

            if valid_params:
                safe_batches = self._split_into_memory_safe_batches(
                    valid_params, shard_size=total_shard_size, min_batch_size=total_shard_size
                )
                for sub_batch in safe_batches:
                    my_updates, param_compute_coord = self._gather_and_compute_shard_updates(
                        sub_batch, param_to_ns_input, hsdp_assign,
                        shard_compute_coord, group, buffer_cache, overlap_work,
                    )

                    self._fused_broadcast_and_apply(
                        sub_batch, my_updates, param_compute_coord,
                        group, hsdp_assign, overlap_work,
                    )

    def _group_by_shape(
            self,
            params: List[torch.nn.Parameter],
    ) -> Dict[tuple, List[torch.nn.Parameter]]:
        """Group parameters by their last-2-dim shape (A, B) for batched NS.

        [1024, 1024], [1024, 1, 1024], and [3, 1024, 1024] all map to
        key (1024, 1024) for maximum batch merging.
        """
        groups = defaultdict(list)

        for p in params:
            shape = getattr(p, "logical_expert_shape", tuple(p.shape))
            core_shape = self._shape_to_core_shape(shape)
            groups[core_shape].append(p)

        return groups

    @staticmethod
    def _shape_to_core_shape(shape: Tuple[int, ...]) -> Tuple[int, int]:
        if len(shape) == 2:
            return (shape[0], shape[1])
        if len(shape) == 3 and shape[1] == 1:
            return (shape[0], shape[2])
        if len(shape) >= 3:
            return (shape[-2], shape[-1])
        raise ValueError('1D parameters are not supported in Muon')

    @staticmethod
    def _logical_ns_input(param: torch.nn.Parameter, ns_input: torch.Tensor) -> torch.Tensor:
        """Return complete expert matrices from this EP lane's flat Muon input."""
        expert_shape = getattr(param, "logical_expert_shape", None)
        return ns_input if expert_shape is None else ns_input.view(-1, *expert_shape[-2:])

    def _reshape_ns_input(
            self,
            param: torch.nn.Parameter,
            ns_input: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Return the contiguous NS input and any reshape views used for NS."""
        working_input = ns_input if ns_input.is_contiguous() else ns_input.contiguous()
        logical_input = self._logical_ns_input(param, working_input)
        if self.reshape_fn is None:
            return working_input, [logical_input]

        param_fqn = param.model_name
        if param_fqn is None:
            return working_input, [logical_input]

        reshaped_inputs = list(self.reshape_fn(param_fqn, logical_input))
        if not reshaped_inputs:
            return working_input, [logical_input]

        if reshaped_inputs[0].shape != logical_input.shape:
            logger.info_rank0(
                "Reshape %s from %s to %s",
                param_fqn,
                logical_input.shape,
                reshaped_inputs[0].shape,
            )

        for reshaped_input in reshaped_inputs:
            if reshaped_input.untyped_storage() is not working_input.untyped_storage():
                raise ValueError("reshape_fn must return views that share storage with the working NS input tensor")

        return working_input, reshaped_inputs

    def _prepare_ns_transform(
            self,
            param: torch.nn.Parameter,
            ns_input: torch.Tensor,
    ) -> Tuple[torch.Tensor, NSInputTransform]:
        """Route one parameter through custom, zero-copy, or identity NS preparation."""
        working_input = ns_input if ns_input.is_contiguous() else ns_input.contiguous()
        param_fqn = getattr(param, "model_name", None)
        if self.ns_transform_fn is not None and param_fqn is not None:
            logical_input = self._logical_ns_input(param, working_input)
            transform = self.ns_transform_fn(param_fqn, logical_input)
            if transform is not None:
                self._validate_ns_transform(transform, logical_input)
                return logical_input, transform

        _, reshaped_inputs = self._reshape_ns_input(param, working_input)

        def restore_view_updates(updates: List[torch.Tensor], output: torch.Tensor) -> None:
            """Write reshaped NS updates back into the views and the working input.

            Args:
                updates: Reshaped Newton-Schulz updates.
                output: Working buffer receiving the final update.
            """
            for reshaped_input, update in zip(reshaped_inputs, updates):
                reshaped_input.copy_(update.contiguous().view_as(reshaped_input))
            if output.untyped_storage() is not working_input.untyped_storage():
                output.copy_(working_input)

        return working_input, NSInputTransform(tensors=reshaped_inputs, restore=restore_view_updates)

    @staticmethod
    def _validate_ns_transform(transform: NSInputTransform, working_input: torch.Tensor) -> None:
        """Validate a model-provided reversible NS transform."""
        if not isinstance(transform, NSInputTransform):
            raise ValueError(
                "ns_transform_fn must return NSInputTransform or None, "
                f"got {type(transform).__name__}"
            )
        if not transform.tensors:
            raise ValueError("NSInputTransform.tensors must not be empty")
        for index, tensor in enumerate(transform.tensors):
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"NSInputTransform.tensors[{index}] must be a torch.Tensor")
            if tensor.device != working_input.device:
                raise ValueError("NSInputTransform tensors must be on the same device as the NS input")
            if tensor.dtype != working_input.dtype:
                raise ValueError("NSInputTransform tensors must have the same dtype as the NS input")
            if tensor.dim() < 2:
                raise ValueError("NSInputTransform tensors must have at least two dimensions")
        if not callable(transform.restore):
            raise ValueError("NSInputTransform.restore must be callable")

    def _compute_batched_ns_outputs_for_tensors(
            self,
            tensor_list: List[torch.Tensor],
            ns_steps: int,
            ns_variant: str = "asym5",
            ns_coefficients: Optional[Sequence[Tuple[float, float, float]]] = None,
            ns_epsilon: float = 1e-10,
    ) -> List[torch.Tensor]:
        """Run batched NS on mixed-shape tensors and restore their original shapes."""

        if not tensor_list:
            return []

        state = {"inputs_3d": [], "slice_sizes": [], "shapes_info": [], "restored_updates": [], "current_idx": 0}

        for tensor in tensor_list:
            origin_shape = tuple(tensor.shape)
            is_conv = False

            if len(origin_shape) == 2:
                inp_3d = tensor.unsqueeze(0)
                n_dim = 1
            elif len(origin_shape) == 3 and origin_shape[1] == 1:
                inp_3d = tensor.squeeze(1).unsqueeze(0)
                is_conv = True
                n_dim = 1
            elif len(origin_shape) == 3:
                inp_3d = tensor
                n_dim = origin_shape[0]
            else:
                inp_3d = tensor.reshape(-1, origin_shape[-2], origin_shape[-1])
                n_dim = inp_3d.shape[0]

            state["inputs_3d"].append(inp_3d)
            state["slice_sizes"].append(n_dim)
            state["shapes_info"].append((origin_shape, is_conv))

        merged_input = torch.cat(state["inputs_3d"], dim=0)

        if merged_input.shape[0] == 1:
            merged_input = merged_input.squeeze(0)

        if self.zeropower_fn is None:
            merged_update = zeropower_via_newtonschulz5(
                merged_input,
                steps=ns_steps,
                ns_variant=ns_variant,
                epsilon=ns_epsilon,
                ns_coefficients=ns_coefficients,
            )
        else:
            merged_update = self.zeropower_fn(merged_input, steps=ns_steps)

        report_statistics("ns_norm", self, values=merged_update, tensors=tensor_list, sizes=state["slice_sizes"])

        if merged_input.dim() == 2:
            merged_update = merged_update.unsqueeze(0)
        del merged_input

        for n_dim, (origin_shape, is_conv) in zip(state["slice_sizes"], state["shapes_info"]):
            update = merged_update[state["current_idx"]:state["current_idx"] + n_dim]
            state["current_idx"] += n_dim

            if is_conv:
                update = update.squeeze(0).unsqueeze(1)
            elif len(origin_shape) == 2:
                update = update.squeeze(0)
            elif len(origin_shape) >= 4:
                update = update.reshape(origin_shape)

            state["restored_updates"].append(update)

        del merged_update
        return state["restored_updates"]

    def _split_into_memory_safe_batches(
            self,
            p_list: List[torch.nn.Parameter],
            shard_size: int = 1,
            min_batch_size: int = 1,
    ) -> List[List[torch.nn.Parameter]]:
        """Split parameters into memory-safe batches to prevent OOM during NS.

        The per-batch element limit is scaled down by shard_size to account
        for the memory amplification from allgather. Sharded paths prioritize
        filling the compute-owner ranks before applying this soft limit.
        """
        max_numel_per_batch = 512 * 1024 * 1024 // shard_size
        min_batch_size = max(1, min_batch_size)

        batches = []
        current_batch = []
        current_count = 0

        for p in p_list:
            p_count = p.numel()
            if (
                    len(current_batch) >= min_batch_size
                    and current_count + p_count > max_numel_per_batch
            ):
                batches.append(current_batch)
                current_batch = [p]
                current_count = p_count
            else:
                current_batch.append(p)
                current_count += p_count

        if current_batch:
            batches.append(current_batch)

        return batches

    def _compute_batched_ns_updates(
            self,
            p_list: List[torch.nn.Parameter],
            ns_inputs: Dict[torch.nn.Parameter, torch.Tensor],
            group: Dict[str, Any],
            no_shard: bool = False
    ) -> Dict[torch.nn.Parameter, torch.Tensor]:
        """Route batched NS through the native or reversible-transform path."""
        if self.ns_transform_fn is None:
            return self._compute_batched_ns_updates_fast(p_list, ns_inputs, group, no_shard)
        return self._compute_batched_ns_updates_with_transform(p_list, ns_inputs, group, no_shard)

    @staticmethod
    def _ns_storage_shape(
            param: torch.nn.Parameter, no_shard: bool, local_shape: Optional[Tuple[int, ...]] = None,
    ) -> Tuple[int, ...]:
        """Select the physical shape for restoring the Newton-Schulz output."""
        expert_shape = getattr(param, "logical_expert_shape", None)
        if expert_shape is not None:
            return (-1, expert_shape[-1])
        if no_shard:
            return tuple(to_local_if_dtensor(param.data).shape if local_shape is None else local_shape)
        return tuple(param.shape)

    def _compute_batched_ns_updates_fast(
            self,
            p_list: List[torch.nn.Parameter],
            ns_inputs: Dict[torch.nn.Parameter, torch.Tensor],
            group: Dict[str, Any],
            no_shard: bool = False,
    ) -> Dict[torch.nn.Parameter, torch.Tensor]:
        """Compute native reshape/view NS updates without transform bookkeeping."""
        if not p_list:
            return {}
        state = {"reshape_groups": defaultdict(list), "origin_shapes": {}, "working_inputs": {}, "restored": {}}
        for param in p_list:
            state["origin_shapes"][param] = self._ns_storage_shape(
                param, no_shard, getattr(param, "local_shape", None)
            )
            working_input, reshaped_inputs = self._reshape_ns_input(
                param, ns_inputs[param].view(state["origin_shapes"][param])
            )
            report_statistics("ns_inputs", self, parameter=param, tensors=reshaped_inputs)
            state["working_inputs"][param] = working_input
            for reshaped_input in reshaped_inputs:
                state["reshape_groups"][self._shape_to_core_shape(tuple(reshaped_input.shape))].append(
                    reshaped_input
                )
        for tensor_list in state["reshape_groups"].values():
            updates = self._compute_batched_ns_outputs_for_tensors(
                tensor_list, group["ns_steps"], group["ns_variant"], group["ns_coefficients"], group["ns_epsilon"]
            )
            for reshaped_input, update in zip(tensor_list, updates):
                scale = compute_muon_slice_scale(
                    update, group["matched_adamw_rms"], zero_rms_scale_mode=group["zero_rms_scale_mode"]
                )
                if group["apply_lr_in_update"]:
                    scale *= -group["lr"]
                update.mul_(scale)
                reshaped_input.copy_(update.contiguous().view_as(reshaped_input))

        for param in p_list:
            update = ns_inputs[param].view(state["origin_shapes"][param])
            working_input = state["working_inputs"][param]
            if working_input.untyped_storage() is not update.untyped_storage():
                update.copy_(working_input)
            state["restored"][param] = update
        return state["restored"]

    def _compute_batched_ns_updates_with_transform(
            self,
            p_list: List[torch.nn.Parameter],
            ns_inputs: Dict[torch.nn.Parameter, torch.Tensor],
            group: Dict[str, Any],
            no_shard: bool = False,
    ) -> Dict[torch.nn.Parameter, torch.Tensor]:
        """Batched Newton-Schulz update for mixed 2D / Conv3D / 3D parameters.

        Normalizes all inputs to 3D, concatenates along dim 0, runs a single
        NS iteration, then slices results back to original shapes.

        """

        if not p_list:
            return {}

        state: _TransformNSState = {
            "reshape_groups": defaultdict(list),
            "origin_shapes": {},
            "working_inputs": {},
            "transforms": {},
            "transform_updates": [],
            "restored": {},
        }

        for p in p_list:
            state["origin_shapes"][p] = self._ns_storage_shape(p, no_shard)
            prepared = self._prepare_ns_transform(p, ns_inputs[p].view(state["origin_shapes"][p]))
            report_statistics("ns_inputs", self, parameter=p, tensors=prepared[1].tensors)
            state["working_inputs"][p] = prepared[0]
            state["transforms"][p] = prepared[1]
            state["transform_updates"].append([None] * len(prepared[1].tensors))

            for tensor_index, transformed_input in enumerate(prepared[1].tensors):
                state["reshape_groups"][self._shape_to_core_shape(tuple(transformed_input.shape))].append(
                    (transformed_input, len(state["transform_updates"]) - 1, tensor_index)
                )

        for tensor_records in state["reshape_groups"].values():
            reshaped_updates = self._compute_batched_ns_outputs_for_tensors(
                [record[0] for record in tensor_records],
                group["ns_steps"],
                ns_variant=group["ns_variant"],
                ns_coefficients=group["ns_coefficients"],
                ns_epsilon=group["ns_epsilon"],
            )

            # Scale updates.
            for record, reshaped_update in zip(tensor_records, reshaped_updates):
                slice_scale = compute_muon_slice_scale(
                    reshaped_update,
                    group["matched_adamw_rms"],
                    zero_rms_scale_mode=group["zero_rms_scale_mode"],
                )

                if group["apply_lr_in_update"]:
                    slice_scale *= -group["lr"]
                reshaped_update.mul_(slice_scale)
                state["transform_updates"][record[1]][record[2]] = reshaped_update

        for p, reshaped_updates in zip(p_list, state["transform_updates"]):

            if any(update is None for update in reshaped_updates):
                raise RuntimeError("Missing Newton-Schulz update for a transformed input")
            state["transforms"][p].restore(reshaped_updates, state["working_inputs"][p])

        for p in p_list:
            reshaped_update = ns_inputs[p].view(state["origin_shapes"][p])
            if state["working_inputs"][p].untyped_storage() is not reshaped_update.untyped_storage():
                reshaped_update.copy_(state["working_inputs"][p].view_as(reshaped_update))
            state["restored"][p] = reshaped_update

        return state["restored"]

    def _fused_broadcast_and_apply(
            self,
            valid_params: List[torch.nn.Parameter],
            my_updates: Dict[torch.nn.Parameter, torch.Tensor],
            param_compute_coord: Dict[torch.nn.Parameter, Tuple[int, ...]],
            group: Dict[str, Any],
            hsdp_assign: HSDPGroupAssignment,
            overlap_work: Optional[Callable[[], None]] = None,
    ) -> None:
        """Fused broadcast and apply for shard-group updates."""
        shard_sizes, local_coords, shard_pgs, total_shard_size = self._get_shard_info(hsdp_assign)
        local_device = to_local_if_dtensor(valid_params[0].data).device
        first_pg = next((pg for pg in shard_pgs if pg is not None), None)
        comm_device = _comm_device_for_group(first_pg, local_device)
        packed = self._pack_shard_updates(valid_params, my_updates, param_compute_coord, local_coords, comm_device)
        if total_shard_size > 1:
            self._batched_relay_broadcast(packed, shard_pgs, shard_sizes, local_coords, overlap_work)
        self._apply_shard_updates(packed, group, hsdp_assign)

    def _pack_shard_updates(
            self,
            params: List[torch.nn.Parameter],
            my_updates: Dict[torch.nn.Parameter, torch.Tensor],
            param_compute_coord: Dict[torch.nn.Parameter, Tuple[int, ...]],
            local_coords: Tuple[int, ...],
            device: torch.device,
            buffer_cache: Optional[Dict] = None,
    ) -> _PackedShardUpdates:
        """Pack BF16 updates into one aligned buffer per compute owner."""
        coord_groups: Dict[Tuple[int, ...], List[torch.nn.Parameter]] = defaultdict(list)
        for p in params:
            coord_groups[param_compute_coord[p]].append(p)

        alignment_elements = 256  # 512 bytes in BF16
        offsets_by_coord = {}
        sizes = []
        for coord, coord_params in coord_groups.items():
            param_offsets = []
            total_padded_numel = 0
            for p in coord_params:
                metadata = self._param_shard_metadata.get(p)
                actual_numel = p.numel() if metadata is None else metadata.global_numel
                padded_numel = ((actual_numel + alignment_elements - 1) // alignment_elements) * alignment_elements
                param_offsets.append((p, total_padded_numel, actual_numel, padded_numel))
                total_padded_numel += padded_numel

            offsets_by_coord[coord] = param_offsets
            sizes.append(total_padded_numel)

        if buffer_cache is None:
            buffers = (torch.empty(size, dtype=torch.bfloat16, device=device) for size in sizes)
        else:
            total_size = sum(sizes)
            buffer = get_or_alloc_buffer(buffer_cache, device, total_size, torch.bfloat16, device)
            buffers = buffer[:total_size].split(sizes)

        packed: _PackedShardUpdates = {}
        for (coord, param_offsets), pack_buffer in zip(offsets_by_coord.items(), buffers):
            if coord == local_coords:
                for p, offset, actual_numel, padded_numel in param_offsets:
                    update = my_updates[p]
                    pack_buffer[offset:offset + actual_numel].view(update.shape).copy_(update)
                    if padded_numel > actual_numel:
                        pack_buffer[offset + actual_numel:offset + padded_numel].zero_()
            packed[coord] = pack_buffer, [(p, offset, count) for p, offset, count, _ in param_offsets]
        return packed

    def _apply_shard_updates(
            self, packed: _PackedShardUpdates, group: Dict[str, Any], hsdp_assign: HSDPGroupAssignment,
    ) -> None:
        """Apply the local shard of each update after its broadcast completes."""
        all_local_params: List[torch.Tensor] = []
        all_update_shards: List[torch.Tensor] = []
        for pack_buffer, param_offsets in packed.values():
            for p, offset, actual_numel in param_offsets:
                metadata = self._param_shard_metadata.get(p)
                gather_shape = tuple(p.shape) if metadata is None else metadata.global_shape
                full_update = pack_buffer[offset:offset + actual_numel].view(gather_shape)
                update_to_apply = chunk_update_by_layout(full_update, p, hsdp_assign.layout_spec, metadata)

                local_param = to_local_if_dtensor(p.data)
                all_local_params.append(local_param)
                if update_to_apply.device != local_param.device:
                    # CPU offload: updates were broadcast on the accelerator
                    # while the parameter local lives on host.
                    update_to_apply = update_to_apply.to(local_param.device)
                all_update_shards.append(update_to_apply.view(local_param.shape))

        self._apply_local_shard_updates(all_local_params, all_update_shards, group)

    @staticmethod
    def _apply_local_shard_updates(local_params, update_shards, group) -> None:
        """Apply the local updates from either shard transport."""
        if not local_params:
            return
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        if weight_decay != 0.0:
            coeff = 1.0 - lr * weight_decay
            # pylint: disable=protected-access
            torch._foreach_mul_(local_params, coeff)

        # Slice-wise Muon scaling has already been applied during NS postprocess.
        # pylint: disable=protected-access
        apply_alpha = 1.0 if group["apply_lr_in_update"] else -lr
        torch._foreach_add_(local_params, update_shards, alpha=apply_alpha)

    def _build_param_shard_metadata(self) -> None:
        """Build shard metadata once during optimizer init."""
        self._param_shard_metadata: Dict[torch.nn.Parameter, ParamShardMeta] = {}

        for _, hsdp_groups in self._hsdp_grouping.values():
            for hsdp_group in hsdp_groups:
                if hsdp_group.layout_spec is None or not hsdp_group.layout_spec.shard_axes:
                    continue
                group_param_to_meta = build_param_shard_metadata_for_group(hsdp_group)
                for param, shard_meta in group_param_to_meta.items():
                    self._param_shard_metadata[param] = shard_meta
                _debug_param_shard_metadata(hsdp_group, group_param_to_meta)

    @staticmethod
    def _get_shard_info(
            hsdp_assign: HSDPGroupAssignment,
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[dist.ProcessGroup, ...], int]:
        """Extract shard topology from HSDPGroupAssignment.

        Returns:
            shard_sizes: Size of each shard mesh dimension.
            local_coords: Current rank's coordinate in each shard mesh dim.
            shard_pgs: ProcessGroup for each shard mesh dim.
            total_shard_size: Product of all shard_sizes.
        """
        shard_pgs = hsdp_assign.shard_pgs
        shard_sizes = tuple(
            dist.get_world_size(pg) if pg is not None else 1
            for pg in shard_pgs
        )
        local_coords = tuple(
            dist.get_rank(pg) if pg is not None else 0
            for pg in shard_pgs
        )
        total_shard_size = 1
        for s in shard_sizes:
            total_shard_size *= s

        return shard_sizes, local_coords, shard_pgs, total_shard_size

    @classmethod
    def _batched_relay_broadcast(
            cls,
            packed: _PackedShardUpdates,
            shard_pgs: Tuple[dist.ProcessGroup, ...],
            shard_sizes: Tuple[int, ...],
            local_coords: Tuple[int, ...],
            overlap_work: Optional[Callable[[], None]] = None,
    ) -> None:
        """
        Batched asynchronous multi-dimensional relay broadcast.
        By operating asynchronously within each dimension, we eliminate CPU overhead bubbles
        while strictly preserving the multidimensional relay dependency.
        """
        for dim_idx, pg in enumerate(shard_pgs):
            if pg is None or shard_sizes[dim_idx] <= 1:
                continue

            works = cls._launch_shard_axis_broadcasts(packed, pg, dim_idx, local_coords[dim_idx + 1:])
            try:
                if works and overlap_work is not None:
                    overlap_work()
            finally:
                for work in works:
                    work.wait()

    @staticmethod
    def _launch_shard_axis_broadcasts(
            packed: _PackedShardUpdates,
            pg: dist.ProcessGroup,
            dim_idx: int,
            downstream_coords: Tuple[int, ...],
    ) -> List[dist.Work]:
        """Submit the buffers whose source is present on this relay axis."""
        works = []
        for coord, (tensor, _) in packed.items():
            if coord[dim_idx + 1:] != downstream_coords:
                continue
            src = dist.get_global_rank(pg, coord[dim_idx])
            work = dist.broadcast(tensor, src=src, group=pg, async_op=True)
            if work is not None:
                works.append(work)
        return works
