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
import os
from collections.abc import Callable, Iterable
from collections import defaultdict
from dataclasses import dataclass
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist

from hyper_parallel.high_availability.group_registry import is_recovery_bootstrapping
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
    fused_allgather_dtensor_params_async,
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
            zero_rms_scale_mode: Scaling behavior when matched AdamW RMS is zero.
            apply_lr_in_update: Whether the update callback applies the learning rate.
            hsdp_replica_count: Optional optimizer-state replica group size.
            momentum_mode: Momentum formula, either "legacy" or "vanilla".
                Both modes support distinct update and buffer coefficients.
        """
        advanced = _resolve_muon_advanced_options(advanced_options)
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
        self._build_hsdp_batch()
        self._build_param_broadcast_info()
        self._classify_parameters_for_step()

        self._muon_a2a_enabled = os.environ.get("MUON_A2A", "0") == "1"
        self._muon_ag_pipeline_enabled = os.environ.get("MUON_AG_PIPELINE", "0") == "1"

    def _check_a2a_eligible(
            self,
            valid_params: List[torch.nn.Parameter],
            shard_sizes: Tuple[int, ...],
            total_shard_size: int,
    ) -> Optional[int]:
        """Return the shard dim eligible for a sliced all-to-all relay.

        Mirrors every fallback condition in :meth:`_sliced_alltoall_relay` so
        an assignment never bails mid-relay; a ``None`` result means the
        caller must use the legacy broadcast relay.

        Args:
            valid_params: Parameters of one shard assignment.
            shard_sizes: Size of each shard mesh dimension.
            total_shard_size: Product of ``shard_sizes``.

        Returns:
            The single active shard dim index, or ``None`` when the A2A
            relay is disabled or the layout is not eligible.
        """
        if not self._muon_a2a_enabled or total_shard_size <= 1 or not valid_params:
            return None
        eff_dims = [i for i, s in enumerate(shard_sizes) if s > 1]
        if len(eff_dims) != 1:
            return None
        dim_idx = eff_dims[0]
        for p in valid_params:
            meta = self._param_shard_metadata.get(p)
            if meta is None or dim_idx >= len(meta.stage_metas):
                return None
            stage = meta.stage_metas[dim_idx]
            splits = tuple(int(s) for s in stage.split_sizes)
            if len(splits) != shard_sizes[dim_idx]:
                return None
            if stage.tensor_dim >= len(tuple(p.shape)):
                return None
        return dim_idx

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

        num_groups = len(self.param_groups)

        for group in self.param_groups:
            group['step'] = (group.get('step') or 0) + 1

        # Compute momentum only for no-comm params upfront.
        no_comm_ns: Dict[int, Dict] = {}
        for group_idx in range(num_groups):
            info = self._hsdp_assignment_batches.get(group_idx)
            if not info:
                # No HSDP info — all params are no_comm.
                unshard_params = self.unshard_params_by_group.get(group_idx, [])
                no_comm_ns[group_idx] = self._update_muon_momentum(
                    self.param_groups[group_idx], unshard_params
                )
            else:
                no_comm_params = info.get("no_comm", [])
                if no_comm_params:
                    no_comm_ns[group_idx] = self._update_muon_momentum(
                        self.param_groups[group_idx], no_comm_params
                    )
                else:
                    no_comm_ns[group_idx] = {}

        # Process no-comm params.
        for group_idx in range(num_groups):
            if no_comm_ns[group_idx]:
                group = self.param_groups[group_idx]
                self._process_unshard_params(group, no_comm_ns[group_idx])
                if self.post_update_fn is not None:
                    self._run_post_update_fn(group, no_comm_ns[group_idx].keys())

        # Flatten nested batch into a linear schedule.
        group_linear_batches: Dict[int, List[HSDPGroupAssignment]] = {}
        max_num_batches = 0
        for group_idx in range(num_groups):
            info = self._hsdp_assignment_batches.get(group_idx)
            linear_batches = []
            if info:
                for bg in info.get("batch_groups", []):
                    linear_batches.extend(bg.get("sub_batches", []))
            group_linear_batches[group_idx] = linear_batches
            max_num_batches = max(max_num_batches, len(linear_batches))

        # Process batches: compute momentum per-batch for owned params only (HSDP de-duplication).
        _pl_on = self._muon_ag_pipeline_enabled
        if not _pl_on:
            for batch_idx in range(max_num_batches):
                for group_idx in range(num_groups):
                    linear_batches = group_linear_batches[group_idx]
                    if batch_idx >= len(linear_batches):
                        continue

                    hsdp_assign = linear_batches[batch_idx]
                    group = self.param_groups[group_idx]

                    # Compute momentum for this assignment's owned params only.
                    ns_inputs = self._update_muon_momentum(group, hsdp_assign.owned_params)
                    if not hsdp_assign.is_shard:
                        if ns_inputs:
                            self._process_unshard_params(group, ns_inputs)
                    else:
                        self._process_shard_params(
                            group, ns_inputs, [hsdp_assign], group_idx,
                            buffer_cache={},
                        )
                    if self.post_update_fn is not None:
                        self._run_post_update_fn(group, ns_inputs.keys())

                    # Flush broadcasts after each assignment.
                    broadcaster.flush_group(hsdp_assign)
        else:
            # MUON_AG_PIPELINE: flatten the (batch, group) schedule in the
            # same iteration order, then run a lookahead-1 pipeline over
            # shard assignments: fire the next assignment's NS-input
            # all-gather while the current one's NS/relay runs. Non-shard
            # assignments and empty shard assignments keep the legacy inline
            # path. Momentum is per-param independent, so firing the next
            # assignment's momentum earlier is numerically safe.
            #
            # SAFETY ASSUMPTIONS (must hold when changing this code):
            # 1. Assignments own disjoint parameters, so computing the next
            #    assignment's momentum cannot touch the current one's state.
            # 2. post_update_fn must not modify gradients of parameters
            #    belonging to other assignments (it is invoked after each
            #    assignment's consume, possibly after the next assignment's
            #    momentum was already computed).
            # 3. In-flight memory is bounded by ONE assignment: at most the
            #    next assignment's sub-batch AG buffers (pack + gathered)
            #    plus its momentum outputs are alive concurrently.
            flat = []
            for batch_idx in range(max_num_batches):
                for group_idx in range(num_groups):
                    _lb = group_linear_batches[group_idx]
                    if batch_idx < len(_lb):
                        flat.append((group_idx, _lb[batch_idx]))
            shard_pos = [i for i, (_, _a) in enumerate(flat)
                         if _a.is_shard and _a.owned_params]
            _sp = 0
            pending = None  # (flat_idx, group, ns_inputs, fire_ctx)
            if shard_pos:
                _i0 = shard_pos[0]
                _sp = 1
                _g0 = self.param_groups[flat[_i0][0]]
                _a0 = flat[_i0][1]
                _nsi0 = self._update_muon_momentum(_g0, _a0.owned_params)
                pending = (_i0, _g0, _nsi0,
                           self._pl_fire_assignment(_g0, _nsi0, _a0, flat[_i0][0]))
            for i, (group_idx, hsdp_assign) in enumerate(flat):
                group = self.param_groups[group_idx]
                if pending is not None and pending[0] == i:
                    _, _pg, ns_inputs, _fctx = pending
                    pending = None
                    if _sp < len(shard_pos):
                        _ni = shard_pos[_sp]
                        _sp += 1
                        _ng = self.param_groups[flat[_ni][0]]
                        _na = flat[_ni][1]
                        _nnsi = self._update_muon_momentum(_ng, _na.owned_params)
                        pending = (_ni, _ng, _nnsi,
                                   self._pl_fire_assignment(_ng, _nnsi, _na, flat[_ni][0]))
                    self._pl_consume_assignment(group, hsdp_assign, _fctx)
                else:
                    ns_inputs = self._update_muon_momentum(group, hsdp_assign.owned_params)
                    if not hsdp_assign.is_shard:
                        if ns_inputs:
                            self._process_unshard_params(group, ns_inputs)
                    else:
                        self._process_shard_params(
                            group, ns_inputs, [hsdp_assign], group_idx,
                            buffer_cache={},
                        )
                if self.post_update_fn is not None:
                    self._run_post_update_fn(group, ns_inputs.keys())

                # Flush broadcasts after each assignment.
                broadcaster.flush_group(hsdp_assign)

        broadcaster.wait_all()
        return loss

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

            # Greedily assign NS compute across shard ranks.
            self._shard_compute_coord[group_idx] = {}
            for hsdp_assign in shard_hsdp_assignments:
                shard_sizes, _, _, _ = self._get_shard_info(hsdp_assign)
                compute_by_index = build_owner_by_size(
                    records=hsdp_assign.owned_records,
                    replicate_sizes=shard_sizes,
                )
                self._shard_compute_coord[group_idx].update(compute_by_index)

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
    ) -> Tuple[
        Dict[torch.nn.Parameter, torch.Tensor],
        Dict[torch.nn.Parameter, Tuple[int, ...]],
    ]:
        """Gather NS inputs and compute updates for locally-assigned shard params.

        Returns:
            (my_updates, param_compute_coord) for this HSDP assignment.
        """
        shard_sizes, local_coords, shard_pgs, total_shard_size = self._get_shard_info(hsdp_assign)
        param_to_index = {record.param: record.index for record in hsdp_assign.owned_records}

        my_params: List[torch.nn.Parameter] = []
        my_param_ids: set = set()
        param_compute_coord: Dict[torch.nn.Parameter, Tuple[int, ...]] = {}
        my_indices: set = set()

        for idx, p in enumerate(valid_params):
            p_index = param_to_index[p]
            compute_coord = shard_compute_coord.get(p_index, (0,) * len(shard_sizes))
            param_compute_coord[p] = compute_coord
            if compute_coord == local_coords:
                my_params.append(p)
                my_param_ids.add(id(p))
                my_indices.add(idx)

        # Fused all-gather full NS inputs; keep only tensors computed locally.
        gathered_inputs: Dict[torch.nn.Parameter, torch.Tensor] = {}
        local_inputs = build_pad_ns_inputs(
            valid_params,
            param_to_ns_input,
            self._param_shard_metadata,
        )
        param_shard_metadata = [self._param_shard_metadata.get(p) for p in valid_params]
        gathered_list = fused_allgather_dtensor_params(
            local_inputs, shard_pgs, hsdp_assign.layout_spec,
            param_shard_metadata=param_shard_metadata,
            buffer_cache=buffer_cache,
            keep_indices=my_indices,
        )
        for p, full_inp in zip(valid_params, gathered_list):
            if id(p) in my_param_ids:
                gathered_inputs[p] = full_inp
        local_inputs.clear()
        gathered_list.clear()

        # Compute NS updates in shape groups and memory-safe batches.
        my_updates: Dict[torch.nn.Parameter, torch.Tensor] = {}
        if my_params:
            shape_groups = self._group_by_shape(my_params)
            for _, p_list in shape_groups.items():
                safe_batches = self._split_into_memory_safe_batches(p_list, shard_size=total_shard_size)
                for sub_batch in safe_batches:
                    updates_dict = self._compute_batched_ns_updates(
                        sub_batch, gathered_inputs, group
                    )
                    for p in sub_batch:
                        my_updates[p] = updates_dict[p].contiguous()
                    del updates_dict
            gathered_inputs.clear()

        return my_updates, param_compute_coord

    # ------------------------------------------------------------------
    # MUON_AG_PIPELINE: assignment-level AG lookahead pipeline (env-gated).
    # Fires the NEXT shard assignment's fused NS-input all-gather while the
    # CURRENT assignment's NS/relay runs, hiding the all-gather behind
    # compute.
    # ------------------------------------------------------------------
    def _pl_fire_assignment(
            self,
            group: Dict[str, Any],
            param_to_ns_input: Dict[torch.nn.Parameter, torch.Tensor],
            hsdp_assign: HSDPGroupAssignment,
            group_idx: int,
    ) -> Dict[str, Any]:
        """Fire all sub-batch all-gathers of one shard assignment (async)."""
        valid_params = hsdp_assign.owned_params
        shard_sizes, _, shard_pgs, total_shard_size = self._get_shard_info(hsdp_assign)
        safe_batches = self._split_into_memory_safe_batches(
            valid_params, shard_size=total_shard_size, min_batch_size=total_shard_size)
        shard_compute_coord = self._shard_compute_coord.get(group_idx, {})

        # Mirror the use_a2a decision from _process_shard_params.
        use_a2a = self._check_a2a_eligible(
            valid_params, shard_sizes, total_shard_size) is not None

        sub_fires = []
        for sub_batch in safe_batches:
            sub_fires.append(self._pl_fire_sub_batch(
                sub_batch, param_to_ns_input, hsdp_assign, shard_compute_coord))
        return {
            "valid_params": valid_params,
            "safe_batches": safe_batches,
            "sub_fires": sub_fires,
            "use_a2a": use_a2a,
        }

    def _pl_fire_sub_batch(
            self,
            valid_params: List[torch.nn.Parameter],
            param_to_ns_input: Dict[torch.nn.Parameter, torch.Tensor],
            hsdp_assign: HSDPGroupAssignment,
            shard_compute_coord: Dict[int, Tuple[int, ...]],
    ) -> Dict[str, Any]:
        """Prep + async AG fire for one sub-batch (mirrors the first half of
        _gather_and_compute_shard_updates)."""
        shard_sizes, local_coords, shard_pgs, total_shard_size = self._get_shard_info(hsdp_assign)
        param_to_index = {record.param: record.index for record in hsdp_assign.owned_records}

        my_params: List[torch.nn.Parameter] = []
        my_param_ids: set = set()
        param_compute_coord: Dict[torch.nn.Parameter, Tuple[int, ...]] = {}
        my_indices: set = set()

        for idx, p in enumerate(valid_params):
            p_index = param_to_index[p]
            compute_coord = shard_compute_coord.get(p_index, (0,) * len(shard_sizes))
            param_compute_coord[p] = compute_coord
            if compute_coord == local_coords:
                my_params.append(p)
                my_param_ids.add(id(p))
                my_indices.add(idx)

        local_inputs = build_pad_ns_inputs(
            valid_params, param_to_ns_input, self._param_shard_metadata)
        param_shard_metadata = [self._param_shard_metadata.get(p) for p in valid_params]
        handle = fused_allgather_dtensor_params_async(
            local_inputs, shard_pgs, hsdp_assign.layout_spec,
            param_shard_metadata=param_shard_metadata,
            keep_indices=my_indices,
        )
        return {
            "handle": handle,
            "my_params": my_params,
            "my_param_ids": my_param_ids,
            "param_compute_coord": param_compute_coord,
            "valid_params": valid_params,
            "total_shard_size": total_shard_size,
        }

    def _pl_consume_sub_batch(
            self,
            fire_ctx: Dict[str, Any],
            group: Dict[str, Any],
    ) -> Tuple[Dict[torch.nn.Parameter, torch.Tensor],
               Dict[torch.nn.Parameter, Tuple[int, ...]]]:
        """Wait the fired AG and compute NS updates (mirrors the second half
        of _gather_and_compute_shard_updates)."""
        handle = fire_ctx["handle"]
        valid_params = fire_ctx["valid_params"]
        my_param_ids = fire_ctx["my_param_ids"]
        my_params = fire_ctx["my_params"]

        gathered_list = handle.wait()

        gathered_inputs: Dict[torch.nn.Parameter, torch.Tensor] = {}
        for p, full_inp in zip(valid_params, gathered_list):
            if id(p) in my_param_ids:
                gathered_inputs[p] = full_inp

        my_updates: Dict[torch.nn.Parameter, torch.Tensor] = {}
        if my_params:
            shape_groups = self._group_by_shape(my_params)
            for _, p_list in shape_groups.items():
                safe_batches = self._split_into_memory_safe_batches(
                    p_list, shard_size=fire_ctx["total_shard_size"])
                for sub_batch in safe_batches:
                    updates_dict = self._compute_batched_ns_updates(
                        sub_batch, gathered_inputs, group
                    )
                    for p in sub_batch:
                        my_updates[p] = updates_dict[p].contiguous()
                    del updates_dict
            gathered_inputs.clear()

        return my_updates, fire_ctx["param_compute_coord"]

    def _pl_consume_assignment(
            self,
            group: Dict[str, Any],
            hsdp_assign: HSDPGroupAssignment,
            fire_ctx: Dict[str, Any],
    ) -> None:
        """Consume fired AGs: NS per sub-batch then relay/apply (mirrors
        _process_shard_params minus the synchronous gather)."""
        valid_params = fire_ctx["valid_params"]
        if fire_ctx["use_a2a"]:
            all_my_updates: Dict[torch.nn.Parameter, torch.Tensor] = {}
            all_compute_coord: Dict[torch.nn.Parameter, Tuple[int, ...]] = {}
            for fctx in fire_ctx["sub_fires"]:
                my_updates, param_compute_coord = self._pl_consume_sub_batch(fctx, group)
                all_my_updates.update(my_updates)
                all_compute_coord.update(param_compute_coord)
            self._a2a_relay_and_apply(
                valid_params, all_my_updates, all_compute_coord, group, hsdp_assign)
        else:
            for sub_batch, fctx in zip(fire_ctx["safe_batches"], fire_ctx["sub_fires"]):
                my_updates, param_compute_coord = self._pl_consume_sub_batch(fctx, group)
                self._fused_broadcast_and_apply(
                    sub_batch, my_updates, param_compute_coord, group, hsdp_assign)

    def _process_shard_params(
            self,
            group: Dict[str, Any],
            param_to_ns_input: Dict[torch.nn.Parameter, torch.Tensor],
            hsdp_assignments: List[HSDPGroupAssignment],
            group_idx: int,
            buffer_cache: Optional[Dict] = None,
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
                        p.model_name,
                        p.placements,
                        p.device_mesh,
                        p.to_local().shape,
                        p.shape,
                        shard_pgs_rank,
                        shard_sizes,
                    )

            if valid_params:
                # MUON_A2A: optionally relay shard updates with a single
                # all_to_all_single per assignment instead of many small
                # broadcasts. The precheck mirrors all fallback conditions
                # of _sliced_alltoall_relay so the assignment never bails
                # mid-relay; a decline drops to the legacy broadcast path.
                use_a2a = self._check_a2a_eligible(
                    valid_params, shard_sizes, total_shard_size) is not None

                safe_batches = self._split_into_memory_safe_batches(
                    valid_params, shard_size=total_shard_size, min_batch_size=total_shard_size
                )
                if use_a2a:
                    # Merged A2A: gather/compute per sub_batch, relay/apply
                    # once per assignment to amortize the all_to_all_single
                    # fixed cost across memory-safe batches.
                    all_my_updates: Dict[torch.nn.Parameter, torch.Tensor] = {}
                    all_compute_coord: Dict[torch.nn.Parameter, Tuple[int, ...]] = {}
                    for sub_batch in safe_batches:
                        my_updates, param_compute_coord = self._gather_and_compute_shard_updates(
                            sub_batch, param_to_ns_input, hsdp_assign,
                            shard_compute_coord, group, buffer_cache,
                        )
                        all_my_updates.update(my_updates)
                        all_compute_coord.update(param_compute_coord)

                    self._a2a_relay_and_apply(
                        valid_params, all_my_updates, all_compute_coord,
                        group, hsdp_assign,
                    )
                else:
                    for sub_batch in safe_batches:
                        my_updates, param_compute_coord = self._gather_and_compute_shard_updates(
                            sub_batch, param_to_ns_input, hsdp_assign,
                            shard_compute_coord, group, buffer_cache,
                        )

                        self._fused_broadcast_and_apply(
                            sub_batch, my_updates, param_compute_coord,
                            group, hsdp_assign,
                        )

    def _a2a_relay_and_apply(
            self,
            valid_params: List[torch.nn.Parameter],
            my_updates: Dict[torch.nn.Parameter, torch.Tensor],
            param_compute_coord: Dict[torch.nn.Parameter, Tuple[int, ...]],
            group: Dict[str, Any],
            hsdp_assign: HSDPGroupAssignment,
    ) -> None:
        """Per-assignment merged all-to-all relay and apply for shard updates.

        Semantically identical to _fused_broadcast_and_apply, but the whole
        assignment is exchanged with one all_to_all_single per shard dim
        instead of one broadcast pack per compute coordinate.
        """
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        shard_sizes, local_coords, shard_pgs, total_shard_size = self._get_shard_info(hsdp_assign)
        device = to_local_if_dtensor(valid_params[0].data).device

        coord_groups: Dict[Tuple[int, ...], List[torch.nn.Parameter]] = defaultdict(list)
        for p in valid_params:
            coord_groups[param_compute_coord[p]].append(p)

        a2a_dim = self._check_a2a_eligible(valid_params, shard_sizes, total_shard_size)
        if a2a_dim is None:
            raise RuntimeError("A2A path requires exactly one eligible sharded dim")

        shard_views = self._sliced_alltoall_relay(
            valid_params, my_updates, coord_groups,
            shard_sizes, local_coords, shard_pgs, a2a_dim, device,
        )
        if shard_views is None:
            raise RuntimeError("A2A eligibility precheck must guarantee relay success")

        all_local_params: List[torch.Tensor] = []
        all_update_shards: List[torch.Tensor] = []
        for coord, coord_params in coord_groups.items():
            for p in coord_params:
                local_param = to_local_if_dtensor(p.data)
                all_local_params.append(local_param)
                all_update_shards.append(shard_views[p].view(local_param.shape))

        if not all_local_params:
            return

        if weight_decay != 0.0:
            coeff = 1.0 - lr * weight_decay
            # pylint: disable=protected-access
            torch._foreach_mul_(all_local_params, coeff)

        # Slice-wise Muon scaling has already been applied during NS postprocess.
        # pylint: disable=protected-access
        apply_alpha = 1.0 if group["apply_lr_in_update"] else -lr
        torch._foreach_add_(all_local_params, all_update_shards, alpha=apply_alpha)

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
            core_shape = self._shape_to_core_shape(tuple(p.shape))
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

    def _reshape_ns_input(
            self,
            param: torch.nn.Parameter,
            ns_input: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Return the contiguous NS input and any reshape views used for NS."""
        working_input = ns_input if ns_input.is_contiguous() else ns_input.contiguous()
        if self.reshape_fn is None:
            return working_input, [working_input]

        param_fqn = param.model_name
        if param_fqn is None:
            return working_input, [working_input]

        reshaped_inputs = list(self.reshape_fn(param_fqn, working_input))
        if not reshaped_inputs:
            return working_input, [working_input]

        if reshaped_inputs[0].shape != working_input.shape:
            logger.info_rank0(
                "Reshape %s from %s to %s",
                param_fqn,
                working_input.shape,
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
            transform = self.ns_transform_fn(param_fqn, working_input)
            if transform is not None:
                self._validate_ns_transform(transform, working_input)
                return working_input, transform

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
            local_shape = getattr(param, "local_shape", None)
            if local_shape is None:
                local_shape = to_local_if_dtensor(param.data).shape
            state["origin_shapes"][param] = tuple(local_shape) if no_shard else tuple(param.shape)
            working_input, reshaped_inputs = self._reshape_ns_input(
                param, ns_inputs[param].view(state["origin_shapes"][param])
            )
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
            state["origin_shapes"][p] = (
                tuple(to_local_if_dtensor(p.data).shape) if no_shard else tuple(p.shape)
            )
            prepared = self._prepare_ns_transform(p, ns_inputs[p].view(state["origin_shapes"][p]))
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
                reshaped_update.copy_(state["working_inputs"][p])
            state["restored"][p] = reshaped_update

        return state["restored"]

    def _fused_broadcast_and_apply(
            self,
            valid_params: List[torch.nn.Parameter],
            my_updates: Dict[torch.nn.Parameter, torch.Tensor],
            param_compute_coord: Dict[torch.nn.Parameter, Tuple[int, ...]],
            group: Dict[str, Any],
            hsdp_assign: HSDPGroupAssignment,
    ) -> None:
        """Fused broadcast and apply for shard-group updates."""
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        shard_sizes, local_coords, shard_pgs, total_shard_size = self._get_shard_info(hsdp_assign)
        device = to_local_if_dtensor(valid_params[0].data).device
        # The relay broadcast runs on the shard groups' backend; with CPU
        # offload the parameter locals are on host, so stage the pack buffers
        # on the first real shard group's device instead.
        first_pg = next((pg for pg in shard_pgs if pg is not None), None)
        if first_pg is not None:
            device = _comm_device_for_group(first_pg, device)

        coord_groups: Dict[Tuple[int, ...], List[torch.nn.Parameter]] = defaultdict(list)
        for p in valid_params:
            coord_groups[param_compute_coord[p]].append(p)

        all_local_params: List[torch.Tensor] = []
        all_update_shards: List[torch.Tensor] = []

        # MUON_A2A fallback: when the caller relays per sub-batch (e.g. the
        # assignment-level precheck declined to merge), try a sliced
        # all_to_all_single for this call. A None result means this call is
        # not eligible and the legacy broadcast path is used.
        shard_views: Optional[Dict[torch.nn.Parameter, torch.Tensor]] = None
        pack_buffers: Optional[Dict[Tuple[int, ...], torch.Tensor]] = None
        coord_param_offsets: Optional[Dict[Tuple[int, ...], List[Tuple[int, int, int]]]] = None
        a2a_dim = self._check_a2a_eligible(valid_params, shard_sizes, total_shard_size)
        if a2a_dim is not None:
            shard_views = self._sliced_alltoall_relay(
                valid_params, my_updates, coord_groups,
                shard_sizes, local_coords, shard_pgs, a2a_dim, device,
            )

        if shard_views is None:
            alignment_bytes = 512
            element_size = torch.empty(0, dtype=torch.bfloat16, device=device).element_size()
            alignment_elements = max(1, alignment_bytes // element_size)

            pack_buffers = {}
            coord_param_offsets = {}

            for coord, coord_params in coord_groups.items():
                is_compute_rank = coord == local_coords
                param_offsets: List[Tuple[int, int, int]] = []
                total_padded_numel = 0

                for p in coord_params:
                    actual_numel = p.numel()
                    padded_numel = ((actual_numel + alignment_elements - 1) // alignment_elements) * alignment_elements
                    param_offsets.append((total_padded_numel, actual_numel, padded_numel))
                    total_padded_numel += padded_numel

                coord_param_offsets[coord] = param_offsets
                pack_buffer = torch.empty(total_padded_numel, dtype=torch.bfloat16, device=device)

                if is_compute_rank:
                    for p, (offset, actual_numel, padded_numel) in zip(coord_params, param_offsets):
                        update = my_updates[p]
                        pack_buffer[offset:offset + actual_numel].copy_(update.reshape(-1))
                        if padded_numel > actual_numel:
                            pack_buffer[offset + actual_numel:offset + padded_numel].zero_()

                pack_buffers[coord] = pack_buffer

            if total_shard_size > 1:
                self._batched_relay_broadcast(
                    pack_buffers, shard_pgs, shard_sizes, local_coords
                )

        layout_spec = hsdp_assign.layout_spec
        for coord, coord_params in coord_groups.items():
            if shard_views is not None:
                for p in coord_params:
                    local_param = to_local_if_dtensor(p.data)
                    all_local_params.append(local_param)
                    all_update_shards.append(shard_views[p].view(local_param.shape))
                continue

            pack_buffer = pack_buffers[coord]
            param_offsets = coord_param_offsets[coord]

            for p, (offset, actual_numel, _) in zip(coord_params, param_offsets):
                full_update = pack_buffer[offset:offset + actual_numel].view(tuple(p.shape))
                update_to_apply = chunk_update_by_layout(
                    full_update,
                    p,
                    layout_spec,
                    self._param_shard_metadata.get(p),
                )

                local_param = to_local_if_dtensor(p.data)
                all_local_params.append(local_param)
                if update_to_apply.device != local_param.device:
                    # CPU offload: updates were broadcast on the accelerator
                    # while the parameter local lives on host.
                    update_to_apply = update_to_apply.to(local_param.device)
                all_update_shards.append(update_to_apply.view(local_param.shape))

        if not all_local_params:
            return

        if weight_decay != 0.0:
            coeff = 1.0 - lr * weight_decay
            # pylint: disable=protected-access
            torch._foreach_mul_(all_local_params, coeff)

        # Slice-wise Muon scaling has already been applied during NS postprocess.
        # pylint: disable=protected-access
        apply_alpha = 1.0 if group["apply_lr_in_update"] else -lr
        torch._foreach_add_(all_local_params, all_update_shards, alpha=apply_alpha)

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

    @staticmethod
    def _batched_relay_broadcast(
            tensor_dict: Dict[Tuple[int, ...], torch.Tensor],
            shard_pgs: Tuple[dist.ProcessGroup, ...],
            shard_sizes: Tuple[int, ...],
            local_coords: Tuple[int, ...],
    ) -> None:
        """
        Batched asynchronous multi-dimensional relay broadcast.
        By operating asynchronously within each dimension, we eliminate CPU overhead bubbles
        while strictly preserving the multidimensional relay dependency.
        """
        for dim_idx, pg in enumerate(shard_pgs):
            if pg is None or shard_sizes[dim_idx] <= 1:
                continue

            work_handles = []

            for coord, tensor in tensor_dict.items():
                aligned = all(
                    local_coords[sub_dim] == coord[sub_dim]
                    for sub_dim in range(dim_idx + 1, len(shard_pgs))
                )
                if not aligned:
                    continue

                src_rank_in_pg = coord[dim_idx]
                global_src_rank = dist.get_global_rank(pg, src_rank_in_pg)

                work = dist.broadcast(tensor, src=global_src_rank, group=pg, async_op=True)
                if work is not None:
                    work_handles.append(work)

            for work in work_handles:
                work.wait()

    def _sliced_alltoall_relay(
            self,
            valid_params: List[torch.nn.Parameter],
            my_updates: Dict[torch.nn.Parameter, torch.Tensor],
            coord_groups: Dict[Tuple[int, ...], List[torch.nn.Parameter]],
            shard_sizes: Tuple[int, ...],
            local_coords: Tuple[int, ...],
            shard_pgs: Tuple[dist.ProcessGroup, ...],
            dim_idx: int,
            device: torch.device,
    ) -> Optional[Dict[torch.nn.Parameter, torch.Tensor]]:
        """Exchange shard updates along one mesh dim with all_to_all_single.

        Each rank slices its computed updates by the peer split sizes and
        receives the slices it owns, replacing the per-coordinate broadcast
        relay.

        Args:
            valid_params: Parameters being relayed in this call.
            my_updates: NS updates computed by this rank, keyed by parameter.
            coord_groups: Compute coordinate -> parameters computed there.
            shard_sizes: Size of each shard mesh dimension.
            local_coords: This rank's coordinate in each shard mesh dim.
            shard_pgs: Process group of each shard mesh dim.
            dim_idx: The shard mesh dim to exchange along.
            device: Device for the exchange blobs.

        Returns:
            Per-parameter views into the output blob holding the update
            slices owned by this rank, or ``None`` when the layout does not
            support a sliced exchange (caller falls back to broadcast).
        """
        pg = shard_pgs[dim_idx]
        if pg is None:
            return None
        shard_size = shard_sizes[dim_idx]
        my_rank = local_coords[dim_idx]
        plans = {}
        for p in valid_params:
            meta = self._param_shard_metadata.get(p)
            if meta is None or dim_idx >= len(meta.stage_metas):
                return None
            stage = meta.stage_metas[dim_idx]
            splits = tuple(int(s) for s in stage.split_sizes)
            if len(splits) != shard_size:
                return None
            starts = [0] * len(splits)
            for _i in range(1, len(splits)):
                starts[_i] = starts[_i - 1] + splits[_i - 1]
            td = stage.tensor_dim
            p_shape = tuple(p.shape)
            if td >= len(p_shape):
                return None
            rest = 1
            for _k, _sz in enumerate(p_shape):
                if _k != td:
                    rest *= _sz
            plans[p] = (td, splits, starts, rest)

        def _key_with_rank(r):
            key = list(local_coords)
            key[dim_idx] = r
            return tuple(key)

        my_coord_params = coord_groups.get(tuple(local_coords), [])
        in_splits = [0] * shard_size
        for j in range(shard_size):
            in_splits[j] = sum(plans[p][1][j] * plans[p][3] for p in my_coord_params)
        input_blob = torch.empty(sum(in_splits), dtype=torch.bfloat16, device=device)
        cursor = 0
        for j in range(shard_size):
            for p in my_coord_params:
                td, splits, starts, rest = plans[p]
                ln = splits[j] * rest
                if ln:
                    sl = my_updates[p].narrow(td, starts[j], splits[j])
                    input_blob[cursor:cursor + ln].copy_(sl.reshape(-1))
                cursor += ln
        out_splits = [0] * shard_size
        for i in range(shard_size):
            out_splits[i] = sum(plans[p][1][my_rank] * plans[p][3]
                                for p in coord_groups.get(_key_with_rank(i), []))
        output_blob = torch.empty(sum(out_splits), dtype=torch.bfloat16, device=device)
        dist.all_to_all_single(output_blob, input_blob, out_splits, in_splits, group=pg)
        shard_views = {}
        cursor = 0
        for i in range(shard_size):
            for p in coord_groups.get(_key_with_rank(i), []):
                n = plans[p][1][my_rank] * plans[p][3]
                if n:
                    shard_views[p] = output_blob[cursor:cursor + n]
                else:
                    shard_views[p] = output_blob.new_empty(0)
                cursor += n
        return shard_views
