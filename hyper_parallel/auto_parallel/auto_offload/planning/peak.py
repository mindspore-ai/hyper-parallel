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
"""Peak-driven residency planning using the existing trace and action IR."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from itertools import accumulate

from hyper_parallel.auto_parallel.auto_offload.ir.schedule import (
    ResidencyActionType,
    ResidencySchedule,
)
from hyper_parallel.auto_parallel.auto_offload.ir.trace import ActivationTrace
from hyper_parallel.auto_parallel.auto_offload.planning._peak_model import (
    EvictionGap,
    PeakProfile,
    build_profile,
)
from hyper_parallel.auto_parallel.auto_offload.planning.communication_mask import (
    TransferPlacement,
    limit_prefetch_advance,
    limit_release_delay,
    mask_communications,
    release_checkpoints,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScoreWeights:
    """Weight freed bytes above coverage to avoid many tiny transfer intervals."""

    size: float = 2.0
    cover_start: float = 1.0
    cover_end: float = 1.0
    neighbor_impact: float = 1.0


def _coverage_prefix(selected: list[EvictionGap], last: int) -> list[int]:
    """Count covered slots before each endpoint, merging overlapping storage lifetimes."""
    delta = [0] * (last + 1)
    for gap in selected:
        if gap.first < last:
            delta[gap.first] += 1
            delta[min(gap.last, last)] -= 1
    return list(accumulate(map(bool, accumulate(delta)), initial=0))


def _choose_gap(
    eligible: list[EvictionGap],
    peak: int,
    selected: list[EvictionGap],
    weights: ScoreWeights,
) -> EvictionGap:
    """Choose an eviction interval by size, peak coverage and overlap."""
    max_size = max(gap.size_bytes for gap in eligible)
    max_left = max(peak - gap.first for gap in eligible)
    max_right = max(gap.end - peak for gap in eligible)

    coverage = _coverage_prefix(selected, max(gap.last for gap in eligible))

    def score(gap: EvictionGap) -> tuple:
        """Rank candidates with deterministic size and position tie breaks."""
        overlap = (coverage[gap.last] - coverage[gap.first]) / max(1, gap.last - gap.first)
        value = (
            weights.size * gap.size_bytes / max_size
            + weights.cover_start * (peak - gap.first) / max_left
            + weights.cover_end * (gap.end - peak) / max_right
            - weights.neighbor_impact * overlap
        )
        return value, gap.size_bytes, gap.end - gap.start, gap.start, -gap.storage_id

    return max(eligible, key=score)


def _select_gaps(
    resident: list[int], gaps: list[EvictionGap], limit: int, weights: ScoreWeights,
    preferred: set[tuple[int, int, int]] | None = None,
) -> list[EvictionGap]:
    """Select eviction intervals until reducible peaks fit the budget."""
    remaining, selected = list(gaps), []
    delta = [0] * (len(resident) + 1)
    for gap in gaps:
        delta[gap.start + 1] += 1
        delta[gap.end] -= 1
    covering = list(accumulate(delta[:-1]))
    while remaining:
        # An unavoidable operator peak must not hide other reducible peaks.
        reducible = (
            slot
            for slot, count in enumerate(covering)
            if count and resident[slot] > limit
        )
        peak = max(reducible, key=lambda slot: (resident[slot], slot), default=None)
        if peak is None:
            break
        eligible = [gap for gap in remaining if gap.start < peak < gap.end]
        native = [
            gap for gap in eligible
            if preferred and (gap.storage_id, gap.start, gap.end) in preferred
        ]
        chosen = _choose_gap(native or eligible, peak, selected, weights)
        selected.append(chosen)
        remaining.remove(chosen)
        for slot in range(chosen.start + 1, chosen.end):
            resident[slot] -= chosen.size_bytes
            covering[slot] -= 1
    return selected


def _emit_schedule(
    placements: list[TransferPlacement], last_uses: dict[int, int], retained: set[int],
    checkpoint_ops: set[int],
) -> ResidencySchedule:
    """Translate selected intervals into ordered residency actions."""
    schedule = ResidencySchedule()
    for placement in sorted(
        placements,
        key=lambda item: (item.prefetch_before, item.gap.end, item.gap.storage_id),
    ):
        sid = placement.gap.storage_id
        schedule.add_pre(placement.prefetch_before, ResidencyActionType.COPY_H2D, sid)
        # Retire the old snapshot before a consumer may mutate this storage.
        # The existing pool defers reuse until the H2D completion event.
        schedule.add_pre(
            placement.prefetch_before, ResidencyActionType.RELEASE_HOST, sid
        )
    posts = []
    for placement in placements:
        sid = placement.gap.storage_id
        posts.append((placement.copy_after, 0, sid, ResidencyActionType.COPY_D2H))
        deadline = (
            placement.release_after
            if placement.release_deadline is None
            else placement.release_deadline
        )
        # A hard fence on an unrelated wrapper-only op expands management.
        # An earlier native boundary is safe, but never cross the last use.
        while deadline > placement.gap.start and deadline not in checkpoint_ops:
            deadline -= 1
        posts.extend(
            (op, 1, sid, ResidencyActionType.TRY_RELEASE_DEVICE)
            for op in release_checkpoints(placement)
            if op in checkpoint_ops and op < deadline
        )
        posts.append(
            (deadline, 1, sid, ResidencyActionType.RELEASE_DEVICE)
        )
    posts.extend(
        (op, 1, sid, ResidencyActionType.RELEASE_DEVICE)
        for sid, op in last_uses.items()
        if sid not in retained
    )
    for op, _, sid, kind in sorted(posts):
        schedule.add_post(op, kind, sid)
    return schedule


class PeakResidencyPlanner:
    """Select idle storage gaps covering the current peak, then mask transfers.

    Prefer trace-supplied native autograd intervals when they cover the peak;
    use other candidates when needed to satisfy the same memory budget.

    Args:
        enable_communication_masking: Delay releases and advance H2D copies in
            available memory. Runtime events enforce transfer dependencies.
        weights: Normalized size, coverage and neighboring-lifetime weights.
    """

    def __init__(
        self,
        *,
        enable_communication_masking: bool = True,
        weights: ScoreWeights | None = None,
    ) -> None:
        """Configure peak selection and optional communication masking."""
        if not isinstance(enable_communication_masking, bool):
            raise TypeError("enable_communication_masking must be a bool")
        self.enable_communication_masking = enable_communication_masking
        self.weights = weights if weights is not None else ScoreWeights()
        if not all(
            math.isfinite(value) and value >= 0 for value in vars(self.weights).values()
        ):
            raise ValueError("peak score weights must be finite and nonnegative")

    def _reserve_framework_workspace(
        self, trace: ActivationTrace, profile: PeakProfile, selected: list[EvictionGap], limit: int,
    ) -> int:
        """Select extra intervals and return the workspace-adjusted limit.

        Args:
            trace: Recorded framework allocation sizes and native interval hints.
            profile: Residency profile updated by the extra selections.
            selected: Existing selections extended with extra native intervals.
            limit: Original activation-residency limit in bytes.
        """
        workspace = trace.framework_allocation_bytes
        if isinstance(workspace, bool) or not isinstance(workspace, int) or workspace < 0:
            raise ValueError("framework_allocation_bytes must be a nonnegative integer")
        if not workspace:
            return limit
        # Framework dtype conversions are outside activation ownership.
        # Leave room for their large contiguous allocation plus allocator
        # split slack. Prefer native-save intervals, but allow other safe
        # gaps when those are necessary to meet the adjusted budget.
        limit = max(0, limit - 2 * workspace)
        preferred = set(trace.preferred_eviction_gaps)
        remaining = [
            gap for gap in profile.gaps
            if gap not in selected
        ]
        selected.extend(_select_gaps(profile.resident_bytes, remaining, limit, self.weights, preferred))
        return limit

    def build(self, trace: ActivationTrace) -> ResidencySchedule:
        """Build actions compatible with the baseline replay executor.

        The limit covers trace-managed storage bytes, not total device memory.
        Irreducible operator peaks are reported; a schedule is not an OOM or
        performance guarantee. Input trace data is never modified.

        Args:
            trace: Warmup operations, storage lifetimes and allocation metadata.
        """
        limit = trace.memory_limit_bytes
        if limit is None:
            return ResidencySchedule()
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("memory_limit_bytes must be a nonnegative integer or None")
        profile, selected, limit, use_native = self._select_profile(trace, limit)
        if self.enable_communication_masking:
            placements = mask_communications(selected, profile.resident_bytes, limit)
            limit_prefetch_advance(
                placements, profile.resident_bytes, [op.duration_ms for op in trace.ops], trace.h2d_bandwidth_gbps
            )
            limit_release_delay(
                placements, [op.duration_ms for op in trace.ops], trace.d2h_bandwidth_gbps
            )
        else:
            placements = [
                TransferPlacement(gap, gap.start, gap.start, gap.end)
                for gap in selected
            ]
        if use_native and trace.backward_start_op is not None:
            for placement in placements:
                # A later restore reduces residency and keeps copies inside
                # the forward-save/backward-read contract of saved hooks.
                placement.prefetch_before = max(placement.prefetch_before, trace.backward_start_op)
        self._log_planned_peak(trace, profile, len(selected), limit)
        # Optional checks must not turn wrapper-only detach/framework reads
        # into required replay operations or expand managed tensor bindings.
        checkpoint_ops = {
            index for index, op in enumerate(trace.ops)
            if op.name != "detach.default" and not op.name.startswith("framework_read:")
        }
        return _emit_schedule(placements, profile.last_uses, trace.retained_sids, checkpoint_ops)

    def _select_profile(
        self, trace: ActivationTrace, limit: int,
    ) -> tuple[PeakProfile, list[EvictionGap], int, bool]:
        """Choose native saved-tensor gaps when feasible, otherwise plan with framework headroom."""
        profile = build_profile(trace)
        preferred = set(trace.preferred_eviction_gaps)
        native_profile = build_profile(trace)
        native_gaps = [gap for gap in native_profile.gaps
                       if (gap.storage_id, gap.start, gap.end) in preferred]
        workspace = trace.framework_allocation_bytes
        if isinstance(workspace, bool) or not isinstance(workspace, int) or workspace < 0:
            raise ValueError("framework_allocation_bytes must be a nonnegative integer")
        native_limit = max(0, limit - 2 * workspace)
        native_selected = _select_gaps(
            native_profile.resident_bytes, native_gaps, native_limit, self.weights, preferred,
        ) if native_gaps else []
        use_native = bool(native_selected) and max(native_profile.resident_bytes, default=0) <= native_limit
        logger.info(
            "Native-only planning: feasible=%s peak=%d budget=%d selected=%d eligible=%d",
            use_native, max(native_profile.resident_bytes, default=0), native_limit,
            len(native_selected), len(native_gaps),
        )
        selected = _select_gaps(
            profile.resident_bytes, profile.gaps, limit, self.weights, preferred
        )
        if use_native:
            profile, selected, limit = native_profile, native_selected, native_limit
        else:
            limit = self._reserve_framework_workspace(trace, profile, selected, limit)
        return profile, selected, limit, use_native

    @staticmethod
    def _log_planned_peak(trace: ActivationTrace, profile: PeakProfile, selected_count: int, limit: int) -> None:
        """Report the residual peak and the bytes that cannot be evicted at that operation."""
        peak = max(profile.resident_bytes, default=0)
        if peak > limit:
            peak_op = max(range(len(profile.resident_bytes)), key=profile.resident_bytes.__getitem__)
            born = {access.storage_id for op in trace.ops[:peak_op + 1] for access in op.accesses}
            unavoidable = sum(trace.storage_sizes[sid] for sid in born & trace.retained_sids)
            live_operands = {access.storage_id for access in trace.ops[peak_op].accesses}
            unavoidable += sum(trace.storage_sizes[sid] for sid in live_operands if sid not in trace.retained_sids)
            logger.warning(
                "Peak budget detail: op=%d name=%s unavoidable_bytes=%d excess_bytes=%d "
                "framework_workspace_bytes=%d; live operands and retained outputs cannot be evicted",
                peak_op, trace.ops[peak_op].name, unavoidable, peak - limit, trace.framework_allocation_bytes,
            )
            logger.warning(
                "Peak planner cannot meet budget: planned peak=%d bytes, limit=%d bytes",
                peak,
                limit,
            )
        logger.info(
            "Peak planner selected %d/%d gaps; planned peak=%d bytes, budget=%d bytes",
            selected_count,
            len(profile.gaps),
            peak,
            limit,
        )
