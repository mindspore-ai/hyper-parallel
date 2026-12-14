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

"""Reuse valid profile evidence."""

from pathlib import Path

from corsi.contracts.models import CachedRollout, OperatorContext, RolloutPlan, TrainTask, VersionSummary
from library.common.operators.rollout.cached_failure_sampler import CachedFailureSampler

from .runtime import passed


def _profile_available(report: dict) -> bool:
    items = report.get("items", ())
    for item in items:
        profiles = item.get("public_feedback", {}).get("profiles", ())
        if not profiles or any(
            not profile["profile_artifacts"] or
            not all((Path(profile["directory"]) / path).is_file() for path in profile["profile_artifacts"])
            for profile in profiles
        ):
            return False
    return bool(items)


class ProfileRollout(CachedFailureSampler):
    """Reuse only successful Train profiles."""

    def plan_rollout(
        self, parent: VersionSummary, train_tasks: tuple[TrainTask, ...],
        cached_results: tuple[CachedRollout, ...], ctx: OperatorContext,
    ) -> RolloutPlan:
        """Filter unusable cache entries before planning the rollout."""
        ready = tuple(cache for cache in cached_results if passed(cache.report) and _profile_available(cache.report))
        return super().plan_rollout(parent, train_tasks, ready, ctx)
