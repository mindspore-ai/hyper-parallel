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

"""Co-RSI search policies and the training subprocess target."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from corsi.contracts.models import CachedRollout, OperatorContext, RolloutPlan, TrainTask, VersionSummary
from corsi.orchestration.context import OrchestrationContext
from corsi.substrate.configuration import fields
from library.common.operators.rollout.cached_failure_sampler import CachedFailureSampler
from library.common.orchestrators.default import DefaultOrchestrator


def passed(report: dict) -> bool:
    """Check that every planned evaluation completed successfully."""
    return bool(report.get("complete")) and report["valid"] == report["planned"]


def normalize_config(config: dict) -> dict:
    """Resolve the optional search stop target."""
    return fields(config, {"target_mfu_percent": None, "retry": False})


def prepare(config: dict, **requirements) -> tuple:
    """Return the search configuration without additional artifacts."""
    return normalize_config(config), {}, False


class Orchestrator(DefaultOrchestrator):
    """Require a usable baseline before starting candidate search."""

    def run(self, ctx: OrchestrationContext) -> dict:
        """Run the default search with the MFU stopping and cache policies."""
        if not passed(ctx.runtime.evaluate("baseline", ctx.root, "val")):
            return ctx.runtime.finish(ctx.runtime.stop_reason() or "baseline_failed", [])
        return super().run(replace(ctx, runtime=PerformanceRuntime(ctx)))


class PerformanceRuntime:
    """Apply MFU stop and cached validation rules to the built-in search."""

    def __init__(self, ctx: OrchestrationContext):
        self.runtime = ctx.runtime
        self.target = ctx.config["target_mfu_percent"]
        self.retry_root = ctx.root if ctx.config["retry"] else None

    def __getattr__(self, name):
        return getattr(self.runtime, name)

    def rounds(self, method: str, start: int) -> Iterator[int]:
        """Let the task deadline or MFU target bound the search."""
        return self.runtime.rounds(method, start, limit=None)

    def stop_reason(self) -> str | None:
        """Check the MFU target and the runtime deadline."""
        if self.target is not None:
            versions = self.runtime.version_state()["population"]
            if any(v.snapshot_id != self.retry_root and v.val_score >= self.target
                   for v in self.runtime.versions(versions)):
                return "mfu_target_screened"
        return self.runtime.stop_reason()

    def gate_reports(self, attempt: str, parent: str, candidate: str) -> tuple[dict, dict]:
        """Evaluate the candidate using the parent's cached Val result."""
        parent_report = self.runtime.validation_report(parent)
        return self.runtime.gate_reports(attempt, parent, candidate, parent_report=parent_report)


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
