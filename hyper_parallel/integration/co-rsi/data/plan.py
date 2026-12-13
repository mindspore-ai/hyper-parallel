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

"""Evaluation plans and validated precision deliveries."""

from dataclasses import dataclass, field
from pathlib import Path

from corsi.substrate.configuration import integer, json_copy, number
from corsi.substrate.json_io import load_json_strict
from corsi.substrate.storage._archive_storage import open_regular, read_regular

from util import require

DENSE_PEAK_UNIT = "dense_tflops_per_die"


@dataclass(frozen=True)
class EvaluationPolicy:
    final_steps: int
    profile_steps: int
    loss_rtol: float
    grad_norm_rtol: float
    forbid_eager: bool


@dataclass(frozen=True)
class EvaluationPlan:
    """A complete plan with its original adapter input."""

    peak_tflops_per_device: float
    policy: EvaluationPolicy
    _record: dict = field(repr=False)

    @staticmethod
    def draft() -> dict:
        """Show the agent the fields to fill for a complete plan."""
        return {
            "policy": dict(final_steps=None, loss_rtol=None, grad_norm_rtol=None,
                           forbid_eager=True, profile_steps=None),
            "hardware": dict(device="", peak_tflops_per_device=None, unit=DENSE_PEAK_UNIT,
                             source="", source_quote=""),
        }

    @classmethod
    def from_path(cls, path: Path) -> "EvaluationPlan":
        path = Path(path)
        return cls.from_dict(load_json_strict(read_regular(path.parent, path.name)))

    @classmethod
    def from_dict(cls, value: dict) -> "EvaluationPlan":
        require(isinstance(value, dict), "Expected an evaluation plan object")
        hardware, policy = value.get("hardware"), value.get("policy")
        require(isinstance(hardware, dict), "Expected plan.hardware to be an object")
        require(isinstance(policy, dict), "Expected plan.policy to be an object")
        require(hardware.get("unit") == DENSE_PEAK_UNIT, "Invalid peak unit")
        require(policy.get("forbid_eager") is True, "policy.forbid_eager must be true")
        return cls(
            peak_tflops_per_device=number(hardware.get("peak_tflops_per_device"), "hardware.peak_tflops_per_device"),
            policy=EvaluationPolicy(
                final_steps=integer(policy.get("final_steps"), "policy.final_steps", 10),
                profile_steps=integer(policy.get("profile_steps"), "policy.profile_steps", 2),
                loss_rtol=number(policy.get("loss_rtol"), "policy.loss_rtol", inclusive=True),
                grad_norm_rtol=number(policy.get("grad_norm_rtol"), "policy.grad_norm_rtol", inclusive=True),
                forbid_eager=True,
            ),
            _record=json_copy(value),
        )

    def to_dict(self) -> dict:
        """Preserve plan fields supplied to the adapter."""
        return json_copy(self._record)

    def timed_steps(self, split: str) -> list[int]:
        require(split in ("val", "test"), f"No MFU timing window for split: {split}")
        return [2, 3] if split == "val" else list(range(1, self.policy.final_steps + 1))

    def peak_flops(self, world_size: int) -> float:
        return self.peak_tflops_per_device * world_size * 1e12


@dataclass(frozen=True)
class StageManifest:
    """Validated stage records, including fields supplied by the agent."""

    entries: dict = field(repr=False)

    @classmethod
    def from_path(cls, path: Path) -> "StageManifest":
        path = Path(path)
        stages = load_json_strict(read_regular(path.parent, path.name))
        require(isinstance(stages, dict), "Expected a precision stage manifest object")
        primary_reports = set()
        for stage in ("S0", "S1", "S2", "S3"):
            entry = stages.get(stage)
            require(isinstance(entry, dict), f"Missing stage record: {stage}")
            artifacts = entry.get("artifacts")
            require(entry.get("status") == "PASS" and isinstance(artifacts, list) and bool(artifacts),
                    f"{stage} evidence is missing or failed")
            primary = artifacts[0]
            require(isinstance(primary, str) and primary not in primary_reports,
                    f"{stage} must name a distinct primary report")
            primary_reports.add(primary)
            for name in artifacts:
                with open_regular(path.parent, name) as evidence:
                    require(bool(evidence.read(1)), f"{stage} contains empty evidence: {name}")
        return cls(stages)


@dataclass(frozen=True)
class PrecisionDelivery:
    """The validated files handed from precision preparation to evaluation."""

    directory: Path
    plan: EvaluationPlan
    stages: StageManifest

    @property
    def source_dir(self) -> Path:
        return self.directory / "source"

    @property
    def adapter_path(self) -> Path:
        return self.directory / "adapter.py"

    @property
    def plan_path(self) -> Path:
        return self.directory / "plan.json"

    @classmethod
    def from_path(cls, directory: Path) -> "PrecisionDelivery":
        directory = Path(directory)
        blocked = directory / "BLOCKED.md"
        require(not blocked.exists(), f"Precision preparation blocked: {blocked}")
        with open_regular(directory, "adapter.py") as adapter:
            require(bool(adapter.read(1)), "Empty precision deliverable: adapter.py")
        plan = EvaluationPlan.from_path(directory / "plan.json")
        stages = StageManifest.from_path(directory / "stages.json")
        return cls(directory, plan, stages)
