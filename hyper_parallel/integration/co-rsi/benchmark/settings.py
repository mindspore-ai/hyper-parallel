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

"""Evaluation settings and named execution profiles."""

from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from corsi.substrate.configuration import integer, number, text

from util import require

FINAL_STEPS = 20
PRECISION_RTOL = 0.01


class BenchmarkConfig(TypedDict):
    task: dict
    hf_reference: str
    evaluation: dict
    executions: dict[str, dict]
    evidence_root: str


class BenchmarkInput(TypedDict):
    task: dict
    evaluation: dict
    evidence_root: str
    hf_reference: str
    split: Literal["train", "val", "test"]
    execution: dict
    verification: NotRequired[bool]


@dataclass(frozen=True)
class EvaluationSettings:
    """Values used to score the same workload across snapshots."""

    peak_tflops_per_device: float
    loss_rtol: float
    grad_norm_rtol: float

    @classmethod
    def from_dict(cls, value: dict) -> "EvaluationSettings":
        """Validate the measurement and precision settings."""
        hardware, policy = value["hardware"], value["policy"]
        require(hardware.get("unit") == "dense_tflops_per_die", "Invalid dense peak unit")
        require(policy.get("forbid_eager") is True, "Eager attention is forbidden")
        require(isinstance(value["allocator_conf"], str), "Expected an allocator configuration string")
        for key in ("device", "source", "source_quote"):
            text(hardware.get(key), f"hardware.{key}")
        integer(policy.get("final_steps"), "policy.final_steps", 10)
        integer(policy.get("profile_steps"), "policy.profile_steps", 2)
        return cls(
            number(hardware.get("peak_tflops_per_device"), "hardware.peak_tflops_per_device"),
            number(policy.get("loss_rtol"), "policy.loss_rtol", inclusive=True),
            number(policy.get("grad_norm_rtol"), "policy.grad_norm_rtol", inclusive=True),
        )

    def peak_flops(self, world_size: int) -> float:
        """Return total dense peak throughput in FLOPS."""
        return self.peak_tflops_per_device * world_size * 1e12


def execution_profiles(evaluation: dict) -> dict[str, dict]:
    """Map framework roles to explicit task names and run instructions."""
    policy = evaluation["policy"]
    profile_steps = policy["profile_steps"]
    final_steps = policy["final_steps"]
    return {
        "train": dict(name="capture_profile", steps=profile_steps + 2, profile=True,
                      profiled_steps=profile_steps, checked_steps=[], timed_steps=[]),
        "val": dict(name="measure_candidate", steps=3, profile=False, checked_steps=[1], timed_steps=[2, 3]),
        "test": dict(name="verify_performance", steps=final_steps, profile=False,
                     checked_steps=list(range(1, final_steps + 1)), timed_steps=list(range(1, final_steps + 1))),
    }
