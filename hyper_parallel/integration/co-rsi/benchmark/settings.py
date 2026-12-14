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

"""Define and validate the benchmark execution settings."""

from corsi.substrate.configuration import integer, number, text

from util import require

FINAL_STEPS = 20
PRECISION_RTOL = 0.01
TOLERANCES = ("loss_rtol", "grad_norm_rtol")


def validate_evaluation(settings: dict) -> None:
    """Validate the grading configuration before scoring any snapshots."""
    hardware, policy = settings["hardware"], settings["policy"]
    require(hardware.get("unit") == "dense_tflops_per_die", "Invalid dense peak unit")
    require(policy.get("forbid_eager") is True, "Eager attention is forbidden")
    require(isinstance(settings["allocator_conf"], str), "Expected an allocator configuration string")
    for key in ("device", "source", "source_quote"):
        text(hardware.get(key), f"hardware.{key}")
    for key in TOLERANCES:
        number(policy.get(key), f"policy.{key}", inclusive=True)
    number(hardware.get("peak_tflops_per_device"), "hardware.peak_tflops_per_device")
    integer(settings.get("world_size"), "world_size", 1)
    integer(policy.get("final_steps"), "policy.final_steps", 10)
    integer(policy.get("profile_steps"), "policy.profile_steps", 2)


def execution_profiles(evaluation: dict) -> dict[str, dict]:
    """Map framework roles to explicit task names and run instructions."""
    policy = evaluation["policy"]
    profile_steps = policy["profile_steps"]
    final_steps = policy["final_steps"]
    steps = list(range(1, final_steps + 1))
    return {
        "train": dict(name="capture_profile", steps=profile_steps + 2, profile=True,
                      profiled_steps=profile_steps, checked_steps=[], timed_steps=[]),
        "val": dict(name="measure_candidate", steps=3, profile=False, checked_steps=[1], timed_steps=[2, 3]),
        "test": dict(name="verify_performance", steps=final_steps, profile=False,
                     checked_steps=steps, timed_steps=steps.copy()),
    }
