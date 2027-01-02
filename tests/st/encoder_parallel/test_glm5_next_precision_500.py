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
"""Launchers for the GLM-5.3 vision-module 500-step precision runs.

Five roles, five independent ``torchrun`` invocations. Each worker trains the
same tower on the same replay archive and writes ``runs/<role>/metrics.jsonl``;
``_precision_500_compare.py`` then produces the verdict and the precision
curves. Run ``-k calibration`` first to measure the real step time.

Environment:
    ``HYPER_PARALLEL_PRECISION_DIR``     output root (default ``/data/runs/precision_500``)
    ``HYPER_PARALLEL_PRECISION_CONFIG``  HF config JSON holding ``vision_config``
    ``HYPER_PARALLEL_PRECISION_DATA``    CC12M replay archive (see GLM5 Next README)
    ``HYPER_PARALLEL_PRECISION_STEPS``   30–50 steps (default 40), or 500 for requested acceptance
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark

_HERE = Path(__file__).resolve().parent
_WORKER = str(_HERE / "_test_glm5_next_precision_500.py")
_DEFAULT_DIR = "/data/runs/precision_500"


def _output_dir(override: Optional[str] = None) -> str:
    """Resolve the output root, keeping calibration separate from the real runs."""
    return override or os.environ.get("HYPER_PARALLEL_PRECISION_DIR", _DEFAULT_DIR)


def _export_paths(directory: str) -> None:
    """Export the config and archive paths, using the requested HF crop."""
    config = os.environ.get("HYPER_PARALLEL_PRECISION_CONFIG", "config.json")
    if not Path(config).is_file():
        raise AssertionError(
            f"vision config not found; path={config}; "
            "set HYPER_PARALLEL_PRECISION_CONFIG to an HF config JSON with a vision_config section"
        )
    data = os.environ.get("HYPER_PARALLEL_PRECISION_DATA",
                          str(Path(_output_dir()) / "vision500.safetensors"))
    if not Path(data).is_file():
        raise AssertionError(
            f"replay archive not found; path={data}; "
            "see hyper_parallel/models/glm5_next/README.md for replay preparation"
        )
    os.environ["PRECISION_CONFIG"] = config
    os.environ["PRECISION_DATA"] = data
    os.environ["PRECISION_DIR"] = directory


def _run(role: str, cards: int, steps: Optional[int] = None, directory: Optional[str] = None) -> None:
    """Export one role's environment and spawn its workers."""
    resolved = _output_dir(directory)
    if steps is None:
        requested = os.environ.get("HYPER_PARALLEL_PRECISION_STEPS")
        if requested is None:
            steps = int(os.environ.get("HYPER_PARALLEL_PRECISION_TRIAL_STEPS", "40"))
            if not 30 <= steps <= 50:
                raise ValueError("HYPER_PARALLEL_PRECISION_TRIAL_STEPS must be between 30 and 50")
        else:
            steps = int(requested)
            if steps != 500 and not 30 <= steps <= 50:
                raise ValueError("HYPER_PARALLEL_PRECISION_STEPS must be between 30 and 50, or 500")
        if steps != 500:
            resolved = str(Path(resolved) / "trial")
    _export_paths(resolved)
    os.environ["PRECISION_ROLE"] = role
    os.environ["HCCL_DETERMINISTIC"] = "true"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["PRECISION_STEPS"] = str(steps)
    torchrun_case(_WORKER, "test_worker", num_proc=cards)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level2",
          card_mark="allcards", essential_mark="unessential")
def test_glm5_next_precision_calibration():
    """Feature: 20-step calibration on the Encoder-CP path.

    Description: Run the two-card candidate for 20 steps before scheduling the
    500-step window.
    Expectation: The run completes and reports a measured per-step wall time;
    no number from this run enters the acceptance report.
    """
    _run("C1", 2, steps=20, directory=str(Path(_output_dir()) / "calib"))


@arg_mark(plat_marks=["platform_ascend"], level_mark="level2",
          card_mark="allcards", essential_mark="unessential")
def test_glm5_next_precision_r1():
    """Feature: single-card transformers baseline.

    Description: Native ``transformers`` vision tower, native attention, 500
    steps on the shared archive; also writes the shared initial weights.
    Expectation: ``runs/R1/metrics.jsonl`` holds 500 rows with finite loss and
    gradient norm covering every step.
    """
    _run("R1", 1)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level2",
          card_mark="allcards", essential_mark="unessential")
def test_glm5_next_precision_r1_repeat():
    """Feature: deterministic repeat of the transformers baseline.

    Description: Exact rerun of ``R1`` with the deterministic switches on.
    Expectation: Every loss and gradient norm matches ``R1`` bit for bit.
    """
    _run("R1b", 1)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level2",
          card_mark="allcards", essential_mark="unessential")
def test_glm5_next_precision_r2():
    """Feature: single-card drop-in tower.

    Description: The replacement delegates to HF attention with Encoder-CP disabled, 500 steps.
    Expectation: Loss and gradient norm stay inside the acceptance band against
    the transformers baseline.
    """
    _run("R2", 1)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level2",
          card_mark="allcards", essential_mark="unessential")
def test_glm5_next_precision_c1():
    """Feature: two-card Encoder-CP candidate.

    Description: Same tower and attention as ``R2`` executed with
    ``encoder_cp_size=2``, 500 steps.
    Expectation: Loss and gradient norm stay inside the acceptance band against
    the single-card path.
    """
    _run("C1", 2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level2",
          card_mark="allcards", essential_mark="unessential")
def test_glm5_next_precision_c1_repeat():
    """Feature: deterministic repeat of the Encoder-CP candidate.

    Description: Exact rerun of ``C1`` with the deterministic switches on.
    Expectation: Every loss and gradient norm matches ``C1`` bit for bit.
    """
    _run("C1b", 2)
