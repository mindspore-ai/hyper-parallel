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
"""Launchers for the 30-step *full-model* GLM-5.3 Encoder-CP precision run.

Three roles, each an independent ``torchrun`` invocation on two cards:

- ``E1``: ``encoder_cp_size`` 1, the tower is replicated over the CP pair.
- ``E2``: ``encoder_cp_size`` 2, the image is split over the CP pair.
- ``E2b``: ``encoder_cp_size`` 2, exact rerun of ``E2``.

Every role trains the complete model - vision tower, decoder, LM head - so the
loss is the language-model cross-entropy of the routed image tokens. The decoder
is CP-sharded in all three roles, which leaves the vision topology as the only
difference. ``_model_precision_compare.py`` turns the three runs into the
``PASS``/``FAIL`` verdict.

The config is built inside the worker; no checkpoint or processor asset is
needed. Run ``test_glm5_next_model_precision_e1`` first: it also writes the
shared initial weights that the other two roles load.

Environment:
    ``HYPER_PARALLEL_MODEL_PRECISION_DIR``    output root (default ``/data/runs/model_precision``)
    ``HYPER_PARALLEL_MODEL_PRECISION_STEPS``  step count (default 30)
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from typing import Optional

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
_WORKER = str(_HERE / "_test_glm5_next_model_precision.py")
_COMPARE = str(_HERE / "_model_precision_compare.py")
_DEFAULT_DIR = "/data/runs/model_precision"


def _output_dir() -> str:
    """Resolve the output root every role shares."""
    return os.environ.get("HYPER_PARALLEL_MODEL_PRECISION_DIR", _DEFAULT_DIR)


def _run(role: str, cards: int, steps: Optional[int] = None, directory: Optional[str] = None) -> None:
    """Export one role's environment and spawn its workers."""
    resolved = directory or _output_dir()
    if steps is None:
        steps = int(os.environ.get("HYPER_PARALLEL_MODEL_PRECISION_STEPS", "30"))
    os.environ["PRECISION_DIR"] = resolved
    os.environ["PRECISION_ROLE"] = role
    os.environ["PRECISION_STEPS"] = str(steps)
    os.environ["HCCL_DETERMINISTIC"] = "true"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torchrun_case(_WORKER, "test_worker", num_proc=cards)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level2",
          card_mark="allcards", essential_mark="unessential")
def test_glm5_next_model_precision_e1():
    """Feature: 30-step full-model run with the vision tower replicated.

    Description: Decoder CP=2 with ``encoder_cp_size=1``. Every CP rank holds the
    whole image, so the vision path does no exchange at all. This run also writes
    the initial weights shared with the other two roles.
    Expectation: ``runs/E1/metrics.jsonl`` holds 30 ordered rows with finite loss
    and global norm, the vision tower fully differentiated on every image step.
    """
    _run("E1", 2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level2",
          card_mark="allcards", essential_mark="unessential")
def test_glm5_next_model_precision_e2():
    """Feature: 30-step full-model run with the image split over the CP pair.

    Description: Same decoder topology as ``E1`` with ``encoder_cp_size=2``, so
    the image patch transport, segmented attention and differentiable exchange
    all run.
    Expectation: ``runs/E2/metrics.jsonl`` holds 30 ordered rows with finite loss
    and global norm, and the vision tower fully differentiated on every image step.
    """
    _run("E2", 2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level2",
          card_mark="allcards", essential_mark="unessential")
def test_glm5_next_model_precision_e2_repeat():
    """Feature: deterministic repeat of the split-vision run.

    Description: Exact rerun of ``E2`` with the deterministic switches on.
    Expectation: Every loss and global norm matches ``E2`` bit for bit.
    """
    _run("E2b", 2)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level2",
          card_mark="allcards", essential_mark="unessential")
def test_glm5_next_model_precision_verdict():
    """Feature: acceptance verdict over the three runs.

    Description: Runs ``_model_precision_compare.py`` over the output root and
    writes ``summary.md`` plus one JSON per comparison.
    Expectation: ``summary.md`` starts with ``PASS``: step-0 loss within 0.005
    absolute or 0.5% relative, every loss within 0.01 or 1%, every global norm
    within +-5%, and ``E2``/``E2b`` bit-exact.
    """
    steps = int(os.environ.get("HYPER_PARALLEL_MODEL_PRECISION_STEPS", "30"))
    completed = subprocess.run(
        [sys.executable, _COMPARE, "--root", _output_dir(), "--steps", str(steps)],
        capture_output=True, text=True, check=False,
    )
    print(completed.stdout)
    print(completed.stderr)
    if completed.returncode != 0:
        summary = Path(_output_dir()) / "summary.md"
        detail = summary.read_text(encoding="utf-8") if summary.is_file() else "summary.md not written"
        raise AssertionError(f"precision verdict failed; exit={completed.returncode}\n{detail}")
