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
"""Launch DeepSeek-V4.1 text and multimodal graph training smoke tests."""

import os
from pathlib import Path

import pytest

from tests.common.distributed_launcher import torchrun_case
from tests.common.mark_utils import arg_mark


def _text_workers() -> int:
    value = os.environ.get("NPROC_PER_NODE", "8")
    if value not in ("4", "8"):
        raise ValueError(f"Expected NPROC_PER_NODE=4 or 8 for V4.1 text training, got {value!r}")
    return int(value)


def _run_training(worker: Path, case: str, workers: int, directory: Path) -> None:
    # torchrun_case captures successful worker output. Surface only the rank summaries.
    try:
        torchrun_case(file_name=str(worker), case_name=case, num_proc=workers)
    except AssertionError:
        last_stages = {}
        for rank in range(workers):
            progress = directory / f"{case}-{rank}.log"
            if progress.exists():
                stages, _, error = progress.read_text(encoding="utf-8").partition("Traceback (most recent call last):")
                lines = stages.splitlines()
                last_stages[rank] = lines[-1] if lines else "empty progress log"
                batches = [line for line in lines if line.startswith("step=")]
                print(f"{case} rank={rank}", *lines[1:2], *batches[-1:], *lines[-12:], error, sep="\n", flush=True)
            else:
                last_stages[rank] = "no progress log"
        print(f"Failed {case} last stages by rank={last_stages}", flush=True)
        raise
    for rank in range(workers):
        print((directory / f"{case}-{rank}.txt").read_text(encoding="utf-8"))


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_fsdp_saved_weight_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check delayed saved-weight gradients and SGD updates on two NPU ranks."""
    worker = Path(__file__).with_name("_test_fsdp_gradient_accumulation.py")
    monkeypatch.setenv("HP_ACCUMULATION_RESULTS", str(tmp_path))
    _run_training(worker, "test_fsdp_saved_weight_training", 2, tmp_path)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_deepseek_v41_graph_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Train the cropped model with packing, DSA, Muon, and recomputation."""
    worker = Path(__file__).with_name("_test_deepseek_v41_graph_training.py")
    monkeypatch.setenv("HP_ACCUMULATION_RESULTS", str(tmp_path))
    _run_training(worker, "test_deepseek_v41_graph_training[1]", _text_workers(), tmp_path)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_deepseek_v41_vlm_graph_training() -> None:
    """Check joint training and replay with an interleaved image pair."""
    worker = Path(__file__).with_name("_test_deepseek_v41_graph_training.py")
    torchrun_case(file_name=str(worker), case_name="test_deepseek_v41_vlm_graph_training", num_proc=2)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level1",
    card_mark="allcards",
    essential_mark="essential",
)
def test_deepseek_v41_cp_training() -> None:
    """Check that both unsharded CP replicas stay synchronized after each update."""
    worker = Path(__file__).with_name("_test_deepseek_v41_graph_training.py")
    torchrun_case(file_name=str(worker), case_name="test_deepseek_v41_graph_training[2]", num_proc=2)


@arg_mark(
    plat_marks=["platform_ascend910b"],
    level_mark="level0",
    card_mark="allcards",
    essential_mark="essential",
)
def test_deepseek_v41_fsdp_gradient_accumulation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare isolated eager and FX workers on the same deterministic BF16 recipe."""
    worker = Path(__file__).with_name("_test_deepseek_v41_graph_training.py")
    monkeypatch.setenv("HP_ACCUMULATION_RESULTS", str(tmp_path))
    for count in (1, 2):
        for policy in ("default", "retain"):
            for backend in ("eager", "graph"):
                case = f"test_deepseek_v41_fsdp_gradient_accumulation[{count}-{policy}-{backend}]"
                _run_training(worker, case, _text_workers(), tmp_path)
