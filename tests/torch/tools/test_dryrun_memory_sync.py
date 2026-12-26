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
"""Dry-run vs real-training memory reconciliation ST (launcher, torch-free).

Runs the same DeepSeek-V4.1 validation-crop recipe twice — once through the
dry-run simulator (single process, FakeTensors, no device) and once through
torchrun on 8 cards with allocator snapshots — then reconciles the two memory
traces: the logical peak must land inside a tolerance band of the real trace
peak, and every large real allocation call site must be present in the
dry-run trace (see ``dryrun_sync_common.reconcile``).

Model/tokenizer/data assets are local-only. The matching divisor-4 Engram
asset is generated from the model config for each test run. Set:

    HP_DRYRUN_ST_MODEL_PATH    DeepSeek-V4.1-Flash config/tokenizer directory
    HP_DRYRUN_ST_DATA_PATH     online_4k.jsonl

The test skips when any is unset or missing.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from tests.common.mark_utils import arg_mark

_ASSET_ENV = {
    "model": "HP_DRYRUN_ST_MODEL_PATH",
    "data": "HP_DRYRUN_ST_DATA_PATH",
}
_CAPTURE_STEPS = 3
_MAX_DEVICE_MEMORY_GIB = 50.0

#: Scenario matrix: (name, extra CLI overrides). The scaled base recipe is EP8/FSDP8.
#: The offload/swap scenarios exercise the host-ordered storage lifecycle
#: (resize_(0) on wait_offload, resize_ + copy on load) through the same
#: census: a missed release or restore shows up as a device-side count skew.
#: The baseline runs first so offload/swap scenarios can additionally assert
#: the device/host trade against it (host ledger has no real counterpart
#: trace, so it is checked for coverage of the device saving instead).
_BASELINE = ("baseline", ())
_SCENARIOS = (
    _BASELINE,
    ("cp2_ep4_fsdp4", (
        "--accelerator.cp_size=2",
        "--accelerator.ep_size=4",
        "--fsdp_config.dp_shard_size=4",
    )),
    ("fsdp_cpu_offload", (
        "--model.config.num_hidden_layers=16",
        "--model.config.v41_compress_ratios=[0,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2]",
        "--model.config.v41_kv_source_layer_ids=[2,8,14]",
        "--model.config.v41_index_source_layer_ids=[2,8,14]",
        "--fsdp_config.enable_offload=true",
    )),
    ("attention_swap", (
        "--activation_checkpoint.mode=selective",
        "--activation_checkpoint.selective.swap={self_attn: [0-31]}",
    )),
)
def _assets() -> dict:
    """Resolve env-supplied assets or skip the ST."""
    resolved = {}
    for key, env_name in _ASSET_ENV.items():
        value = os.environ.get(env_name)
        if not value or not Path(value).exists():
            pytest.skip(f"{env_name} is unset or missing; dry-run sync ST needs local V4.1 assets")
        resolved[key] = value
    return resolved


def _write_recipe(directory: Path, assets: dict) -> tuple[Path, Path]:
    """Materialize the dry-run recipe and its dry_run-free real-training copy."""
    engram_path = directory / "engram_depth_preserving_d4.json"
    asset_tool = (
        Path(__file__).resolve().parents[3]
        / "hyper_parallel/models/deepseek_v41/engram_assets.py"
    )
    subprocess.run(
        [
            sys.executable,
            str(asset_tool),
            "--model-dir",
            assets["model"],
            "--output",
            str(engram_path),
            "--parameter-divisor",
            "4",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assets["engram"] = str(engram_path)
    template = Path(__file__).with_name("dryrun_sync_recipe.yaml").read_text(encoding="utf-8")
    recipe = (
        template
        .replace("@MODEL_PATH@", assets["model"])
        .replace("@ENGRAM_PATH@", assets["engram"])
        .replace("@DATA_PATH@", assets["data"])
        .replace("@OUTPUT_ROOT@", str(directory))
        .replace("@CAPTURE_STEPS@", str(_CAPTURE_STEPS))
    )
    path = directory / "recipe.yaml"
    path.write_text(recipe, encoding="utf-8")
    # The unified entry dispatches any recipe carrying a dry_run block into the
    # simulator; the real 8-process baseline must use a recipe without one.
    dry_run_block = "dry_run:\n  level: 0\n  rank_id: 0\n\n"
    if dry_run_block not in recipe:
        raise AssertionError("dryrun_sync_recipe.yaml lost its dry_run block")
    real_path = directory / "real_recipe.yaml"
    real_path.write_text(recipe.replace(dry_run_block, ""), encoding="utf-8")
    return path, real_path


def _run(command: list, **kwargs) -> subprocess.CompletedProcess:
    """Run one child process, surfacing its tail on failure."""
    result = subprocess.run(command, capture_output=True, text=True, check=False, **kwargs)
    if result.returncode != 0:
        tail = (result.stdout + result.stderr)[-4000:]
        raise AssertionError(f"{' '.join(command[:6])}... failed:\n{tail}")
    return result


@arg_mark(plat_marks=["platform_ascend910b"], level_mark="level1", card_mark="allcards", essential_mark="essential")
def test_dryrun_memory_reconciles_with_real_training():
    """
    Feature: Dry-run logical memory vs real allocator traces.
    Description: Run the same scaled V4.1 model and 3-step device-memory window
        through dry-run and 8-card training; compare peak, ordered memory trend,
        and per-call-site large allocations.
    Expectation: Peak ratio inside the tolerance band; every large real
        allocation site is present in the dry-run trace.
    """
    assets = _assets()
    with tempfile.TemporaryDirectory() as raw_directory:
        directory = Path(raw_directory)
        recipe, real_recipe = _write_recipe(directory, assets)
        selected = os.environ.get("HP_DRYRUN_ST_SCENARIOS")
        scenarios = _SCENARIOS
        if selected:
            selected_names = {name.strip() for name in selected.split(",") if name.strip()}
            unknown = selected_names - {name for name, _ in _SCENARIOS}
            assert not unknown, f"unknown HP_DRYRUN_ST_SCENARIOS entries: {sorted(unknown)}"
            scenarios = tuple(item for item in _SCENARIOS if item[0] in selected_names)
        for name, overrides in scenarios:
            dry_dir = directory / f"dry_{name}"
            real_dir = directory / f"real_{name}"
            _run([
                sys.executable, "-m", "hyper_parallel.tools.dryrun", str(recipe),
                *overrides,
                f"--memory.save_path={dry_dir}",
            ])
            real_result = _run([
                sys.executable, "-m", "torch.distributed.run",
                "--standalone", "--nproc_per_node=8",
                "--module", "examples.training_demo.train_text", str(real_recipe),
                *overrides,
                f"--memory.save_path={real_dir}",
            ])
            real_step_peaks = [
                float(value)
                for value in re.findall(
                    r"memory/device_max_allocated_gb=([0-9]+(?:\.[0-9]+)?)",
                    real_result.stdout + real_result.stderr,
                )
            ]
            report = subprocess.run(
                [sys.executable, "-c", (
                    "import sys, json; sys.path.insert(0, sys.argv[1]);"
                    "import dryrun_sync_common as c;"
                    "dry = c.load_snapshot(sys.argv[2] + '/rank_0/memory.pickle');"
                    "real = c.latest_snapshot(sys.argv[3]);"
                    "real_step_peaks = json.loads(sys.argv[4]);"
                    "problems = c.reconcile(dry, real,"
                    f" dry_steps={_CAPTURE_STEPS}, real_steps={_CAPTURE_STEPS});"
                    "real_peak = c.trace_peak_bytes(real);"
                    "print(json.dumps({'problems': problems,"
                    "'dry_peak_bytes': dry['summary']['peak_bytes'],"
                    "'real_peak_bytes': real_peak,"
                    "'peak_ratio': dry['summary']['peak_bytes'] / max(real_peak, 1),"
                    "'real_step_peak_gib': real_step_peaks,"
                    "'dry_trend': c.device_memory_trend(dry),"
                    "'real_trend': c.device_memory_trend(real)}))"
                ), str(Path(__file__).parent), str(dry_dir), str(real_dir), json.dumps(real_step_peaks)],
                capture_output=True, text=True, check=True,
            )
            result = json.loads(report.stdout.strip().splitlines()[-1])
            assert result["dry_peak_bytes"] < _MAX_DEVICE_MEMORY_GIB * 2**30, (
                f"scenario {name} dry-run peak exceeded {_MAX_DEVICE_MEMORY_GIB:g} GiB"
            )
            real_peak_gib = max(real_step_peaks, default=0.0)
            assert real_peak_gib < _MAX_DEVICE_MEMORY_GIB, (
                f"scenario {name} real device peak exceeded {_MAX_DEVICE_MEMORY_GIB:g} GiB: "
                f"{real_peak_gib:.3f} GiB"
            )
            print(f"device memory scenario={name}: {json.dumps(result, sort_keys=True)}")
            assert not result["problems"], (
                f"scenario {name} diverged:\n" + "\n".join(result["problems"])
            )
