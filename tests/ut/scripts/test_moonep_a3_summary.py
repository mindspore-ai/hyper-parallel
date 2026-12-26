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
"""Exercise the A3 run validator with offline rank records."""
import json
import runpy
import sys
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def run_dir(tmp_path):
    directory = tmp_path / "moon.test"
    directory.mkdir()
    opts = dict(
        readiness_planner=True,
        replica_cost_rows=[64, 16, 48],
        weight_transport="hccl",
        device_route_receive_factor=1.3,
        defer_replica_gradients=True,
    )
    cfg = dict(
        training=dict(max_steps=20),
        dataset=dict(data_config=dict(max_seq_len=32768)),
        plan_overrides=[dict(replace=dict(implementation=dict(execution_options=opts)))],
    )
    (directory / "config.yaml").write_text(yaml.safe_dump(cfg))
    for rank in range(8):
        policy = dict(
            planner="MoonEPReadinessPlanner",
            variant="ready",
            receive_factor=1.3,
            costs=[64, 16, 48],
            defer_replica_gradients=True,
            weight_transport="hccl",
            device_plan_calls=320,
            observed_plans=320,
            plans_with_guests=5,
            deferred_returns=5,
            gradient_overlap_rows=0,
        )
        (directory / f"policy{rank}.json").write_text(json.dumps(policy))
        micro = dict(forward_ms=10 - rank, backward_ms=rank)
        rows = [
            dict(
                step=i,
                ms=(1000 if i <= 5 else 100) + rank,
                loss=1,
                grad_norm=2,
                profiled=False,
                peak_bytes=0,
                microbatches=[micro, micro],
            )
            for i in range(1, 21)
        ]
        (directory / f"rank{rank}.json").write_text(json.dumps(rows))
    return directory


def summarize(directory, monkeypatch):
    script = Path(__file__).resolve().parents[3] / "scripts/moonep_a3_bf16/summary.py"
    monkeypatch.setattr(sys, "argv", [str(script), str(directory)])
    runpy.run_path(str(script), run_name="__main__")


def test_summary_uses_same_slow_rank_for_both_phases(run_dir, monkeypatch, capsys):
    summarize(run_dir, monkeypatch)
    result = json.loads(capsys.readouterr().out)
    assert result["median_ms"] == 107
    assert result["median_forward_ms"] == 6
    assert result["median_backward_ms"] == 14
    assert "warning" not in result


@pytest.mark.parametrize(
    "change",
    [
        dict(planner="MoonEPDevicePlanner"),
        dict(observed_plans=319),
        dict(defer_replica_gradients=False),
        dict(receive_factor=1.5),
    ],
)
def test_summary_rejects_mixed_policy(run_dir, monkeypatch, change):
    policy = run_dir / "policy6.json"
    policy.write_text(json.dumps({**json.loads(policy.read_text()), **change}))
    with pytest.raises(ValueError):
        summarize(run_dir, monkeypatch)


def test_summary_rejects_missing_rank(run_dir, monkeypatch):
    (run_dir / "rank2.json").unlink()
    with pytest.raises(FileNotFoundError):
        summarize(run_dir, monkeypatch)
