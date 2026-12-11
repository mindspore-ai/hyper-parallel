#!/usr/bin/env python3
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
"""Validate paired replay evidence and summarize differences without inventing tolerances."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def read_run(root: Path, engine: str, steps: int, world_size: int) -> list:
    """Require one complete, finite, strictly deterministic record per rank and step."""
    ranks = []
    for rank in range(world_size):
        rows = [json.loads(line) for line in (root / engine / f"metrics-rank{rank}.jsonl").read_text().splitlines()]
        if [row["step"] for row in rows] != list(range(1, steps + 1)):
            raise ValueError(f"{engine} rank {rank} must contain exactly steps 1..{steps}")
        for row in rows:
            if row["rank"] != rank or not row["deterministic"] or row["warn_only"]:
                raise ValueError(f"Invalid rank/determinism evidence: {row}")
            if not all(math.isfinite(row[key]) for key in ("loss_local", "grad_norm_pre_clip", "lr")):
                raise ValueError(f"Nonfinite metrics: {row}")
        ranks.append(rows)
    return ranks


def summarize(values: list[float]) -> dict:
    """Describe the observed errors; no implicit pass/fail threshold is applied."""
    return {"min": min(values), "mean": statistics.mean(values),
            "median": statistics.median(values), "max": max(values)}


def compare(root: Path, steps: int = 100, world_size: int = 4) -> dict:
    """Aggregate local losses by rank mean, retaining every local value in the CSV."""
    for engine in ("reference", "hyper"):
        if (root / f"{engine}.exitcode").read_text().strip() != "0":
            raise ValueError(f"{engine} did not exit successfully")
    ref = read_run(root, "reference", steps, world_size)
    hyp = read_run(root, "hyper", steps, world_size)
    rows = []
    for step in range(steps):
        r, h = [rank[step] for rank in ref], [rank[step] for rank in hyp]
        for rank in range(world_size):
            for key in ("input_sha256", "rng_seed", "lr"):
                if r[rank][key] != h[rank][key]:
                    raise ValueError(f"Unaligned {key}: step {step + 1}, rank {rank}")
        rloss = statistics.mean(row["loss_local"] for row in r)
        hloss = statistics.mean(row["loss_local"] for row in h)
        rnorm = statistics.mean(row["grad_norm_pre_clip"] for row in r)
        hnorm = statistics.mean(row["grad_norm_pre_clip"] for row in h)
        row = {"step": step + 1, "reference_loss": rloss, "hyper_loss": hloss,
               "loss_abs_diff": abs(rloss - hloss),
               "loss_relative_diff": abs(rloss - hloss) / max(abs(rloss), 1e-30),
               "reference_grad_norm": rnorm, "hyper_grad_norm": hnorm,
               "grad_norm_abs_diff": abs(rnorm - hnorm),
               "grad_norm_relative_diff": abs(rnorm - hnorm) / max(abs(rnorm), 1e-30),
               "reference_grad_norm_rank_spread": max(x["grad_norm_pre_clip"] for x in r) - min(x["grad_norm_pre_clip"] for x in r),
               "hyper_grad_norm_rank_spread": max(x["grad_norm_pre_clip"] for x in h) - min(x["grad_norm_pre_clip"] for x in h),
               "lr": r[0]["lr"], "inputs_match": True}
        for rank in range(world_size):
            row[f"reference_loss_rank{rank}"] = r[rank]["loss_local"]
            row[f"hyper_loss_rank{rank}"] = h[rank]["loss_local"]
        rows.append(row)
    with (root / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    initial = {engine: [json.loads((root / engine / f"initial-rank{rank}.json").read_text())
                        for rank in range(world_size)] for engine in ("reference", "hyper")}
    for rank in range(world_size):
        for key in ("common_checkpoint", "loaded_keys", "trainable_numel", "trainable_dtype", "forward_dtype", "probes"):
            if initial["reference"][rank][key] != initial["hyper"][rank][key]:
                raise ValueError(f"Initial model evidence differs for rank {rank}: {key}")
    local_errors = [abs(ref[rank][step]["loss_local"] - hyp[rank][step]["loss_local"])
                    for step in range(steps) for rank in range(world_size)]
    summary = {"mode": "paired_training_diagnostic", "formal_acceptance": False,
               "steps": steps, "world_size": world_size, "paired_rank_inputs": steps * world_size,
               "all_inputs_rng_lr_match": True, "strict_determinism": True,
               "common_checkpoint": initial["reference"][0]["common_checkpoint"],
               "first_nonzero_loss_diff_step": next((row["step"] for row in rows if row["loss_abs_diff"]), None),
               "first_nonzero_local_loss_diff_step": next((step + 1 for step in range(steps)
                    if any(ref[rank][step]["loss_local"] != hyp[rank][step]["loss_local"]
                           for rank in range(world_size))), None),
               "local_loss_abs_diff": summarize(local_errors),
               "exact_local_loss_pairs": sum(value == 0 for value in local_errors),
               "max_observed_grad_norm": {"reference": max(row["reference_grad_norm"] for row in rows),
                                          "hyper": max(row["hyper_grad_norm"] for row in rows)},
               "max_grad_norm_rank_spread": {engine: max(row[f"{engine}_grad_norm_rank_spread"] for row in rows)
                                             for engine in ("reference", "hyper")},
               "first_nonzero_grad_norm_diff_step": next((row["step"] for row in rows if row["grad_norm_abs_diff"]), None),
               "first_step": rows[0], "last_step": rows[-1],
               "statistics": {key: summarize([row[key] for row in rows]) for key in
                              ("loss_abs_diff", "loss_relative_diff", "grad_norm_abs_diff", "grad_norm_relative_diff")},
               "reference_environment": json.loads((root / "reference-environment.json").read_text()),
               "hyper_environment": json.loads((root / "hyper-environment.json").read_text()),
               "scope": "Common model-only warm start and cached real-media preprocessing; fresh optimizer; original DDP vs HyperParallel FSDP. Preprocessing/tokenizer equivalence and repeated full training trajectories are not established by this run."}
    controls = root / "forward-controls/forward-controls.json"
    if controls.is_file():
        summary["supplementary_rank0_step1_forward_controls"] = json.loads(controls.read_text())
    (root / "comparison.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--world-size", type=int, default=4)
    arguments = parser.parse_args()
    print(json.dumps(compare(arguments.root, arguments.steps, arguments.world_size), indent=2))
